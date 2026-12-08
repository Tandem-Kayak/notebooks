"""The network and training loop for the deep-fix lesson.

Everything here is ordinary PyTorch, kept short so you can read it. The
network takes your functions as arguments (`init_std`, `normalize`,
`run_blocks`), so the code you write in the notebook is the code that runs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from sklearn.datasets import load_digits
from torch import Tensor, nn

torch.set_num_threads(1)  # these networks are small; one thread is fastest and repeatable

Block = Callable[[Tensor], Tensor]
RunBlocks = Callable[[Tensor, Sequence[Block]], Tensor]


def load_data() -> tuple[Tensor, Tensor]:
    """Return (X, y): 1,797 handwritten digits as 8×8 images flattened to 64 numbers, and their labels 0 to 9.

    X is shifted and scaled so that all its entries together have mean 0 and standard deviation 1.
    """
    digits = load_digits()
    X = torch.tensor(digits.data, dtype=torch.float32)
    X = (X - X.mean()) / X.std()
    return X, torch.tensor(digits.target, dtype=torch.long)


def run_plain(x: Tensor, blocks: Sequence[Block]) -> Tensor:
    """Feed x through every block in turn: each block's output is the next block's input."""
    for f in blocks:
        x = f(x)
    return x


class DeepNet(nn.Module):
    """`depth` fully connected layers of the same width, then one output layer.

    One block computes f(x) = activation(x @ W.T + b), with your `normalize` applied before the
    activation when you pass one.

    Args:
        depth: number of hidden layers, L.
        width: units per layer. It equals the 64 input pixels, so every W is 64×64.
        init_std: standard deviation of the starting weights. A number, or a function of
            fan_in (the number of inputs to a unit) that returns one.
        normalize: applied to each layer's z, and to the last layer's output. None turns it off.
        run_blocks: how x travels through the blocks. `run_plain` chains them; yours adds skip connections.
        activation: "relu" or "tanh".
        seed: makes the starting weights repeatable.
    """

    def __init__(
        self,
        depth: int,
        width: int = 64,
        init_std: float | Callable[[int], float] = 0.1,
        normalize: Callable[[Tensor], Tensor] | None = None,
        run_blocks: RunBlocks = run_plain,
        activation: str = "relu",
        seed: int = 0,
    ) -> None:
        super().__init__()
        if activation not in ("relu", "tanh"):
            raise ValueError(f"activation must be 'relu' or 'tanh', not {activation!r}")
        g = torch.Generator().manual_seed(seed)
        std = float(init_std(width)) if callable(init_std) else float(init_std)
        self.weights = nn.ParameterList(nn.Parameter(torch.randn(width, width, generator=g) * std) for _ in range(depth))
        self.biases = nn.ParameterList(nn.Parameter(torch.zeros(width)) for _ in range(depth))
        # Learned scale and shift after each normalization, so a layer can undo it if that helps.
        self.scales = nn.ParameterList(nn.Parameter(torch.ones(width)) for _ in range(depth))
        self.shifts = nn.ParameterList(nn.Parameter(torch.zeros(width)) for _ in range(depth))
        self.out = nn.Parameter(torch.randn(10, width, generator=g) / math.sqrt(width))
        self.normalize = normalize
        self.run_blocks = run_blocks
        self.activation = torch.relu if activation == "relu" else torch.tanh
        self.inputs_seen: list[Tensor] | None = None  # filled by layer_stats

    def block(self, l: int) -> Block:
        """Return layer l as a function f(x)."""

        def f(x: Tensor) -> Tensor:
            if self.inputs_seen is not None:
                self.inputs_seen.append(x)
            z = x @ self.weights[l].T + self.biases[l]
            if self.normalize is not None:
                z = self.scales[l] * self.normalize(z) + self.shifts[l]
            return self.activation(z)

        return f

    def hidden(self, x: Tensor) -> Tensor:
        """Return the last hidden layer's activations."""
        return self.run_blocks(x, [self.block(l) for l in range(len(self.weights))])

    def forward(self, x: Tensor) -> Tensor:
        """Return one row of 10 scores (logits) per row of x."""
        h = self.hidden(x)
        if self.normalize is not None:
            h = self.normalize(h)
        return h @ self.out.T


def train(model: DeepNet, X: Tensor, y: Tensor, steps: int = 300, lr: float = 0.05, batch_size: int = 128, seed: int = 0) -> list[float]:
    """Train with plain minibatch gradient descent. Return the loss at every step."""
    g = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        rows = torch.randint(0, len(X), (batch_size,), generator=g)  # a random minibatch
        loss = nn.functional.cross_entropy(model(X[rows]), y[rows])  # forward pass
        optimizer.zero_grad()  # clear the old gradients
        loss.backward()  # backward pass: fills p.grad for every parameter p
        optimizer.step()  # p -= lr * p.grad for every parameter p
        losses.append(loss.item())
    return losses


def fit(X: Tensor, y: Tensor, depth: int, steps: int = 300, lr: float = 0.05, **options: object) -> tuple[DeepNet, list[float]]:
    """Build `DeepNet(depth, **options)`, train it, and return (model, loss at every step)."""
    model = DeepNet(depth, **options)
    return model, train(model, X, y, steps=steps, lr=lr)


def evaluate(model: DeepNet, X: Tensor, y: Tensor) -> tuple[float, float]:
    """Return (loss, accuracy) on all of X."""
    with torch.no_grad():
        scores = model(X)
        loss = nn.functional.cross_entropy(scores, y).item()
        accuracy = (scores.argmax(dim=1) == y).float().mean().item()
    return loss, accuracy


def layer_stats(
    model: DeepNet,
    X: Tensor,
    y: Tensor,
    size: Callable[[Tensor], float] | None = None,
    rows: int = 256,
) -> tuple[list[float], list[float]]:
    """Return (activation std per layer, gradient size per layer) on the first `rows` rows of X.

    The activation of layer l is what layer l hands to layer l + 1. The gradient size is
    `size(W.grad)` for each layer's W. Pass your `frobenius`; the default is torch's own norm.
    """
    size = size or (lambda G: G.norm().item())
    model.inputs_seen = []
    try:
        model.zero_grad()
        last = model.hidden(X[:rows])
        if model.normalize is not None:
            scores = model.normalize(last) @ model.out.T
        else:
            scores = last @ model.out.T
        nn.functional.cross_entropy(scores, y[:rows]).backward()
        stream = [*model.inputs_seen[1:], last]
    finally:
        model.inputs_seen = None
    act_std = [h.std().item() for h in stream]
    grad_size = [float(size(W.grad)) for W in model.weights]
    return act_std, grad_size
