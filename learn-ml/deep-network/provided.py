"""Provided code for the deep network lesson: data, reference trainers, timing.

The notebook uses these for diagrams that have to work before you've written
your own functions, and for the L-layer network in Part 8.
(Reading this file gives away parts of the answers.)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import marimo as mo
import numpy as np

Params = dict[str, np.ndarray]


# ---------- data ----------


def moons(n: int = 200, noise: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaved half circles. Returns X (n×2) and y (n,) with labels 0 and 1."""
    from sklearn.datasets import make_moons

    X, y = make_moons(n_samples=n, noise=noise, random_state=seed)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, y.astype(float)


def spirals(n: int = 200, noise: float = 0.08, turns: float = 1.25, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two spiral arms wound around each other. Returns X (n×2) and y (n,) with labels 0 and 1."""
    rng = np.random.default_rng(seed)
    half = n // 2
    r = np.linspace(0.15, 1.0, half)
    theta = r * turns * 2 * np.pi
    arm = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
    X = np.vstack([arm, -arm]) + rng.normal(0, noise * 0.5, (2 * half, 2))
    y = np.concatenate([np.zeros(half), np.ones(half)])
    return X / X.std(axis=0), y


@lru_cache(maxsize=1)
def digits() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The 8×8 digits, scaled to 0..1 and split 80/20. Returns X_train, y_train, X_test, y_test."""
    from sklearn.datasets import load_digits

    data = load_digits()
    X, y = data.data / 16.0, data.target.astype(int)
    order = np.random.default_rng(0).permutation(len(y))
    cut = int(0.8 * len(y))
    train, test = order[:cut], order[cut:]
    return X[train], y[train], X[test], y[test]


def one_hot(y: np.ndarray, k: int) -> np.ndarray:
    """Turn integer labels (n,) into an n×k matrix with a single 1 per row."""
    Y = np.zeros((len(y), k))
    Y[np.arange(len(y)), y.astype(int)] = 1.0
    return Y


def with_ones(X: np.ndarray) -> np.ndarray:
    """Put a column of ones in front of X, so w[0] acts as the bias."""
    return np.column_stack([np.ones(len(X)), X])


# ---------- small reference pieces ----------


def _sigmoid(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-z))


def _softmax(Z: np.ndarray) -> np.ndarray:
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def _output(Z: np.ndarray) -> np.ndarray:
    """Sigmoid for one output column, softmax for several."""
    return _sigmoid(Z) if Z.shape[1] == 1 else _softmax(Z)


def _loss(P: np.ndarray, Y: np.ndarray) -> float:
    """Log loss for one output column, cross-entropy for several."""
    P = np.clip(P, 1e-12, 1 - 1e-12)
    if P.shape[1] == 1:
        return float(-(Y * np.log(P) + (1 - Y) * np.log(1 - P)).mean())
    return float(-(Y * np.log(P)).sum(axis=1).mean())


_ACT: dict[str, tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]] = {
    "relu": (lambda z: np.maximum(0.0, z), lambda z: (z > 0).astype(float)),
    "tanh": (np.tanh, lambda z: 1.0 - np.tanh(z) ** 2),
    "none": (lambda z: z, lambda z: np.ones_like(z)),
}


def svm_scores(X: np.ndarray, y: np.ndarray, steps: int = 300, lr: float = 0.1, C: float = 1.0) -> np.ndarray:
    """Train Exercise 2's linear SVM (hinge loss, gradient steps) and return its score w·x + b for each row."""
    s = 2 * y - 1
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        inside = s * (X @ w + b) < 1
        w -= lr * (w / len(y) - C * (s[inside, None] * X[inside]).sum(axis=0) / len(y))
        b -= lr * (-C * s[inside].sum() / len(y))
    return X @ w + b


# ---------- an L-layer network ----------


def init_net(sizes: tuple[int, ...], scale: float | None, seed: int = 0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Random weights for layers sizes[0] → sizes[1] → ... Entries are normal with std `scale`.

    scale=None picks 1/sqrt(inputs to the layer), which suits a network with no activation.
    """
    rng = np.random.default_rng(seed)
    Ws = [
        rng.normal(0, scale if scale is not None else 1 / np.sqrt(a), (a, b))
        for a, b in zip(sizes[:-1], sizes[1:], strict=True)
    ]
    return Ws, [np.zeros(b) for b in sizes[1:]]


def net_forward(X: np.ndarray, Ws: list[np.ndarray], bs: list[np.ndarray], act: str = "relu") -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Run X through every layer. Returns (Zs, As) where As[0] is X and Zs[-1] holds the output scores."""
    f, _ = _ACT[act]
    Zs, As = [], [X]
    for i, (W, b) in enumerate(zip(Ws, bs, strict=True)):
        Zs.append(As[-1] @ W + b)
        if i < len(Ws) - 1:
            As.append(f(Zs[-1]))
    return Zs, As


def net_backward(
    Zs: list[np.ndarray], As: list[np.ndarray], Ws: list[np.ndarray], D: np.ndarray, act: str = "relu"
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Backprop through every layer, starting from D = ∂L/∂(output scores). Returns (dWs, dbs)."""
    _, df = _ACT[act]
    dWs: list[np.ndarray] = [np.empty(0)] * len(Ws)
    dbs: list[np.ndarray] = [np.empty(0)] * len(Ws)
    for i in reversed(range(len(Ws))):
        dWs[i] = As[i].T @ D
        dbs[i] = D.sum(axis=0)
        if i > 0:
            D = (D @ Ws[i].T) * df(Zs[i - 1])
    return dWs, dbs


def net_proba(X: np.ndarray, Ws: list[np.ndarray], bs: list[np.ndarray], act: str = "relu") -> np.ndarray:
    """Output probabilities of the network, n×k (k=1 means P(class 1))."""
    Zs, _ = net_forward(X, Ws, bs, act)
    return _output(Zs[-1])


def train_net(
    X: np.ndarray,
    Y: np.ndarray,
    sizes: tuple[int, ...],
    act: str = "relu",
    scale: float | None = 0.5,
    lr: float = 0.5,
    epochs: int = 1000,
    batch: int | None = None,
    seed: int = 0,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """Train an L-layer network with plain gradient steps. batch=None means full batch.

    Returns (Ws, bs, losses) with one training loss per epoch, starting with the loss before any step.
    """
    rng = np.random.default_rng(seed + 1)
    Ws, bs = init_net(sizes, scale, seed)
    n = len(X)
    losses = [_loss(net_proba(X, Ws, bs, act), Y)]
    for _ in range(epochs):
        order = rng.permutation(n) if batch else np.arange(n)
        for start in range(0, n, batch or n):
            idx = order[start : start + (batch or n)]
            Zs, As = net_forward(X[idx], Ws, bs, act)
            D = (_output(Zs[-1]) - Y[idx]) / len(idx)
            dWs, dbs = net_backward(Zs, As, Ws, D, act)
            for W, b, dW, db in zip(Ws, bs, dWs, dbs, strict=True):
                W -= lr * dW
                b -= lr * db
        losses.append(_loss(net_proba(X, Ws, bs, act), Y))
    return Ws, bs, losses


def accuracy(P: np.ndarray, y: np.ndarray) -> float:
    """Fraction of rows where the most likely class matches the label y (n,)."""
    P = np.asarray(P, float)
    if P.ndim == 1 or P.shape[1] == 1:
        return float(((P.reshape(-1) > 0.5) == (y > 0.5)).mean())
    return float((P.argmax(axis=1) == y).mean())


# ---------- cached trainings for the diagrams ----------


@lru_cache(maxsize=64)
def toy_net(dataset: str, hidden: int, layers: int = 1, act: str = "relu", epochs: int = 3000) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    """Train `layers` hidden layers of `hidden` units on 'moons' or 'spirals'. Returns (Ws, bs, training accuracy)."""
    X, y = moons() if dataset == "moons" else spirals()
    sizes = (2, *([hidden] * layers), 1)
    scale = None if act == "none" else 0.7
    lr = 0.05 if act == "none" else 0.5
    Ws, bs, _ = train_net(X, y[:, None], sizes, act=act, scale=scale, lr=lr, epochs=epochs)
    return Ws, bs, accuracy(net_proba(X, Ws, bs, act), y)


@lru_cache(maxsize=64)
def digits_net(depth: int, width: int = 32, scale: float = 0.1, lr: float = 0.1, epochs: int = 20, batch: int = 32) -> tuple[list[float], float, float]:
    """Train `depth` hidden ReLU layers on the digits. Returns (loss per epoch, training accuracy, test accuracy)."""
    Xtr, ytr, Xte, yte = digits()
    sizes = (64, *([width] * depth), 10)
    Ws, bs, losses = train_net(Xtr, one_hot(ytr, 10), sizes, scale=scale, lr=lr, epochs=epochs, batch=batch)
    return losses, accuracy(net_proba(Xtr, Ws, bs), ytr), accuracy(net_proba(Xte, Ws, bs), yte)


# ---------- Part 5: starting points ----------


def start_params(mode: str, scale: float, d: int = 2, hidden: int = 16, k: int = 1, seed: int = 0) -> Params:
    """Starting weights for the 2-layer network: mode 'equal' sets every weight to `scale`, 'random' draws normal(0, scale)."""
    if mode == "equal":
        return {
            "W1": np.full((d, hidden), float(scale)),
            "b1": np.zeros(hidden),
            "W2": np.full((hidden, k), float(scale)),
            "b2": np.zeros(k),
        }
    return two_layer_params(d, hidden, k, float(scale), seed)


# ---------- Part 7: how noisy is a minibatch gradient? ----------

BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1437)


@lru_cache(maxsize=16)
def batch_run(batch: int | None, epochs: int = 10, lr: float = 0.1) -> tuple[list[float], float]:
    """Train the 64 → 32 → 10 network on the digits with this batch size (None = full batch).

    Returns (training loss per epoch, training accuracy).
    """
    Xtr, ytr, _, _ = digits()
    Ws, bs, losses = train_net(Xtr, one_hot(ytr, 10), (64, 32, 10), scale=0.1, lr=lr, epochs=epochs, batch=batch)
    return losses, accuracy(net_proba(Xtr, Ws, bs), ytr)


def _flat_gradient(X: np.ndarray, Y: np.ndarray, Ws: list[np.ndarray], bs: list[np.ndarray]) -> np.ndarray:
    """Every ∂L/∂weight of the network on these rows, as one long vector."""
    Zs, As = net_forward(X, Ws, bs)
    dWs, dbs = net_backward(Zs, As, Ws, (_output(Zs[-1]) - Y) / len(X))
    return np.concatenate([g.ravel() for g in (*dWs, *dbs)])


@lru_cache(maxsize=1)
def _noise_setup() -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """A lightly trained digits network, its full gradient, and two fixed directions to look along."""
    Xtr, ytr, _, _ = digits()
    Y = one_hot(ytr, 10)
    Ws, bs, _ = train_net(Xtr, Y, (64, 32, 10), scale=0.1, lr=0.1, epochs=1, batch=32)
    full = _flat_gradient(Xtr, Y, Ws, bs)
    u1 = full / np.linalg.norm(full)
    rng = np.random.default_rng(1)
    singles = np.array([_flat_gradient(Xtr[[i]], Y[[i]], Ws, bs) for i in rng.choice(len(Xtr), 300, replace=False)]) - full
    singles -= np.outer(singles @ u1, u1)
    u2 = np.linalg.svd(singles, full_matrices=False)[2][0]
    return Xtr, Y, Ws, bs, full, u1, u2


@lru_cache(maxsize=32)
def gradient_samples(batch_size: int, count: int = 200) -> tuple[np.ndarray, float, float]:
    """Draw `count` random minibatches and compute each one's gradient at the same weights.

    Returns (points, length of the full gradient, mean squared distance from the full gradient).
    points is count×2: each gradient measured along the full gradient and along the noisiest other direction.
    """
    Xtr, Y, Ws, bs, full, u1, u2 = _noise_setup()
    rng = np.random.default_rng(batch_size)
    grads = np.array(
        [_flat_gradient(Xtr[idx], Y[idx], Ws, bs) for idx in (rng.choice(len(Xtr), batch_size, replace=False) for _ in range(count))]
    )
    spread = float(((grads - full) ** 2).sum(axis=1).mean())
    return np.column_stack([grads @ u1, grads @ u2]), float(np.linalg.norm(full)), spread


# ---------- nudge-and-measure ----------


def numeric_grads(loss_of: Callable[[Params], float], params: Params, h: float = 1e-5) -> Params:
    """Estimate ∂L/∂(every entry of every array) by nudging one entry at a time. Two loss evaluations per entry."""
    grads: Params = {}
    for name, value in params.items():
        g = np.zeros_like(value)
        for index in np.ndindex(value.shape):
            old = value[index]
            value[index] = old + h
            up = loss_of(params)
            value[index] = old - h
            down = loss_of(params)
            value[index] = old
            g[index] = (up - down) / (2 * h)
        grads[name] = g
    return grads


def two_layer_params(d: int, hidden: int, k: int, scale: float = 0.5, seed: int = 0) -> Params:
    """Random parameters for a 2-layer network: W1 (d×hidden), b1, W2 (hidden×k), b2."""
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, scale, (d, hidden)),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0, scale, (hidden, k)),
        "b2": np.zeros(k),
    }


def two_layer_loss(X: np.ndarray, Y: np.ndarray, params: Params) -> float:
    """Loss of the 2-layer ReLU network (log loss for one output column, cross-entropy for several)."""
    A1 = np.maximum(0.0, X @ params["W1"] + params["b1"])
    return _loss(_output(A1 @ params["W2"] + params["b2"]), Y)


@lru_cache(maxsize=32)
def gradient_cost(hidden: int) -> tuple[int, float, float]:
    """Time one full gradient on the digits network with `hidden` units.

    Returns (number of weights, seconds by nudge-and-measure, seconds by backprop).
    The nudge-and-measure time is measured on 40 weights and scaled up.
    """
    Xtr, ytr, _, _ = digits()
    X, Y = Xtr[:256], one_hot(ytr[:256], 10)
    params = two_layer_params(64, hidden, 10)
    count = sum(v.size for v in params.values())

    start = time.perf_counter()
    for _ in range(80):
        two_layer_loss(X, Y, params)
    nudge = (time.perf_counter() - start) / 80 * 2 * count

    Ws, bs = [params["W1"], params["W2"]], [params["b1"], params["b2"]]
    start = time.perf_counter()
    for _ in range(20):
        Zs, As = net_forward(X, Ws, bs)
        net_backward(Zs, As, Ws, (_output(Zs[-1]) - Y) / len(X))
    backprop = (time.perf_counter() - start) / 20
    return count, nudge, backprop


# ---------- keeping diagrams alive while functions are unwritten ----------


def try_run(build: Callable[[], Any], needs: str) -> tuple[Any, mo.Html | None]:
    """Run build(). Returns (result, None), or (None, callout) if a learner function isn't written yet or fails."""
    try:
        with np.errstate(all="ignore"):
            return build(), None
    except NotImplementedError:
        return None, mo.callout(mo.md(f"Write {needs} above to see this."), kind="neutral")
    except Exception as e:  # noqa: BLE001 - show any learner error
        return None, mo.callout(mo.md(f"This needs {needs}, and something in there raised `{type(e).__name__}: {e}`"), kind="danger")


def attempt(build: Callable[[], Any], needs: str) -> Any:
    """Run build() and return what it built, or a callout if a learner function isn't written yet or fails."""
    result, problem = try_run(build, needs)
    return problem if problem is not None else result
