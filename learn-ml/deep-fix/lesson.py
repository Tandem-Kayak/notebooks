# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "plotly",
#     "scikit-learn",
#     "torch",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import math

    import marimo as mo
    import numpy as np
    import torch

    import checks
    import net
    import viz
    return checks, math, mo, net, np, torch, viz


@app.cell
def _(mo):
    mo.md(r"""
    # Fix a deep network

    Exercise 3 ended on a wall: adding layers to your network made it worse.
    Here you measure why, and repair it with three fixes: a starting scale for the weights, normalization, and skip connections.

    **How it works**

    - Each part opens with something that fails. Look at it before you read on.
    - Every formula is followed by a **Read it** table: symbol, how to say it, the code.
    - Functions marked `# TODO` are yours to write. The check under each one turns green when it's right, and the network then runs *your* function.
    - Stuck or curious? Ask Claude. It's set up to give hints, not answers.

    The data is 1,797 handwritten digits, each an 8×8 image flattened to 64 numbers. Every network here has 64 units per layer, so every weight matrix `W` is 64×64.
    You only watch the **training** loss in this exercise. The question is whether a deep network can fit the data at all, not how well it generalizes.
    """)
    return


@app.cell
def _(net):
    X, y = net.load_data()
    return X, y


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 1 · The wall: 30 layers learn nothing

    Two networks, same data, same 300 training steps, same learning rate, weights started as small random numbers (standard deviation 0.1). The only difference is the number of layers.
    A loss of `2.30` is what you get by guessing all ten digits equally.

    Drag the depth down. Where does learning stop?
    """)
    return


@app.cell
def _(X, net, y):
    shallow_plain = net.fit(X, y, depth=3, init_std=0.1)[1]
    return (shallow_plain,)


@app.cell
def _(mo):
    w_depth = mo.ui.slider(3, 40, step=1, value=30, debounce=True, label="layers in the deep network", show_value=True)
    return (w_depth,)


@app.cell
def _(X, mo, net, shallow_plain, viz, w_depth, y):
    _model, _losses = net.fit(X, y, depth=w_depth.value, init_std=0.1)
    _loss, _acc = net.evaluate(_model, X, y)
    mo.vstack(
        [
            w_depth,
            viz.loss_curves({"3 layers": shallow_plain, f"{w_depth.value} layers": _losses}, "Training loss, plain networks"),
            mo.md(f"The {w_depth.value}-layer network gets **{_acc:.0%}** of the training digits right. Guessing gets 10%."),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### What just ran: PyTorch in five lines

    Those networks were trained with PyTorch. It does what you did by hand in Exercise 3, minus the part where you derive gradients.

    ```python
    w = torch.tensor(0.5, requires_grad=True)   # an array that remembers how it gets used
    loss = (w * x - y) ** 2                     # forward pass, written like numpy
    loss.backward()                             # backward pass: fills w.grad
    with torch.no_grad():
        w -= lr * w.grad                        # one step downhill
    ```

    | Exercise 3, by hand | PyTorch |
    |---|---|
    | a numpy array | `torch.tensor`, with the same indexing, `@` and `.sum()` |
    | your forward pass, saving every intermediate value | compute the loss; the tensors record each operation |
    | your backward pass, the chain rule layer by layer | `loss.backward()` |
    | `W -= lr * dW` for every layer | `optimizer.step()` |

    The update rule is the one you already know:

    $$w \leftarrow w - \eta \, \frac{\partial L}{\partial w}$$

    **Read it**

    | Symbol | Say it | torch |
    |---|---|---|
    | $\leftarrow$ | "becomes": assignment, not equality | `w -= ...` |
    | $\eta$ | "eta", the learning rate | `lr` |
    | $L$ | the loss, one number | `loss` |
    | $\frac{\partial L}{\partial w}$ | how much $L$ moves when you nudge $w$ | `w.grad`, after `loss.backward()` |

    One weight, one data point (`x = 2`, `y = 3`). Drag `w`. PyTorch's `w.grad` is the slope of the orange line, and it matches the derivative worked out by hand.
    """)
    return


@app.cell
def _(mo):
    t_w = mo.ui.slider(-1, 4, step=0.05, value=0.5, label="w", show_value=True)
    return (t_w,)


@app.cell
def _(mo, np, t_w, torch, viz):
    _x, _y = 2.0, 3.0
    _w = torch.tensor(float(t_w.value), requires_grad=True)
    _loss = (_w * _x - _y) ** 2
    _loss.backward()
    _ws = np.linspace(-1, 4, 120)
    _by_hand = 2 * (t_w.value * _x - _y) * _x
    mo.hstack(
        [
            mo.vstack(
                [
                    t_w,
                    mo.md(
                        f"`loss.backward()` gives `w.grad = {_w.grad.item():.2f}`\n\n"
                        f"By hand: `2 * (w * x - y) * x = {_by_hand:.2f}`\n\n"
                        "Where is `w.grad` zero?"
                    ),
                ]
            ),
            viz.tangent(_ws, (_ws * _x - _y) ** 2, t_w.value, _loss.item(), _w.grad.item()),
        ],
        justify="start",
        align="center",
        gap=2,
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    The whole training loop (`train` in `net.py`) is the same five ideas:

    ```python
    for _ in range(steps):
        rows = torch.randint(0, len(X), (batch_size,))                  # 1
        loss = nn.functional.cross_entropy(model(X[rows]), y[rows])     # 2
        optimizer.zero_grad()                                           # 3
        loss.backward()                                                 # 4
        optimizer.step()                                                # 5
    ```

    **Which line computes $\frac{\partial L}{\partial w}$ for every weight in the network?**

    - **A.** Line 2
    - **B.** Line 4
    - **C.** Line 5
    """)
    return


@app.cell
def _(mo):
    q_backward = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q_backward,)


@app.cell
def _(checks, mo, q_backward):
    mo.vstack(
        [
            q_backward,
            checks.quiz(
                q_backward.value,
                "B",
                {
                    "A": "Line 2 is the forward pass. It computes $L$ itself, and records the operations so the gradient can be found afterwards.",
                    "B": "`loss.backward()` walks the recorded operations in reverse and fills `.grad` on every parameter. Line 5 then uses those gradients.",
                    "C": "Line 5 is the update $w \\leftarrow w - \\eta \\, \\partial L / \\partial w$. It reads the gradients; line 4 computed them.",
                },
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 2 · Diagnose: look inside

    The loss curve says the 30-layer network is stuck. It doesn't say where or why. For that, measure two things at **every layer**, before any training:

    $$s^{(l)} = \operatorname{std}\!\big(h^{(l)}\big) \qquad\qquad \Big\lVert \frac{\partial L}{\partial W^{(l)}} \Big\rVert_F = \sqrt{\sum_{j}\sum_{k} \Big(\frac{\partial L}{\partial W^{(l)}_{jk}}\Big)^{2}}$$

    **Read it**

    | Symbol | Say it | torch |
    |---|---|---|
    | $^{(l)}$ | "of layer $l$". A label, not a power. Layers run $l = 1 \dots L$ | `model.weights[l - 1]` |
    | $h^{(l)}$ | what layer $l$ hands to layer $l + 1$, one row per example | a tensor of shape `(n, 64)` |
    | $\operatorname{std}$ | standard deviation of all its entries | `h.std()` |
    | $\frac{\partial L}{\partial W^{(l)}}$ | the gradient for layer $l$'s weights. Same shape as $W^{(l)}$ | `W.grad` |
    | $W_{jk}$ | the entry in row $j$, column $k$ | `W[j, k]` |
    | $\sum_j \sum_k$ | sum over every row and every column | `.sum()` |
    | $\lVert \cdot \rVert_F$ | "Frobenius norm": the matrix's size as one number | what you write next |

    The first measures the signal going **forward**. The second measures what comes **back**: if it is near zero, `w -= lr * w.grad` changes nothing.
    """)
    return


@app.cell
def _(torch):
    # TODO (Part 2): the Frobenius norm from the formula above. No .norm() or torch.linalg.
    #   ‖G‖_F = sqrt( Σ_j Σ_k G[j, k]² )
    def frobenius(G: torch.Tensor) -> float:
        """Return the square root of the sum of the squared entries of G."""
        raise NotImplementedError

    return (frobenius,)


@app.cell
def _(checks, frobenius):
    checks.check_frobenius(frobenius)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Both measurements for a freshly built network, on log axes. A healthy network draws two flat lines.

    - At std `0.1`, what is the activation std by layer 30? What would `lr × gradient` do to a weight of size 0.1?
    - Find the weight std where both lines are flat.
    - Go a little above it. What happens to the first step's loss?
    """)
    return


@app.cell
def _(mo):
    s_depth = mo.ui.slider(2, 50, step=1, value=30, label="layers", show_value=True)
    s_std = mo.ui.slider(0.02, 0.4, step=0.01, value=0.1, label="weight std", show_value=True)
    return s_depth, s_std


@app.cell
def _(X, checks, frobenius, mo, net, s_depth, s_std, viz, y):
    def _measure() -> tuple[tuple[list[float], list[float]], float]:
        _model = net.DeepNet(s_depth.value, init_std=s_std.value)
        return net.layer_stats(_model, X, y, size=frobenius), net.evaluate(_model, X, y)[0]

    _result, _problem = checks.attempt(_measure, "`frobenius`")
    if _problem is None:
        (_act, _grad), _loss = _result
        _out = mo.vstack(
            [
                viz.layer_stats({f"weight std {s_std.value:.2f}": (_act, _grad)}),
                mo.md(
                    f"Last layer: activation std `{_act[-1]:.1e}`. First layer: gradient norm `{_grad[0]:.1e}`. "
                    f"Loss before any training: `{_loss:.3g}` (guessing is 2.30)."
                ),
            ]
        )
    else:
        _out = _problem
    mo.vstack([mo.hstack([s_depth, s_std], justify="start", gap=2), _out])
    return


@app.cell
def _(mo):
    mo.md(r"""
    The gradient line is level but tiny, or level but huge. That is because a layer's gradient is a product of two things:
    the signal arriving from the front, and the error arriving from the back. One shrinks going forward, the other shrinks going backward, and every layer gets the product.

    ---
    ## Part 3 · Why depth multiplies: products of matrices

    In Part 2 the activation line is **straight** on a log axis. A straight line on a log axis is the same factor at every layer, and the same factor applied $L$ times is a power: $\text{factor}^L$.
    At weight std 0.1 each layer kept about 0.57 of the signal, and $0.57^{30} \approx 4 \times 10^{-8}$.

    To see where the factor comes from, strip the network down. Without biases and ReLU, 30 layers are 30 matrices multiplied together:

    $$h^{(L)} = W^{(L)} \cdots W^{(2)}\, W^{(1)}\, x = \Big(\prod_{l=1}^{L} W^{(l)}\Big)\, x$$

    How much one matrix can stretch or shrink a vector is bounded by its singular values:

    $$\sigma_{\min}(W)\,\lVert x \rVert \;\le\; \lVert W x \rVert \;\le\; \sigma_{\max}(W)\,\lVert x \rVert$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\prod_{l=1}^{L}$ | "product over $l$ from 1 to $L$". The multiplying cousin of $\sum$ | a loop: `h = W @ h` |
    | $W^{(L)} \cdots W^{(1)} x$ | the **rightmost** matrix touches $x$ first | `for W in Ws: h = W @ h` |
    | $\lVert x \rVert$ | the length of $x$ | `np.linalg.norm(x)`, which is `np.sqrt((x ** 2).sum())` |
    | $\sigma_{\max}(W)$ | largest singular value: the most $W$ stretches any vector | `np.linalg.svd(W, compute_uv=False)[0]` |
    | $\sigma_{\min}(W)$ | smallest singular value: the most $W$ shrinks any vector | `np.linalg.svd(W, compute_uv=False)[-1]` |
    | $\le$ | less than or equal | `<=` |

    Exercise 3 kept a whole batch as rows and wrote a layer as `X @ W`. This part follows one example as a column vector, so a layer is `W @ x`, which is how papers and PyTorch write it. It is the same layer, transposed.
    """)
    return


@app.cell
def _(np):
    # TODO (Part 3): the length of x after each matrix.
    #   n_l = ‖ W^(l) ⋯ W^(1) x ‖    for l = 0, 1, ..., L        (n_0 is ‖x‖ itself)
    # Ws is the list [W^(1), W^(2), ..., W^(L)]. Return a list of L + 1 numbers. Don't change x in place.
    def signal_norms(Ws: list[np.ndarray], x: np.ndarray) -> list[float]:
        """Return the length of x before any matrix, then after each one."""
        raise NotImplementedError

    return (signal_norms,)


@app.cell
def _(checks, signal_norms):
    checks.check_signal_norms(signal_norms)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Random 64×64 matrices, each entry drawn with the standard deviation on the slider. One such matrix stretches a typical vector by about `std × √64`: call that the **gain**.

    - Find the std where the length stays roughly level. What is the gain there?
    - At that std, look right: the product still stretches some directions enormously more than others. Getting the average right is not the whole story. Part 6 comes back to this.
    """)
    return


@app.cell
def _(mo):
    p_std = mo.ui.slider(0.05, 0.25, step=0.005, value=0.1, label="entry std", show_value=True)
    p_depth = mo.ui.slider(1, 50, step=1, value=30, label="matrices, L", show_value=True)
    return p_depth, p_std


@app.cell
def _(checks, mo, np, p_depth, p_std, signal_norms, viz):
    _rng = np.random.default_rng(3)
    _unit = [_rng.normal(0, 1, (64, 64)) for _ in range(50)]
    _x = _rng.normal(0, 1, 64)
    _Ws = [p_std.value * _W for _W in _unit[: p_depth.value]]  # the same matrices at every slider setting, rescaled
    _gain = p_std.value * 8
    _norms, _problem = checks.attempt(lambda: [float(_n) for _n in signal_norms(_Ws, _x)], "`signal_norms`")
    if _problem is None:
        _product = np.linalg.multi_dot(_Ws[::-1]) if len(_Ws) > 1 else _Ws[0]
        _out = viz.depth_product(
            _norms,
            np.linalg.norm(_x) * _gain ** np.arange(len(_norms)),
            np.linalg.svd(_Ws[0], compute_uv=False),
            np.linalg.svd(_product, compute_uv=False),
        )
    else:
        _out = _problem
    mo.vstack([mo.hstack([p_std, p_depth, mo.md(f"gain = {p_std.value:.3f} × 8 = **{_gain:.2f}** per matrix")], justify="start", gap=2), _out])
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Which code computes $\lVert W^{(3)}\, W^{(2)}\, W^{(1)}\, x \rVert$?**

    - **A.** `np.linalg.norm(W1 @ W2 @ W3 @ x)`
    - **B.** `np.linalg.norm(W3 @ W2 @ W1 @ x)`
    - **C.** `np.linalg.norm(W3) * np.linalg.norm(W2) * np.linalg.norm(W1) * np.linalg.norm(x)`
    """)
    return


@app.cell
def _(mo):
    q_order = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q_order,)


@app.cell
def _(checks, mo, q_order):
    mo.vstack(
        [
            q_order,
            checks.quiz(
                q_order.value,
                "B",
                {
                    "A": "That applies `W3` to `x` first. In the formula the matrix written next to $x$ acts first, and that is $W^{(1)}$.",
                    "B": "The code reads in the same order as the formula: `W1` is next to `x`, so it acts first.",
                    "C": "That multiplies four separate sizes. It is an upper limit on the answer, not the answer: the length depends on which directions the matrices stretch, not only on how big they are.",
                },
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 4 · How big should the weights be? Variance through one layer

    In Part 2 you found a weight std that works by dragging a slider. That number is only good for layers with 64 inputs.
    Below is one layer on its own: 2,000 ReLU units, each summing `fan_in` inputs. The slider starts at the std that was right for 64 inputs, on a layer with 512.

    - What does one layer do to the mean square of the signal? What would 30 do?
    - For each `fan_in`, find the std that makes the bar green. What is the pattern?
    """)
    return


@app.cell
def _(mo):
    v_fan = mo.ui.slider(steps=[8, 32, 50, 128, 200, 512], value=512, label="fan_in (inputs per unit)", show_value=True)
    v_std = mo.ui.slider(0.025, 0.6, step=0.0125, value=0.175, label="weight std", show_value=True)
    return v_fan, v_std


@app.cell
def _(mo, np, v_fan, v_std, viz):
    _rng = np.random.default_rng(0)
    _x = np.maximum(_rng.normal(0, 1, v_fan.value), 0) * np.sqrt(2)  # like the output of an earlier ReLU layer
    _ms_in = float((_x**2).mean())
    _W = _rng.normal(0, v_std.value, (2000, v_fan.value))
    _z = _W @ _x
    _ms_out = float((np.maximum(_z, 0) ** 2).mean())
    mo.vstack(
        [
            mo.hstack([v_fan, v_std], justify="start", gap=2),
            viz.variance_one_layer(_z, v_fan.value * v_std.value**2 * _ms_in, _ms_in, _ms_out),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    The pattern has a formula. Unit $k$ computes $z_k = \sum_j W_{kj}\, x_j$. If the weights are drawn independently with mean 0:

    $$\operatorname{Var}(z_k) = \text{fan\_in} \cdot \operatorname{Var}(w) \cdot \mathbb{E}[x^2]$$

    ReLU then zeroes the negative half, which halves the mean square: $\mathbb{E}[\operatorname{relu}(z)^2] = \tfrac{1}{2}\operatorname{Var}(z)$.
    So one layer multiplies $\mathbb{E}[x^2]$ by $\tfrac{1}{2} \cdot \text{fan\_in} \cdot \operatorname{Var}(w)$. Set that to 1:

    $$\operatorname{Var}(w) = \frac{2}{\text{fan\_in}}$$

    This is **He initialization** (He et al., 2015).

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\sum_j W_{kj}\, x_j$ | row $k$ of $W$ dotted with $x$ | `W[k] @ x` |
    | $\text{fan\_in}$ | how many inputs one unit sums | `W.shape[1]` |
    | $\operatorname{Var}(w)$ | variance of the weights: the **square** of their std | `W.var()`, or `std ** 2` |
    | $\mathbb{E}[x^2]$ | "expected value of x squared": the average of the squares | `(x ** 2).mean()` |
    | $\operatorname{relu}(z)$ | $z$ with negatives set to 0 | `np.maximum(z, 0)` |
    """)
    return


@app.cell
def _(math):
    # TODO (Part 4): the weight standard deviation that keeps E[x²] steady through a ReLU layer.
    #   Var(w) = 2 / fan_in
    def he_std(fan_in: int) -> float:
        """Return the He standard deviation for a unit with fan_in inputs."""
        raise NotImplementedError

    return (he_std,)


@app.cell
def _(checks, he_std):
    checks.check_he_std(he_std)
    return


@app.cell
def _(mo):
    mo.md(r"""
    The network accepts a function for its starting scale: `net.DeepNet(30, init_std=he_std)` calls yours.
    Here are the Part 2 measurements again, before any training, for the old scale and for yours.
    """)
    return


@app.cell
def _(X, checks, he_std, net, viz, y):
    def _measure() -> dict[str, tuple[list[float], list[float]]]:
        return {
            "weight std 0.1": net.layer_stats(net.DeepNet(30, init_std=0.1), X, y),
            "your he_std": net.layer_stats(net.DeepNet(30, init_std=he_std), X, y),
        }

    _series, _problem = checks.attempt(_measure, "`he_std`")
    _problem or viz.layer_stats(_series, "30 layers, before training")
    return


@app.cell
def _(mo):
    mo.md(r"""
    And the training run from Part 1, repeated with your scale:
    """)
    return


@app.cell
def _(X, checks, he_std, net, y):
    he_runs, he_problem = checks.attempt(
        lambda: {
            "3 layers": net.fit(X, y, depth=3, init_std=he_std)[1],
            "30 layers": net.fit(X, y, depth=30, init_std=he_std)[1],
        },
        "`he_std`",
    )
    return he_problem, he_runs


@app.cell
def _(X, he_problem, he_runs, mo, net, viz, y):
    if he_problem is None:
        _plain = net.fit(X, y, depth=30, init_std=0.1)[1]
        _out = mo.vstack(
            [
                viz.loss_curves(
                    {"30 layers, std 0.1": _plain, "30 layers, your he_std": he_runs["30 layers"], "3 layers, your he_std": he_runs["3 layers"]},
                    "Training loss",
                ),
                mo.md("The 30-layer network has left 2.30: it learns now. It is still far behind the 3-layer one."),
            ]
        )
    else:
        _out = he_problem
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 5 · Normalization: hold the statistics in place

    The obvious way to speed up the 30-layer network is a larger learning rate. Try it.
    The left plot is the loss. The right plots are the Part 2 measurements, before training and after 300 steps.

    - What happens to the loss as the learning rate goes up?
    - `he_std` made the lines flat at step 0. Are they still flat at step 300?
    """)
    return


@app.cell
def _(mo):
    n_lr = mo.ui.slider(steps=[0.02, 0.05, 0.1, 0.2, 0.3], value=0.05, debounce=True, label="learning rate η", show_value=True)
    return (n_lr,)


@app.cell
def _(X, checks, he_std, n_lr, net, y):
    def _run() -> dict[str, object]:
        _model = net.DeepNet(30, init_std=he_std)
        _before = net.layer_stats(_model, X, y)
        _losses = net.train(_model, X, y, lr=n_lr.value)
        return {"losses": _losses, "before": _before, "after": net.layer_stats(_model, X, y), "accuracy": net.evaluate(_model, X, y)[1]}

    drift, drift_problem = checks.attempt(_run, "`he_std`")
    return drift, drift_problem


@app.cell
def _(drift, drift_problem, mo, n_lr, viz):
    if drift_problem is None:
        _out = mo.vstack(
            [
                viz.loss_curves({f"30 layers, he_std, η = {n_lr.value}": drift["losses"]}, f"Training loss: {drift['accuracy']:.0%} of training digits right after 300 steps"),
                viz.layer_stats({"step 0": drift["before"], "step 300": drift["after"]}, "The same network before and after training"),
            ]
        )
    else:
        _out = drift_problem
    mo.vstack([n_lr, _out])
    return


@app.cell
def _(mo):
    mo.md(r"""
    `he_std` sets the statistics once, at step 0. Every update moves the weights, and nothing puts the statistics back. The larger the step, the further they drift.

    The fix is one you have used before: Exercise 1's standardization. There you applied it once, to the input features. Here you apply it to **every layer's** $z$, on every batch, so the statistics cannot drift. $z$ has one row per example in the batch and one column per unit:

    $$\hat z_{ij} = \frac{z_{ij} - \mu_j}{\sigma_j + \varepsilon} \qquad \mu_j = \frac{1}{n}\sum_{i=1}^{n} z_{ij} \qquad \sigma_j = \text{the standard deviation of column } j$$

    **Read it**

    | Symbol | Say it | torch |
    |---|---|---|
    | $z_{ij}$ | example $i$ (row), unit $j$ (column) | `z[i, j]` |
    | $\mu_j$ | "mu j": the mean of column $j$ over the batch | `z.mean(dim=0)` |
    | $\frac{1}{n}\sum_{i=1}^{n}$ | average over the $n$ rows | `.mean(dim=0)` |
    | $\sigma_j$ | "sigma j": the std of column $j$. (Not a singular value: same letter, different job) | `z.std(dim=0)` |
    | $\varepsilon$ | "epsilon": a tiny constant so you never divide by 0 | `1e-5` |
    | $\hat z$ | "z hat": the normalized version | the return value |
    """)
    return


@app.cell
def _(torch):
    # TODO (Part 5): standardize each column of z over the batch, from the formula above. Use ε = 1e-5.
    # Use torch operations only, so that autograd can work out the gradient for you.
    def normalize(z: torch.Tensor) -> torch.Tensor:
        """Return z with every column shifted to mean 0 and scaled to std 1."""
        raise NotImplementedError

    return (normalize,)


@app.cell
def _(checks, normalize):
    checks.check_normalize(normalize)
    return


@app.cell
def _(mo):
    mo.md(r"""
    You did not write a backward pass for `normalize`. You built it from torch operations, so `loss.backward()` differentiates through it. That is the point of autograd.

    Two things real libraries add, which `net.py` keeps simple:

    - **A learned scale and shift.** Forcing every unit to mean 0 and std 1 might be the wrong thing for some layer, so the network computes `scale * normalize(z) + shift`, with `scale` and `shift` trained like any other weight. They start at 1 and 0.
    - **Running statistics.** $\mu_j$ and $\sigma_j$ come from the batch, so a prediction depends on which other examples share the batch. Libraries such as `nn.BatchNorm1d` keep a running average of both during training and use that at test time. This lesson always uses the batch's own.

    Same 30-layer network, same learning-rate slider as above, now running your `normalize` in every layer. Push the learning rate back up.
    """)
    return


@app.cell
def _(X, checks, he_std, n_lr, net, normalize, y):
    def _run() -> dict[str, object]:
        _model = net.DeepNet(30, init_std=he_std, normalize=normalize)
        _before = net.layer_stats(_model, X, y)
        _losses = net.train(_model, X, y, lr=n_lr.value)
        return {"losses": _losses, "before": _before, "after": net.layer_stats(_model, X, y), "accuracy": net.evaluate(_model, X, y)[1]}

    normed, normed_problem = checks.attempt(_run, "`he_std` and `normalize`")
    return normed, normed_problem


@app.cell
def _(drift, drift_problem, mo, n_lr, normed, normed_problem, viz):
    if normed_problem is None and drift_problem is None:
        _out = mo.vstack(
            [
                n_lr,
                viz.loss_curves(
                    {"30 layers, he_std": drift["losses"], "30 layers, he_std + your normalize": normed["losses"]},
                    f"Training loss at η = {n_lr.value}: {normed['accuracy']:.0%} of training digits right with normalize",
                ),
                viz.layer_stats({"step 0": normed["before"], "step 300": normed["after"]}, "With normalize: before and after training"),
            ]
        )
    else:
        _out = normed_problem or drift_problem
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    The activation line now stays close to flat through training, and no learning rate on the slider sends the network back to guessing. Look at the gradient plot at step 0, though: it is no longer level. Keep that in mind for Part 6.

    ---
    ## Part 6 · Skip connections: deeper should not be worse

    Both networks below use your `he_std` and your `normalize`. Same data, same 300 steps, same learning rate.
    """)
    return


@app.cell
def _(X, checks, he_std, net, normalize, y):
    shallow_norm, shallow_norm_problem = checks.attempt(
        lambda: net.fit(X, y, depth=3, init_std=he_std, normalize=normalize)[1], "`he_std` and `normalize`"
    )
    return shallow_norm, shallow_norm_problem


@app.cell
def _(X, checks, he_std, net, normalize, y):
    def _run() -> dict[str, object]:
        _model = net.DeepNet(30, init_std=he_std, normalize=normalize)
        _stats = net.layer_stats(_model, X, y)
        return {"losses": net.train(_model, X, y), "stats": _stats}

    deep_norm, deep_norm_problem = checks.attempt(_run, "`he_std` and `normalize`")
    return deep_norm, deep_norm_problem


@app.cell
def _(deep_norm, deep_norm_problem, mo, shallow_norm, shallow_norm_problem, viz):
    if deep_norm_problem is None and shallow_norm_problem is None:
        _grad = deep_norm["stats"][1]
        _out = mo.vstack(
            [
                viz.loss_curves({"3 layers": shallow_norm, "30 layers": deep_norm["losses"]}, "Training loss, both with he_std and normalize"),
                viz.layer_stats({"30 layers, before training": deep_norm["stats"]}),
                mo.md(f"Gradient norm at layer 1: `{_grad[0]:.1f}`. At layer 30: `{_grad[-1]:.2f}`. That is a factor of **{_grad[0] / _grad[-1]:.0f}** from back to front."),
            ]
        )
    else:
        _out = deep_norm_problem or shallow_norm_problem
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    This is the wall that is hard to explain away. The 30-layer network trains, but after the same number of steps it fits the **training** data worse than the 3-layer one.
    It should not. In principle a 30-layer network can do whatever a 3-layer one does: the other 27 layers only have to pass their input along. Gradient descent does not find that.

    The same thing shows up at full scale. He et al. (2015) open the ResNet paper with a 56-layer plain network that has higher training error than a 20-layer one on CIFAR-10. That network also had normalization and careful initialization.

    The measurements say why. Forward is flat, because `normalize` forces it. Backward is not: the gradient still passes through 30 matrices, and nothing normalizes it.

    The fix: make "pass the input through unchanged" the starting point. Each block adds a correction to its input and no longer replaces it:

    $$x^{(l)} = x^{(l-1)} + f_l\big(x^{(l-1)}\big)$$

    **Read it**

    | Symbol | Say it | torch |
    |---|---|---|
    | $x^{(l-1)}$ | what block $l$ receives. $x^{(0)}$ is the network's input | `x`, before the block |
    | $f_l$ | block $l$: weights, your `normalize`, ReLU | `blocks[l - 1]`, a function |
    | $x^{(l-1)} + \dots$ | the **skip connection**: the input goes around the block and is added back | `x + ...` |

    The plain network is the same line without the skip: $x^{(l)} = f_l\big(x^{(l-1)}\big)$, which in code is

    ```python
    def run_plain(x, blocks):
        for f in blocks:
            x = f(x)
        return x
    ```
    """)
    return


@app.cell
def _(torch):
    # TODO (Part 6): run x through every block with a skip connection around each one.
    #   x^(l) = x^(l-1) + f_l( x^(l-1) )      for l = 1, ..., L
    # blocks is the list [f_1, f_2, ..., f_L]. Each f takes a tensor and returns one of the same shape.
    def forward_skip(x: torch.Tensor, blocks: list) -> torch.Tensor:
        """Return x after all the blocks, each with its own skip connection."""
        raise NotImplementedError

    return (forward_skip,)


@app.cell
def _(checks, forward_skip):
    checks.check_forward_skip(forward_skip)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Why it helps is Part 3 again. Going backward, the gradient is multiplied once per block by that block's **Jacobian**. Differentiate the skip formula:

    $$\frac{\partial x^{(l)}}{\partial x^{(l-1)}} = I + \frac{\partial f_l}{\partial x^{(l-1)}}$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\frac{\partial x^{(l)}}{\partial x^{(l-1)}}$ | the Jacobian, a matrix: entry $(j, k)$ is how much output $j$ moves when you nudge input $k$ | a `(64, 64)` array |
    | $I$ | the identity matrix: it leaves every vector alone, so all its singular values are 1 | `np.eye(64)` |
    | $\frac{\partial f_l}{\partial x^{(l-1)}}$ | the block's own Jacobian, what a plain network has by itself | `eps * W` below |

    A plain network multiplies 30 arbitrary matrices. A skip network multiplies 30 matrices of the form "identity plus something".
    Below, `W` is random with gain 1 (the best a plain network can do, from Part 3) and `ε` sets how big the "something" is.

    - At 30 matrices, how far apart are the plain product's largest and smallest singular values? The skip product's?
    - How large can `ε` get before the skip product spreads out too?
    """)
    return


@app.cell
def _(mo):
    k_depth = mo.ui.slider(1, 50, step=1, value=30, label="matrices, L", show_value=True)
    k_eps = mo.ui.slider(0.0, 1.0, step=0.05, value=0.2, label="ε, size of the block's own part", show_value=True)
    return k_depth, k_eps


@app.cell
def _(k_depth, k_eps, mo, np, viz):
    _rng = np.random.default_rng(0)
    _Ws = [_rng.normal(0, 1 / 8, (64, 64)) for _ in range(k_depth.value)]
    _plain, _skip = np.eye(64), np.eye(64)
    for _W in _Ws:
        _plain = _W @ _plain
        _skip = (np.eye(64) + k_eps.value * _W) @ _skip
    mo.vstack(
        [
            mo.hstack([k_depth, k_eps], justify="start", gap=2),
            viz.skip_singular_values(np.linalg.svd(_plain, compute_uv=False), np.linalg.svd(_skip, compute_uv=False), k_depth.value),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    Now the real network. `net.DeepNet(30, init_std=he_std, normalize=normalize, run_blocks=forward_skip)` runs all three of your functions.
    """)
    return


@app.cell
def _(X, checks, forward_skip, he_std, net, normalize, y):
    def _run() -> dict[str, object]:
        _model = net.DeepNet(30, init_std=he_std, normalize=normalize, run_blocks=forward_skip)
        _stats = net.layer_stats(_model, X, y)
        _losses = net.train(_model, X, y)
        return {"losses": _losses, "stats": _stats, "accuracy": net.evaluate(_model, X, y)[1]}

    deep_skip, deep_skip_problem = checks.attempt(_run, "`he_std`, `normalize` and `forward_skip`")
    return deep_skip, deep_skip_problem


@app.cell
def _(deep_norm, deep_norm_problem, deep_skip, deep_skip_problem, mo, shallow_norm, shallow_norm_problem, viz):
    if deep_skip_problem is None and deep_norm_problem is None and shallow_norm_problem is None:
        _grad = deep_skip["stats"][1]
        _out = mo.vstack(
            [
                viz.loss_curves(
                    {"3 layers": shallow_norm, "30 layers, no skips": deep_norm["losses"], "30 layers, your forward_skip": deep_skip["losses"]},
                    f"Training loss: {deep_skip['accuracy']:.1%} of training digits right with skips",
                ),
                viz.layer_stats({"no skips": deep_norm["stats"], "your forward_skip": deep_skip["stats"]}, "30 layers, before training"),
                mo.md(
                    f"With skips the gradient norm goes from `{_grad[0]:.2f}` at layer 1 to `{_grad[-1]:.2f}` at layer 30: a factor of **{_grad[0] / _grad[-1]:.0f}**.\n\n"
                    "The activation line now climbs gently, because every block adds to what is already there. That is growth by addition, not by multiplication, and `normalize` inside each block handles it."
                ),
            ]
        )
    else:
        _out = deep_skip_problem or deep_norm_problem or shallow_norm_problem
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Done 🎉

    You took a 30-layer network from learning nothing to matching a 3-layer one, with about ten lines of your own code. When a network won't train, plot the two Part 2 measurements per layer and read them like this:

    | What you see | What it means | Fix |
    |---|---|---|
    | Loss sits at the guessing value from step 0. Activation std falls in a straight line on a log axis. Every gradient is near zero. | Weights too small: the signal dies on the way forward. | Scale the starting weights by `fan_in` (`he_std`). |
    | Loss is huge or `nan` at step 0. Activation std climbs in a straight line. | Weights too large: the signal explodes. | The same. |
    | Flat at step 0, bent after some training. A larger learning rate makes it worse. | Nothing holds the statistics in place once the weights move. | `normalize` every layer. |
    | Activations flat, gradient much larger at the first layer than the last. Deeper fits the training data worse than shallower. | The gradient is a product of one Jacobian per layer. | Skip connections (`forward_skip`). |

    **The four exercises, in one line each**

    1. **Linear regression.** Predictions are `X @ w`; the best `w` is a projection; the shape of the loss comes from the eigenvalues of `X.T @ X`.
    2. **SVM.** A boundary is a hyperplane; distance to it is a dot product over a norm; a kernel is a matrix of inner products.
    3. **Deep network.** Layers compose; backprop is the chain rule written as matrix products.
    4. **Fixing depth.** A product of many matrices is ruled by singular values; variance sets the starting scale; identity plus a small change keeps the product tame.

    Some things to ask Claude about next:

    - Why is the gradient line level in a plain network, when the activations shrink at every layer?
    - What changes if the layers use `tanh` in place of ReLU? (`net.DeepNet(..., activation="tanh")` lets you try. Is `2 / fan_in` still right?)
    - Why does a skip network without `normalize` blow up?
    """)
    return


if __name__ == "__main__":
    app.run()
