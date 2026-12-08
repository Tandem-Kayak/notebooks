# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "plotly",
#     "scikit-learn",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np

    import checks
    import provided
    import viz
    return checks, mo, np, provided, viz


@app.cell
def _(mo):
    mo.md(r"""
    # Exercise 3 · A classic deep network

    Exercise 2 ended on two walls. The SVM tells you a side and a distance, but not a probability. And its kernel is a feature map that you had to pick by hand.

    Here you fix both. A sigmoid and a new loss turn scores into probabilities. Then hidden layers learn the feature map from the data. You'll write a 2-layer network in numpy, backprop included, and train it on handwritten digits.

    **How it works**

    - Every part opens with something that fails. Look at it before reading on.
    - Every formula is followed by a **Read it** table: the symbol, how to say it, and the numpy that computes it.
    - Functions marked `# TODO` are yours to write. The check under each one turns green when it's right.
    - Stuck or curious? Ask Claude. It's set up to give hints, not answers.

    **Conventions.** `X` is n×d: one row per example, one column per feature. Rows are indexed by i. From here on labels are `y ∈ {0, 1}` (Exercise 2 used −1 and +1).

    📺 Optional: 3Blue1Brown's neural network series, Ch 1 *But what is a neural network?* and Ch 2 *Gradient descent, how neural networks learn*.
    """)
    return


@app.cell
def _(provided):
    moons_X, moons_y = provided.moons()
    moons_Xb = provided.with_ones(moons_X)  # a column of ones in front, so w[0] is the bias
    spiral_X, spiral_y = provided.spirals()
    X_train, y_train, X_test, y_test = provided.digits()
    return (
        X_test,
        X_train,
        moons_X,
        moons_Xb,
        moons_y,
        spiral_X,
        spiral_y,
        y_test,
        y_train,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 1 · From margins to probabilities

    **The wall.** Below is Exercise 2's linear SVM, trained on 200 points. Each dot is one point's score `w·x + b`.
    The sign gives the class. But "how sure are you?" has no answer: the scores are not probabilities, and nothing keeps them between 0 and 1.
    """)
    return


@app.cell
def _(moons_X, moons_y, provided, viz):
    viz.score_wall(provided.svm_scores(moons_X, moons_y), moons_y)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The fix, step 1: squash the score.** The sigmoid maps any score to a number between 0 and 1.

    $$\sigma(z) = \frac{1}{1 + e^{-z}}$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $z$ | the score, any real number | `z = X @ w` |
    | $e^{-z}$ | "e to the minus z" | `np.exp(-z)` |
    | $\sigma(z)$ | "sigmoid of z": 0.5 at z = 0, near 1 for big z, near 0 for very negative z | yours to write |

    The model's claim is now $p = \sigma(z)$: "the probability that this point is class 1".
    """)
    return


@app.cell
def _(np):
    # TODO (Part 1): the formula above, for a number or an array of any shape.
    def sigmoid(z: np.ndarray) -> np.ndarray:
        """Return σ(z), entry by entry."""
        raise NotImplementedError

    return (sigmoid,)


@app.cell
def _(checks, sigmoid):
    checks.check_sigmoid(sigmoid)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Step 2: score the probabilities.** Take one point, and call its **margin** m: the score, signed so that positive means "right side of the boundary".
    Drag m. On the left, the probability the model gives to the true class. On the right, what that costs under Exercise 2's hinge loss and under the new **log loss**.

    Where does each loss reach exactly zero? Which one keeps pushing on a point that's already right?
    """)
    return


@app.cell
def _(mo):
    p1_m = mo.ui.slider(-4, 4, step=0.1, value=-1.0, label="margin m", show_value=True)
    return (p1_m,)


@app.cell
def _(mo, p1_m, viz):
    mo.vstack([p1_m, viz.sigmoid_and_losses(p1_m.value)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    Where the log loss comes from. Write $p_i$ for the model's probability that row i is class 1. The probability the model gave to *all the labels that actually happened* is the **likelihood**:

    $$\prod_{i=1}^{n} p_i^{\,y_i}\,(1-p_i)^{1-y_i}$$

    Multiplying 200 numbers below 1 underflows, so take the log (a product becomes a sum), flip the sign so that lower is better, and average:

    $$L(w) = -\frac{1}{n}\sum_{i=1}^{n}\Big[\,y_i \log p_i + (1-y_i)\log(1-p_i)\Big]$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\prod_{i=1}^{n}$ | "the product over every row i". Σ adds, Π multiplies | `.prod()` |
    | $p_i^{\,y_i}(1-p_i)^{1-y_i}$ | an if/else written with exponents: $p_i$ when $y_i = 1$, otherwise $1 - p_i$ | `np.where(y == 1, p, 1 - p)` |
    | $\log$ | the natural log | `np.log` |
    | $-\log p$ | "surprise": 0 when p = 1, large when p is near 0 | `-np.log(p)` |
    | $L(w)$ | the **log loss**, also called binary cross-entropy: the average surprise at the true labels | yours to write |
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Notation check.** Which line computes the likelihood $\prod_{i} p_i^{\,y_i}(1-p_i)^{1-y_i}$?

    - **A** `(p ** y * (1 - p) ** (1 - y)).prod()`
    - **B** `(p * y + (1 - p) * (1 - y)).sum()`
    - **C** `np.where(y == 1, p, 1 - p).mean()`
    """)
    return


@app.cell
def _(mo):
    q1 = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q1,)


@app.cell
def _(checks, mo, q1):
    mo.vstack(
        [
            q1,
            checks.quiz(
                q1.value,
                "A",
                {
                    "A": "A is the formula, symbol for symbol: the exponents pick `p` or `1 - p`, and `.prod()` is the Π.",
                    "B": "B picks the right number for each row (`p` or `1 - p`), but then adds them. Π means multiply.",
                    "C": "C picks the right number for each row, but averages them. Π means multiply them all together.",
                },
            ),
        ]
    )
    return


@app.cell
def _(np):
    # TODO (Part 1): the log loss formula above. p and y are vectors of the same length; y holds 0s and 1s.
    def log_loss(p: np.ndarray, y: np.ndarray) -> float:
        """Return the average surprise of predictions p at the true labels y."""
        raise NotImplementedError

    return (log_loss,)


@app.cell
def _(checks, log_loss):
    checks.check_log_loss(log_loss)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Step 3: train it.** With $p = \sigma(Xw)$, the gradient of the log loss is

    $$\nabla_w L = \frac{1}{n}\, X^\top (p - y)$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\nabla_w L$ | "the gradient of L with respect to w": one slope per weight, same shape as w | `grad` |
    | $X^\top$ | "X transpose" | `X.T` |
    | $p - y$ | prediction minus target, one entry per row | `p - y` |

    Compare Exercise 1, where the gradient of the squared error was $\frac{2}{n} X^\top (Xw - y)$. Same shape: `X.T @ (prediction − target)`. Only the prediction changed.

    This model is called **logistic regression**. Here `X` has a column of ones in front, so `w[0]` is the bias.
    """)
    return


@app.cell
def _(np, sigmoid):
    # TODO (Part 1): the gradient formula above. Use your sigmoid.
    def logistic_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Return the gradient of the log loss at w: a vector the same shape as w."""
        raise NotImplementedError

    return (logistic_grad,)


@app.cell
def _(checks, logistic_grad, moons_Xb, moons_y):
    checks.check_logistic_grad(logistic_grad, moons_Xb, moons_y)
    return


@app.cell
def _(logistic_grad, np):
    # Not a TODO: the gradient descent loop from Exercise 1, running on your gradient.
    def fit_logistic(X: np.ndarray, y: np.ndarray, lr: float, steps: int) -> np.ndarray:
        """Gradient descent on the log loss, starting from w = 0."""
        w = np.zeros(X.shape[1])
        for _ in range(steps):
            w = w - lr * logistic_grad(X, y, w)
        return w

    return (fit_logistic,)


@app.cell
def _(mo):
    mo.md(r"""
    Your logistic regression on the two moons. The shading is the probability, from blue (class 0) to orange (class 1); the black line is p = 0.5.

    Give it as many steps as you like. What accuracy does it stop at, and why can't it do better?
    """)
    return


@app.cell
def _(mo):
    p1_lr = mo.ui.slider(0.05, 2.0, step=0.05, value=0.5, label="learning rate", show_value=True)
    p1_steps = mo.ui.slider(0, 3000, step=50, value=200, label="steps", show_value=True)
    return p1_lr, p1_steps


@app.cell
def _(
    fit_logistic,
    mo,
    moons_X,
    moons_Xb,
    moons_y,
    p1_lr,
    p1_steps,
    provided,
    sigmoid,
    viz,
):
    def _build():
        w = fit_logistic(moons_Xb, moons_y, p1_lr.value, p1_steps.value)
        return viz.decision(
            moons_X,
            moons_y,
            lambda G: sigmoid(provided.with_ones(G) @ w),
            f"logistic regression after {p1_steps.value} steps",
        )

    mo.vstack([mo.hstack([p1_lr, p1_steps], justify="start", gap=2), provided.attempt(_build, "`sigmoid` and `logistic_grad`")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 2 · More layers, same line

    **The wall.** Probabilities: solved. But the boundary is a straight line, and the moons aren't.

    The obvious move is to stack layers: feed the scores into another matrix, and another. Below, a network of matrices multiplied one after another has been trained for you. Add layers. Watch the boundary and the accuracy.
    """)
    return


@app.cell
def _(mo):
    p2_extra = mo.ui.slider(0, 5, step=1, value=0, label="extra layers (8 units each)", show_value=True)
    return (p2_extra,)


@app.cell
def _(collapse, mo, moons_X, moons_y, np, p2_extra, provided, viz):
    def _build():
        Ws, bs, _ = provided.toy_net("moons", 8, p2_extra.value, "none", 1500)
        W, b = Ws[0], bs[0]
        try:
            for W_next, b_next in zip(Ws[1:], bs[1:], strict=True):
                W, b = collapse(W, b, W_next, b_next)
            dashed = (np.ravel(W), float(np.ravel(b)[0]))
            note = "white dashes: the single matrix your collapse folds it into"
        except NotImplementedError:
            dashed, note = None, "write collapse below to overlay the single matrix it folds into"
        return viz.decision(
            moons_X,
            moons_y,
            lambda G: provided.net_proba(G, Ws, bs, "none"),
            f"{len(Ws)} matrices in a row\n{note}",
            dashed=dashed,
        )

    mo.vstack([p2_extra, provided.attempt(_build, "`collapse`")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Why.** A layer takes its input rows, multiplies by a matrix and adds a bias. Two layers in a row:

    $$(XW_1 + b_1)\,W_2 + b_2 \;=\; X\,(W_1 W_2) + (b_1 W_2 + b_2)$$

    The right-hand side is *one* layer, with weights $W_1W_2$ and bias $b_1W_2 + b_2$. Stacking bought nothing.

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $W_1$ | "W one": the first layer's weights, shape (inputs × outputs). Column j holds the weights of unit j | `W1` |
    | $XW_1$ | matrix product: every row of X goes through the layer | `X @ W1` |
    | $W_1 W_2$ | "W1 then W2", one matrix. Writing two matrices side by side always means `@`, never `*` | `W1 @ W2` |
    | $b_1 W_2$ | a vector times a matrix | `b1 @ W2` |

    Order matters: $W_1W_2 \neq W_2W_1$. (Textbooks often write a single example as a column vector x. Then the same fact reads $W_2(W_1x) = (W_2W_1)x$: everything transposed, so the order flips. This lesson keeps examples as rows, like your arrays.)
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Notation check.** `X` is 200×2, $W_1$ is 2×8 and $W_2$ is 8×1. What is the shape of $W_1W_2$?

    - **A** 2×1
    - **B** 8×8
    - **C** 200×1
    """)
    return


@app.cell
def _(mo):
    q2 = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q2,)


@app.cell
def _(checks, mo, q2):
    mo.vstack(
        [
            q2,
            checks.quiz(
                q2.value,
                "A",
                {
                    "A": "(2×8)(8×1) → 2×1: the inner 8s cancel. Two weights for two features: exactly the shape of logistic regression's w.",
                    "B": "In a product the inner sizes must match and the outer sizes survive: (2×8)(8×1) → 2×1. The 8 is the size that disappears.",
                    "C": "200×1 is the shape of $XW_1W_2$, the output for all 200 rows. The product $W_1W_2$ doesn't involve X: (2×8)(8×1) → 2×1.",
                },
            ),
        ]
    )
    return


@app.cell
def _(np):
    # TODO (Part 2): fold two layers into one, using the formula above.
    def collapse(W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (W, b) such that X @ W + b equals (X @ W1 + b1) @ W2 + b2 for every X."""
        raise NotImplementedError

    return (collapse,)


@app.cell
def _(checks, collapse):
    checks.check_collapse(collapse)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 3 · Bend the line

    **The wall.** Any stack of matrices is one matrix, so something that is *not* a matrix has to sit between the layers.
    The diagram starts with nothing in between: move the slider and the boundary stays a line. Then switch the activation to `relu`.
    """)
    return


@app.cell
def _(mo):
    p3_hidden = mo.ui.slider(steps=[1, 2, 3, 4, 8, 16, 32], value=8, label="hidden units", show_value=True)
    p3_act = mo.ui.radio(options=["none", "relu", "tanh"], value="none", inline=True, label="between the layers")
    return p3_act, p3_hidden


@app.cell
def _(mo, moons_X, moons_y, p3_act, p3_hidden, provided, viz):
    _Ws, _bs, _ = provided.toy_net("moons", p3_hidden.value, 1, p3_act.value, 3000)
    _folds = [(_Ws[0][:, _j], float(_bs[0][_j])) for _j in range(p3_hidden.value)] if p3_act.value == "relu" else []
    mo.vstack(
        [
            mo.hstack([p3_hidden, p3_act], justify="start", gap=2),
            viz.decision(
                moons_X,
                moons_y,
                lambda G: provided.net_proba(G, _Ws, _bs, p3_act.value),
                f"{p3_hidden.value} hidden units, activation: {p3_act.value}"
                + ("\ngreen lines: where each unit switches on" if _folds else ""),
                folds=_folds,
            ),
            mo.md("*This diagram uses a network trained for you. You'll train your own in Part 4.*"),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The fix.** Put a function with a kink between the two layers. The usual one:

    $$\mathrm{relu}(z) = \max(0, z)$$

    Each hidden unit is off on one side of a line (a green line above) and on, growing linearly, on the other. One unit is one fold in the plane; the output layer adds the folds up. The whole 2-layer network:

    $$Z_1 = XW_1 + b_1 \qquad A_1 = \mathrm{relu}(Z_1) \qquad Z_2 = A_1W_2 + b_2$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\mathrm{relu}(z)$ | "relu of z": negative entries become 0, the rest pass through | `np.maximum(0, z)` |
    | $Z_1$ | the hidden layer's scores, n×h: one row per example, one column per hidden unit | `Z1` |
    | $A_1$ | the hidden layer's **activations**: what it passes on | `A1` |
    | $Z_2$ | the output scores, n×k. Not probabilities yet: σ (or softmax, in Part 6) is applied afterwards | `Z2` |

    The parameters live in a dict: `params["W1"]` (d×h), `params["b1"]` (h,), `params["W2"]` (h×k), `params["b2"]` (k,).
    """)
    return


@app.cell
def _(np):
    # TODO (Part 3): the three formulas above.
    def forward(X: np.ndarray, params: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run X through the 2-layer network. Return (Z1, A1, Z2)."""
        raise NotImplementedError

    return (forward,)


@app.cell
def _(checks, forward):
    checks.check_forward(forward)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 4 · Backprop

    **The wall.** `forward` with random weights is a random guess. To train it you need the gradient of the loss with respect to every entry of `W1`, `b1`, `W2` and `b2`.

    You already own a method that works for any function: nudge one weight, rerun, measure (Exercise 1). It costs two forward passes *per weight, per step*. Here is what that costs on the digits network you're about to build.
    """)
    return


@app.cell
def _(mo):
    p4_cost = mo.ui.slider(steps=[4, 8, 16, 32, 64, 128], value=32, label="hidden units", show_value=True)
    return (p4_cost,)


@app.cell
def _(mo, p4_cost, provided, viz):
    _hiddens = [4, 8, 16, 32, 64, 128]
    _costs = [provided.gradient_cost(_h) for _h in _hiddens]
    mo.vstack(
        [
            p4_cost,
            viz.gradient_cost(_hiddens, [_c[0] for _c in _costs], [_c[1] for _c in _costs], [_c[2] for _c in _costs], p4_cost.value),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The fix.** The chain rule gives every gradient in one backward sweep. Start at the output. For both losses in this lesson (log loss after σ, and cross-entropy after softmax in Part 6), the gradient with respect to the output scores is the same thing you met in Part 1, prediction minus target:

    $$\Delta_2 = \frac{\partial L}{\partial Z_2} = \frac{1}{n}(P - Y)$$

    That one is computed for you and passed in as `D2`. From there, walk backwards:

    $$\frac{\partial L}{\partial W_2} = A_1^\top \Delta_2 \qquad\qquad \frac{\partial L}{\partial b_2} = \sum_{i=1}^{n} \Delta_2[i]$$

    $$\Delta_1 = \big(\Delta_2 W_2^\top\big) \odot \mathrm{relu}'(Z_1)$$

    $$\frac{\partial L}{\partial W_1} = X^\top \Delta_1 \qquad\qquad \frac{\partial L}{\partial b_1} = \sum_{i=1}^{n} \Delta_1[i]$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\frac{\partial L}{\partial W_2}$ | "partial L, partial W2": how much L moves per nudge of each entry of W2. Same shape as W2 | `grads["W2"]` |
    | $\Delta_2$ | "delta 2": the error signal at layer 2, n×k. Shorthand for $\partial L / \partial Z_2$ | `D2` |
    | $A_1^\top \Delta_2$ | (the layer's input)ᵀ times (the layer's delta) | `A1.T @ D2` |
    | $\sum_{i=1}^{n} \Delta_2[i]$ | add up the rows: one number per column is left | `D2.sum(axis=0)` |
    | $\Delta_2 W_2^\top$ | send the error back through layer 2. The transpose runs the layer in reverse: k columns in, h columns out | `D2 @ W2.T` |
    | $\odot$ | "elementwise product": entry by entry, not a matrix product | `*` |
    | $\mathrm{relu}'(Z_1)$ | relu's slope: 1 where $Z_1 > 0$, else 0. A unit that was off passes no error back | `(Z1 > 0)` |

    Look at the two weight gradients: each is (layer input)ᵀ @ (layer delta). That is Part 1's `X.T @ (p - y) / n`, once per layer.

    📺 Optional: 3Blue1Brown, Ch 4 *Backpropagation calculus* derives these one weight at a time.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Notation check.** Which line computes $\Delta_1 = (\Delta_2 W_2^\top) \odot \mathrm{relu}'(Z_1)$?

    - **A** `D1 = (D2 @ W2.T) @ (Z1 > 0)`
    - **B** `D1 = (D2 * W2.T) * (Z1 > 0)`
    - **C** `D1 = (D2 @ W2.T) * (Z1 > 0)`
    """)
    return


@app.cell
def _(mo):
    q4 = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q4,)


@app.cell
def _(checks, mo, q4):
    mo.vstack(
        [
            q4,
            checks.quiz(
                q4.value,
                "C",
                {
                    "A": "A uses `@` for the ⊙. ⊙ is entry by entry: `*`. (`@` would also fail on shapes: n×h times n×h.)",
                    "B": "B uses `*` for $\\Delta_2 W_2^\\top$. Two matrices written side by side are a matrix product: `@`.",
                    "C": "Side by side means `@`, ⊙ means `*`. `D2 @ W2.T` is n×h, the mask `(Z1 > 0)` is n×h, and so is `D1`.",
                },
            ),
        ]
    )
    return


@app.cell
def _(np):
    # TODO (Part 4): the five formulas above. D2 is given and already includes the 1/n.
    def backward(
        X: np.ndarray, Z1: np.ndarray, A1: np.ndarray, D2: np.ndarray, params: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Return the gradients as a dict with keys "W1", "b1", "W2", "b2", each shaped like its parameter."""
        raise NotImplementedError

    return (backward,)


@app.cell
def _(backward, checks):
    checks.check_backward(backward)
    return


@app.cell
def _(backward, forward, np, sigmoid):
    # Not a TODO: gradient descent on your forward and backward. Read it; Part 7 changes two lines of it.
    def train(X: np.ndarray, Y: np.ndarray, params: dict[str, np.ndarray], lr: float, steps: int) -> dict[str, np.ndarray]:
        """Full-batch gradient descent on the 2-layer network. Y is n×1 and holds 0s and 1s."""
        params = {name: np.array(value, dtype=float) for name, value in params.items()}
        for _ in range(steps):
            Z1, A1, Z2 = forward(X, params)
            D2 = (sigmoid(Z2) - Y) / len(X)
            grads = backward(X, Z1, A1, D2, params)
            for name in params:
                params[name] -= lr * grads[name]
        return params

    return (train,)


@app.cell
def _(mo):
    mo.md(r"""
    Your network, trained by your backprop, on two spirals. Logistic regression gets exactly 50% here: for every point there is a point of the other class directly opposite, so no line helps.

    How many hidden units does it take? What does the boundary look like at 4?
    """)
    return


@app.cell
def _(mo):
    p4_hidden = mo.ui.slider(steps=[2, 4, 8, 16, 32, 64], value=16, label="hidden units", show_value=True)
    p4_steps = mo.ui.slider(0, 3000, step=100, value=2000, label="steps", show_value=True)
    return p4_hidden, p4_steps


@app.cell
def _(forward, mo, p4_hidden, p4_steps, provided, sigmoid, spiral_X, spiral_y, train, viz):
    def _build():
        start = provided.two_layer_params(2, p4_hidden.value, 1, scale=0.5)
        trained = train(spiral_X, spiral_y[:, None], start, 0.5, p4_steps.value)
        return viz.decision(
            spiral_X,
            spiral_y,
            lambda G: sigmoid(forward(G, trained)[2]),
            f"your network: {p4_hidden.value} hidden units, {p4_steps.value} steps",
        )

    mo.vstack([mo.hstack([p4_hidden, p4_steps], justify="start", gap=2), provided.attempt(_build, "`sigmoid`, `forward` and `backward`")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 5 · Where to start

    **The wall.** The diagram above started from random weights that were picked for you. The simplest starting point is all zeros.
    Below is your network again, 16 hidden units, 3000 steps, starting from weights you control. It opens at zero.

    Then flip the switch, so every weight starts at the *same* nonzero value, and raise the value. Count the distinct hidden units on the right.
    """)
    return


@app.cell
def _(mo):
    p5_scale = mo.ui.slider(steps=[0, 0.001, 0.01, 0.1, 0.5, 1.0, 3.0], value=0, label="starting size s", show_value=True)
    p5_equal = mo.ui.switch(label="every weight exactly s (off: random, spread s)")
    return p5_equal, p5_scale


@app.cell
def _(forward, mo, p5_equal, p5_scale, provided, sigmoid, spiral_X, spiral_y, train, viz):
    def _build():
        mode = "equal" if p5_equal.value else "random"
        trained = train(spiral_X, spiral_y[:, None], provided.start_params(mode, p5_scale.value), 0.5, 3000)
        start = f"every weight = {p5_scale.value}" if p5_equal.value else f"random weights with spread {p5_scale.value}"
        return viz.symmetry(
            spiral_X,
            spiral_y,
            lambda G: sigmoid(forward(G, trained)[2]),
            trained["W1"],
            trained["b1"],
            f"start: {start}",
        )

    mo.vstack([mo.hstack([p5_scale, p5_equal], justify="start", gap=2), provided.attempt(_build, "`sigmoid`, `forward` and `backward`")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Why.** Read your own `backward`. If the columns of `W1` start equal, the columns of `Z1` and `A1` are equal. If the rows of `W2` are equal too, the columns of `D1` come out equal, so the columns of `X.T @ D1` are equal: every hidden unit gets the same update, and they stay copies of each other forever. Sixteen units, one fold.
    At exactly zero it's worse: `A1` is zero and `(Z1 > 0)` is all False, so no gradient reaches the weights at all.

    **The fix.** Break the tie with small random numbers:

    $$W_1[j, k] \sim \mathcal{N}(0, s^2)$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\sim$ | "is drawn from" | a call on `rng` |
    | $\mathcal{N}(0, s^2)$ | "a normal distribution with mean 0 and variance s squared". The notation states the variance; numpy wants the standard deviation s | `rng.normal(0, s, size=...)` |
    | $W_1[j, k]$ | every entry, independently | `size=(d, hidden)` |

    How big s should be turns out to matter a great deal once networks get deep. Exercise 4 works that out. For this network, 0.1 is fine.
    """)
    return


@app.cell
def _(np):
    # TODO (Part 5): weights drawn from 𝒩(0, scale²), biases zero.
    # Shapes: W1 is d×hidden, b1 is (hidden,), W2 is hidden×k, b2 is (k,).
    def init_params(d: int, hidden: int, k: int, scale: float, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Return starting parameters as a dict with keys "W1", "b1", "W2", "b2"."""
        raise NotImplementedError

    return (init_params,)


@app.cell
def _(checks, init_params):
    checks.check_init_params(init_params)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 6 · Ten classes

    **The wall.** The digits have ten classes, so the network gets ten output scores per image. One sigmoid per score gives ten separate yes/no answers, and nothing makes them add up to 1.
    Below are ten scores for an image of a 3. Raise the score of class 3 and watch both panels.
    """)
    return


@app.cell
def _(mo):
    p6_z = mo.ui.slider(-4, 8, step=0.25, value=1.0, label="score of class 3", show_value=True)
    return (p6_z,)


@app.cell
def _(mo, np, p6_z, viz):
    _z = np.array([1.0, -0.5, 0.2, p6_z.value, 0.3, 1.5, -1.0, 0.1, 1.8, 0.0])
    mo.vstack([p6_z, viz.softmax_bars(_z, true_class=3)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The fix.** Softmax turns a row of K scores into K probabilities that share a total of 1:

    $$P_{ik} = \frac{e^{Z_{ik}}}{\sum_{j=1}^{K} e^{Z_{ij}}}$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $k$ | a class, 0 to K−1. Classes are columns | `Z[:, k]` |
    | $Z_{ik}$ | "Z i k": the score of class k for row i. Two subscripts are two indices | `Z[i, k]` |
    | $\sum_{j=1}^{K}$ | a sum over the classes, so along each row. j is just a loop variable, used because k is taken | `.sum(axis=1, keepdims=True)` |
    | $P_{ik}$ | the probability of class k for row i | `P[i, k]` |

    One trap: `np.exp(1000)` is `inf`, and `inf / inf` is `nan`. Subtracting each row's largest score from that row first changes nothing (the same factor cancels top and bottom) and keeps every exponent at or below 0.
    """)
    return


@app.cell
def _(np):
    # TODO (Part 6): softmax of each row of Z (n×K). Must survive scores like 1000.
    def softmax(Z: np.ndarray) -> np.ndarray:
        """Return P (n×K): every row non-negative and adding up to 1."""
        raise NotImplementedError

    return (softmax,)


@app.cell
def _(checks, softmax):
    checks.check_softmax(softmax)
    return


@app.cell
def _(mo):
    mo.md(r"""
    The loss is the same idea as Part 1, the average surprise at the true label, now with K classes. It's called **cross-entropy**:

    $$L = -\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{K} Y_{ik}\log P_{ik} \;=\; -\frac{1}{n}\sum_{i=1}^{n}\log P_{i,\,y_i}$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $Y$ | the labels **one-hot**: row i is all zeros except a 1 in column $y_i$ | `provided.one_hot(y, 10)` |
    | $\sum_{k} Y_{ik}\log P_{ik}$ | a sum where all but one term is zero: it just picks out the true class's entry | `np.log(P[i, y[i]])` |
    | $P_{i,\,y_i}$ | "P at row i, column y i": the probability given to the true class | `P[np.arange(n), y]` |
    | $\hat{y}_i = \arg\max_k P_{ik}$ | "y hat": the prediction, the class k whose probability is largest | `P.argmax(axis=1)` |

    And the output delta is unchanged: $\Delta_2 = \frac{1}{n}(P - Y)$. Your `forward` and `backward` work for ten classes as they are.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Notation check.** `P` is n×10 and `y` holds n integer labels. Which expression gives the n values $\log P_{i,\,y_i}$?

    - **A** `np.log(P[:, y])`
    - **B** `np.log(P[np.arange(n), y])`
    - **C** `np.log(P).sum(axis=1)`
    """)
    return


@app.cell
def _(mo):
    q6 = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q6,)


@app.cell
def _(checks, mo, q6):
    mo.vstack(
        [
            q6,
            checks.quiz(
                q6.value,
                "B",
                {
                    "A": "`P[:, y]` takes whole columns: for every row it returns n entries, an n×n array. The subscript $i, y_i$ pairs each row with its own column.",
                    "B": "`P[np.arange(n), y]` pairs row 0 with column y[0], row 1 with column y[1], and so on: one entry per row.",
                    "C": "That adds the logs of all ten probabilities in each row. The one-hot Y zeroes out all but the true class.",
                },
            ),
        ]
    )
    return


@app.cell
def _(np):
    # TODO (Part 6): the cross-entropy formula above. P is n×K, y holds n integer labels (not one-hot).
    def cross_entropy(P: np.ndarray, y: np.ndarray) -> float:
        """Return the average surprise of the probabilities P at the true labels y."""
        raise NotImplementedError

    return (cross_entropy,)


@app.cell
def _(checks, cross_entropy):
    checks.check_cross_entropy(cross_entropy)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 7 · Minibatch SGD

    **The wall.** The training set is 1,437 digits. `train` from Part 4 reads all of them to take *one* step. The red curve is a 64 → 32 → 10 network trained that way for 10 passes over the data: ten steps, and it has barely moved.

    The green curve gets the same 10 passes, but takes a step after every B rows. Move B.
    """)
    return


@app.cell
def _(mo, provided):
    p7_batch = mo.ui.slider(steps=list(provided.BATCH_SIZES), value=32, label="batch size B", show_value=True)
    return (p7_batch,)


@app.cell
def _(mo, np, p7_batch, provided, viz):
    _full, _full_acc = provided.batch_run(None)
    _mini, _mini_acc = provided.batch_run(p7_batch.value)
    _steps = int(np.ceil(1437 / p7_batch.value))
    mo.vstack(
        [
            p7_batch,
            viz.loss_curves(
                {
                    "full batch: 1 step per epoch": _full,
                    f"batch size {p7_batch.value}: {_steps:,} steps per epoch": _mini,
                },
                f"training accuracy after 10 epochs:  full batch {_full_acc:.1%},  batch size {p7_batch.value} {_mini_acc:.1%}",
                chance=float(np.log(10)),
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Why it works.** The full gradient is an average over all n rows. A minibatch gradient averages over B rows drawn at random: a sample estimate of the same thing.

    $$\hat{g} = \frac{1}{B}\sum_{i \in \mathcal{B}} \nabla L_i \qquad\qquad \mathbb{E}[\hat{g}] = \nabla L \qquad\qquad \mathrm{Var}[\hat{g}] \approx \frac{\sigma^2}{B}$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\mathcal{B}$ | "the batch": B row indices drawn at random | `idx` |
    | $i \in \mathcal{B}$ | "for i in the batch" | `X[idx]`, `Y[idx]` |
    | $\nabla L_i$ | the gradient of row i's loss alone | `backward` on the single row `X[[i]]` |
    | $\hat{g}$ | "g hat": a hat marks an estimate computed from data | `grads` on one batch |
    | $\mathbb{E}[\hat{g}]$ | "the expected value": the average over many random batches. Here it equals the full gradient | `.mean(axis=0)` over many batches |
    | $\mathrm{Var}[\hat{g}]$ | "the variance": the average squared distance from that mean | `((g_hats - g) ** 2).sum(axis=1).mean()` |
    | $\sigma^2$ | the variance when B = 1. (This σ is a standard deviation, not the sigmoid. Notation reuses letters.) | a number you measure |

    The same slider, B, drives the picture below. Each dot is the gradient from one random batch, at the same weights; the star is the full gradient.
    """)
    return


@app.cell
def _(p7_batch, provided, viz):
    _points, _full_norm, _ = provided.gradient_samples(p7_batch.value)
    _noise = [provided.gradient_samples(_b)[2] for _b in provided.BATCH_SIZES]
    _lim = 2.5 * float(provided.gradient_samples(1)[0].std(axis=0).max())
    viz.gradient_spread(_points, _full_norm, p7_batch.value, provided.BATCH_SIZES, _noise, _lim)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Notation check.** $\mathrm{Var}[\hat{g}] \approx \sigma^2 / B$. You go from B = 16 to B = 64. What happens to the *standard deviation* of $\hat{g}$, the typical distance of a dot from the star?

    - **A** It drops to a quarter
    - **B** It halves
    - **C** It stays the same, only the mean changes
    """)
    return


@app.cell
def _(mo):
    q7 = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q7,)


@app.cell
def _(checks, mo, q7):
    mo.vstack(
        [
            q7,
            checks.quiz(
                q7.value,
                "B",
                {
                    "A": "The *variance* drops to a quarter. The standard deviation is its square root.",
                    "B": "Var falls 4×, so its square root falls 2×. Four times the work per step buys half the noise, which is why small batches win per pass over the data.",
                    "C": "It's the other way round: $\\mathbb{E}[\\hat{g}] = \\nabla L$ says the mean is the full gradient at every B. Only the spread changes.",
                },
            ),
        ]
    )
    return


@app.cell
def _(np):
    # TODO (Part 7): split the row indices 0..n-1 into shuffled batches.
    # Every index appears exactly once; every batch has batch_size indices except possibly the last.
    def minibatches(n: int, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
        """Return a list of index arrays (or yield them one at a time), in a fresh random order."""
        raise NotImplementedError

    return (minibatches,)


@app.cell
def _(checks, minibatches):
    checks.check_minibatches(minibatches)
    return


@app.cell
def _(backward, cross_entropy, forward, minibatches, np, provided, softmax):
    # Not a TODO: Part 4's `train` with two changes. It loops over your minibatches, and softmax replaces sigmoid.
    def train_sgd(
        X: np.ndarray, y: np.ndarray, params: dict[str, np.ndarray], lr: float, epochs: int, batch_size: int, rng: np.random.Generator
    ) -> tuple[dict[str, np.ndarray], list[float]]:
        """Minibatch SGD on the 2-layer network. y holds integer labels. Returns (params, training loss after each epoch)."""
        params = {name: np.array(value, dtype=float) for name, value in params.items()}
        Y = provided.one_hot(y, 10)
        losses = [cross_entropy(softmax(forward(X, params)[2]), y)]
        for _ in range(epochs):
            for idx in minibatches(len(X), batch_size, rng):
                Z1, A1, Z2 = forward(X[idx], params)
                D2 = (softmax(Z2) - Y[idx]) / len(idx)
                grads = backward(X[idx], Z1, A1, D2, params)
                for name in params:
                    params[name] -= lr * grads[name]
            losses.append(cross_entropy(softmax(forward(X, params)[2]), y))
        return params, losses

    return (train_sgd,)


@app.cell
def _(mo):
    mo.md(r"""
    Everything you wrote, together: `init_params`, `forward`, `softmax`, `cross_entropy`, `backward`, `minibatches`. 64 pixels → 32 hidden units → 10 classes, trained on 1,437 digits and tested on 360 it never saw.
    """)
    return


@app.cell
def _(mo):
    p7_my_batch = mo.ui.slider(steps=[8, 16, 32, 64, 128, 256, 1437], value=32, label="batch size", show_value=True)
    p7_epochs = mo.ui.slider(1, 30, step=1, value=20, label="epochs", show_value=True)
    return p7_epochs, p7_my_batch


@app.cell
def _(X_train, init_params, np, p7_epochs, p7_my_batch, provided, train_sgd, y_train):
    def _train():
        rng = np.random.default_rng(0)
        return train_sgd(X_train, y_train, init_params(64, 32, 10, 0.1, rng), 0.1, p7_epochs.value, p7_my_batch.value, rng)

    digits_run, digits_problem = provided.try_run(_train, "`init_params`, `forward`, `backward`, `softmax`, `cross_entropy` and `minibatches`")
    return digits_problem, digits_run


@app.cell
def _(X_test, X_train, digits_problem, digits_run, forward, mo, np, p7_epochs, p7_my_batch, provided, softmax, viz, y_test, y_train):
    def _build():
        params, losses = digits_run
        train_acc = provided.accuracy(softmax(forward(X_train, params)[2]), y_train)
        test_acc = provided.accuracy(softmax(forward(X_test, params)[2]), y_test)
        return viz.loss_curves(
            {f"your network, batch size {p7_my_batch.value}": losses},
            f"your network: {train_acc:.1%} on the training digits, {test_acc:.1%} on the test digits",
            chance=float(np.log(10)),
        )

    mo.vstack(
        [
            mo.hstack([p7_my_batch, p7_epochs], justify="start", gap=2),
            digits_problem if digits_problem is not None else provided.attempt(_build, "`forward` and `softmax`"),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    Look through the test digits. Find one it gets wrong: would you have got it right?
    Below that, the feature map the network learned for itself, the thing you had to choose by hand as a kernel in Exercise 2.
    """)
    return


@app.cell
def _(mo):
    p7_index = mo.ui.slider(0, 359, step=1, value=0, label="test digit", show_value=True)
    return (p7_index,)


@app.cell
def _(X_test, digits_problem, digits_run, forward, mo, p7_index, provided, softmax, viz, y_test):
    def _build():
        params, _ = digits_run
        P = softmax(forward(X_test, params)[2])
        wrong = int((P.argmax(axis=1) != y_test).sum())
        return mo.vstack(
            [
                viz.digit_prediction(X_test[p7_index.value], P[p7_index.value], int(y_test[p7_index.value])),
                mo.md(f"{wrong} of the 360 test digits are wrong. Their slider positions: `{(P.argmax(axis=1) != y_test).nonzero()[0].tolist()}`"),
                viz.weight_images(params["W1"]),
            ]
        )

    mo.vstack([p7_index, digits_problem if digits_problem is not None else provided.attempt(_build, "`forward` and `softmax`")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 8 · The next wall

    One hidden layer learned its own features. More layers should learn features of features, and do better.

    Below is the same network with more hidden layers of 32 units: same relu, same 𝒩(0, 0.1²) start, same minibatch SGD, same 20 epochs. Only the depth changes. Nothing here is broken code.
    """)
    return


@app.cell
def _(mo):
    p8_depth = mo.ui.slider(steps=[1, 2, 3, 4, 5, 6, 8, 10, 12, 16], value=8, label="hidden layers", show_value=True)
    return (p8_depth,)


@app.cell
def _(mo, p8_depth, provided, viz):
    _depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16]
    _runs = {_d: provided.digits_net(_d) for _d in _depths}
    mo.vstack(
        [
            p8_depth,
            viz.depth_wall(_depths, [_runs[_d][1] for _d in _depths], p8_depth.value, _runs[1][0], _runs[p8_depth.value][0]),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    Past a handful of layers the loss sits at log 10 = 2.30, the score for guessing, and never leaves. This is the *training* loss: the deep network isn't overfitting, it isn't learning at all.

    That is the wall Exercise 4 starts from. Questions to carry over:

    - A 2-layer network is contained in an 8-layer one (the extra layers could just pass values through). So why is the 8-layer one worse?
    - `backward` multiplies by `W.T` once per layer. With entries drawn from 𝒩(0, 0.1²), what does multiplying by eight of those in a row do to the size of a delta?
    - Part 5 said "0.1 is fine for this network". What should it be for a deep one?

    ## Done 🎉
    You built a neural network from two matrix products, one kink, and the chain rule, and you can now read every formula it's made of.
    """)
    return


if __name__ == "__main__":
    app.run()
