# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "plotly",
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
    import viz
    return checks, mo, np, viz


@app.cell
def _(mo):
    mo.md(r"""
    # Linear algebra → linear regression

    You code linear regression by hand twice: first by walking downhill (gradient descent), then in one step with linear algebra.

    You likely know most of the ideas already. The aim is to connect three spellings of each one: the picture, the formula and the code. Every formula comes with a **Read it** table that maps each symbol to numpy.

    **How it works**

    - Drag the sliders in each diagram.
    - Functions marked `# TODO` are yours to write. The check under each one turns green when it's right.
    - Each part lists chapters of 3Blue1Brown's [Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra) for the picture behind it. Watch them if the idea feels rusty.
    - Stuck or curious? Ask Claude. It's set up to give hints, not answers.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 1 · Vectors and span
    📺 **Picture:** Ch 1 *Vectors, what even are they?* and Ch 2 *Linear combinations, span, and basis vectors*

    Scale `v` by `a`, scale `w` by `b`, put them tip to tail: that's the linear combination `a·v + b·w` (orange).
    Drag the sliders. Which points can you reach? Then flip the switch so `w` points along `v` and try again.
    """)
    return


@app.cell
def _(mo):
    lc_a = mo.ui.slider(-3, 3, step=0.1, value=1.5, label="a", show_value=True)
    lc_b = mo.ui.slider(-3, 3, step=0.1, value=1.0, label="b", show_value=True)
    lc_parallel = mo.ui.switch(label="make w parallel to v")
    return lc_a, lc_b, lc_parallel


@app.cell
def _(lc_a, lc_b, lc_parallel, mo, np, viz):
    _v = np.array([2.0, 1.0])
    _w = np.array([-1.0, -0.5]) if lc_parallel.value else np.array([-0.5, 1.5])
    mo.hstack(
        [mo.vstack([lc_a, lc_b, lc_parallel]), viz.linear_combination(_v, _w, lc_a.value, lc_b.value)],
        justify="start",
        align="center",
        gap=2,
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 2 · Matrices are transformations
    📺 **Picture:** Ch 3 *Linear transformations and matrices* and Ch 4 *Matrix multiplication as composition*

    A 2×2 matrix is just two columns: where î (green) lands and where ĵ (purple) lands. The whole grid follows.
    Try a rotation (`[[0, -1], [1, 0]]`), a shear (`[[1, 1], [0, 1]]`), and a squish onto a line (make the two columns point the same way).
    """)
    return


@app.cell
def _(mo):
    m_a = mo.ui.slider(-2, 2, step=0.1, value=1.0, label="î lands at x", show_value=True)
    m_c = mo.ui.slider(-2, 2, step=0.1, value=0.5, label="î lands at y", show_value=True)
    m_b = mo.ui.slider(-2, 2, step=0.1, value=-0.5, label="ĵ lands at x", show_value=True)
    m_d = mo.ui.slider(-2, 2, step=0.1, value=1.0, label="ĵ lands at y", show_value=True)
    m_x1 = mo.ui.slider(-3, 3, step=0.1, value=2.0, label="x[0]", show_value=True)
    m_x2 = mo.ui.slider(-3, 3, step=0.1, value=1.0, label="x[1]", show_value=True)
    return m_a, m_b, m_c, m_d, m_x1, m_x2


@app.cell
def _(m_a, m_b, m_c, m_d, m_x1, m_x2, mo, np, viz):
    _A = np.array([[m_a.value, m_b.value], [m_c.value, m_d.value]])
    _x = np.array([m_x1.value, m_x2.value])
    mo.hstack(
        [
            mo.vstack(
                [
                    mo.md("**Matrix A**"), m_a, m_c, m_b, m_d,
                    mo.md("**Vector x**"), m_x1, m_x2,
                    mo.md(f"`A = {_A.tolist()}`"),
                ]
            ),
            viz.transform_grid(_A, _x),
        ],
        justify="start",
        align="center",
        gap=2,
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The formula.** Name the columns of $A$ as $\mathbf{a}_1, \dots, \mathbf{a}_n$. Then

    $$A\mathbf{x} = x_1\mathbf{a}_1 + x_2\mathbf{a}_2 + \dots + x_n\mathbf{a}_n = \sum_{j=1}^{n} x_j\,\mathbf{a}_j$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $A \in \mathbb{R}^{m \times n}$ | $A$ is a table of real numbers, $m$ rows by $n$ columns | `A.shape == (m, n)` |
    | $\mathbf{a}_j$ | column $j$ of $A$ | `A[:, j]` |
    | $x_j$ | entry $j$ of $\mathbf{x}$ | `x[j]` |
    | $\sum_{j=1}^{n}$ | add up, for $j$ from 1 to $n$ | `for j in range(n)` |

    Math counts from 1 and Python counts from 0, so $x_1$ is `x[0]`.
    """)
    return


@app.cell
def _(np):
    # TODO (Part 2): compute A times x by hand. No @, np.dot or np.matmul.
    # Ch 3: the columns of A are where the basis vectors land, and x says how much of each column to take.
    # It should work for any shape: A is m×n, x has n entries, the result has m entries.
    def matvec(A: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Return A times x."""
        raise NotImplementedError

    return (matvec,)


@app.cell
def _(checks, matvec):
    checks.check_matvec(matvec)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 3 · Dot products
    📺 **Picture:** Ch 9 *Dot products and duality*

    `a·b` = (length of `a`'s shadow on `b`) × (length of `b`). Drag `a` around.
    When is it negative? When is it exactly zero?
    """)
    return


@app.cell
def _(mo):
    d_ax = mo.ui.slider(-4, 4, step=0.1, value=2.5, label="a x", show_value=True)
    d_ay = mo.ui.slider(-4, 4, step=0.1, value=2.0, label="a y", show_value=True)
    d_bx = mo.ui.slider(-4, 4, step=0.1, value=3.0, label="b x", show_value=True)
    d_by = mo.ui.slider(-4, 4, step=0.1, value=0.5, label="b y", show_value=True)
    return d_ax, d_ay, d_bx, d_by


@app.cell
def _(d_ax, d_ay, d_bx, d_by, mo, viz):
    mo.hstack(
        [
            mo.vstack([d_ax, d_ay, d_bx, d_by]),
            viz.dot_projection((d_ax.value, d_ay.value), (d_bx.value, d_by.value)),
        ],
        justify="start",
        align="center",
        gap=2,
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The formula**

    $$\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{n} a_i b_i$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\mathbf{a}\cdot\mathbf{b}$ | a dot b | `a @ b` |
    | $a_i b_i$ | entry $i$ of each, multiplied | `a[i] * b[i]` |
    | $\mathbf{a}^\top\mathbf{b}$ | "a transpose b": the same number, written as a matrix product | `a @ b` |
    | $\lVert\mathbf{a}\rVert$ | the length (norm) of a, which is $\sqrt{\mathbf{a}\cdot\mathbf{a}}$ | `np.linalg.norm(a)` |
    """)
    return


@app.cell
def _():
    # TODO (Part 3): the dot product, by hand. No np.dot or @.
    def dot(a: list[float], b: list[float]) -> float:
        """Return the dot product of two vectors of the same length."""
        raise NotImplementedError

    return (dot,)


@app.cell
def _(checks, dot):
    checks.check_dot(dot)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Notation check.** Which line computes $\lVert\mathbf{a}\rVert^2$?

    - **A** `np.abs(a).sum()`
    - **B** `a @ a`
    - **C** `(a @ a) ** 0.5`
    """)
    return


@app.cell
def _(mo):
    q_norm = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q_norm,)


@app.cell
def _(checks, mo, q_norm):
    mo.vstack(
        [
            q_norm,
            checks.quiz(
                q_norm.value,
                "B",
                {
                    "A": "That adds up the absolute values. The double bars mean length: square each entry, add, take the root.",
                    "B": "The length is the root of `a @ a`, so the length squared is `a @ a` itself.",
                    "C": "That's the length. The small 2 squares it, which undoes the root.",
                },
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 4 · Linear regression is a matrix
    📺 **Picture:** Ch 8 *Nonsquare matrices as transformations between dimensions*

    Here are 30 points. We want the line `prediction = w[0] + w[1]·x` that fits them best.

    Stack the inputs into a matrix `X` with a column of ones and a column of `x` values. Then **all 30 predictions at once are `X @ w`**.
    `X` is 30×2: it takes a 2D vector `w` (intercept, slope) and lands in 30D, one number per data point. That's Ch 8.

    "Best" means the lowest **mean squared error**: the average of the squared red gaps.

    $$\hat{\mathbf{y}} = X\mathbf{w} \qquad\qquad L(\mathbf{w}) = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $X \in \mathbb{R}^{n \times d}$ | the data: $n$ rows (points) by $d$ columns (features; here the ones and `x`) | `X.shape == (n, d)` |
    | $\mathbf{w}$ | the weights, one per column of $X$ | `w` |
    | $\hat{\mathbf{y}}$ | "y hat": the predictions | `y_hat = X @ w` |
    | $\hat{y}_i - y_i$ | the gap at point $i$ (the residual) | `y_hat[i] - y[i]` |
    | $L(\mathbf{w})$ | the loss, as a function of the weights | `mse(predict(X, w), y)` |
    | $\frac{1}{n}\sum_{i=1}^{n}$ | the average over the $n$ points | `.mean()` |

    From here on, use numpy's `@`. You've earned it.
    """)
    return


@app.cell
def _(np):
    _rng = np.random.default_rng(0)
    x = np.sort(_rng.uniform(0, 5, 30))
    y = 1.5 + 0.8 * x + _rng.normal(0, 0.5, 30)
    X = np.column_stack([np.ones_like(x), x])
    return X, x, y


@app.cell
def _(np):
    # TODO (Part 4): one prediction per row of X.
    def predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Return the predictions for weights w."""
        raise NotImplementedError

    return (predict,)


@app.cell
def _(X, checks, predict):
    checks.check_predict(predict, X)
    return


@app.cell
def _(np):
    # TODO (Part 4): the average of the squared differences.
    def mse(y_hat: np.ndarray, y: np.ndarray) -> float:
        """Return the mean squared error between predictions y_hat and targets y."""
        raise NotImplementedError

    return (mse,)


@app.cell
def _(checks, mse):
    checks.check_mse(mse)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Notation check.** Which formula is `np.abs(y_hat - y).mean()`?

    - **A** $\frac{1}{n}\sum_{i=1}^{n} \lvert \hat{y}_i - y_i \rvert$
    - **B** $\sum_{i=1}^{n} (\hat{y}_i - y_i)^2$
    - **C** $\sqrt{\frac{1}{n}\sum_{i=1}^{n} (\hat{y}_i - y_i)^2}$
    """)
    return


@app.cell
def _(mo):
    q_mae = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q_mae,)


@app.cell
def _(checks, mo, q_mae):
    mo.vstack(
        [
            q_mae,
            checks.quiz(
                q_mae.value,
                "A",
                {
                    "A": "Single bars around a number mean absolute value. This is the mean absolute error.",
                    "B": "That one squares the gaps and has no 1/n, so it's `((y_hat - y) ** 2).sum()`.",
                    "C": "That's the root of the MSE: `((y_hat - y) ** 2).mean() ** 0.5`.",
                },
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    Now fit by hand. The left plot is the line; the right plot is the **loss landscape**: every possible `(intercept, slope)` and its error, darker is lower. Your `w` is the orange dot. Can you reach the ★?
    """)
    return


@app.cell
def _(mo):
    r_w0 = mo.ui.slider(-2, 5, step=0.05, value=0.0, label="w[0] intercept", show_value=True)
    r_w1 = mo.ui.slider(-1, 3, step=0.02, value=0.0, label="w[1] slope", show_value=True)
    return r_w0, r_w1


@app.cell
def _(X, mo, r_w0, r_w1, viz, y):
    mo.vstack([mo.hstack([r_w0, r_w1], justify="start", gap=2), viz.regression_fit(X, y, (r_w0.value, r_w1.value))])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 5 · Gradient descent: walk downhill
    Dragging sliders doesn't scale to a million weights. Instead, let the landscape tell you which way is downhill.

    **Nudge and measure.** Add a small $h$ to one weight and see how far the loss moves. The change in loss per unit of nudge is that weight's *partial derivative*:

    $$\frac{\partial L}{\partial w_j} \approx \frac{L(\mathbf{w} + h\,\mathbf{e}_j) - L(\mathbf{w})}{h}$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\partial L / \partial w_j$ | "dee L dee w j": how fast $L$ changes when only $w_j$ moves | the ratio on the right |
    | $\mathbf{e}_j$ | the vector that is 1 at position $j$ and 0 elsewhere | `np.eye(d)[j]` |
    | $\approx$ | approximately; it becomes exact as $h$ shrinks to 0 | |
    | $\nabla L$ | "grad L", the **gradient**: all $d$ partial derivatives stacked into one vector | `gradient(X, y, w)` |

    Try it at `w = [1.0, 0.5]`. Shrink `h` and watch the two ratios settle.
    """)
    return


@app.cell
def _(mo):
    n_h = mo.ui.slider(-6, 0, step=0.5, value=-1, label="h = 10 to the power", show_value=True)
    return (n_h,)


@app.cell
def _(X, mo, n_h, np, y):
    def _loss(v: np.ndarray) -> float:
        return float(((X @ v - y) ** 2).mean())

    _w = np.array([1.0, 0.5])
    _h = 10.0**n_h.value
    _ratios = [(_loss(_w + _h * _e) - _loss(_w)) / _h for _e in np.eye(2)]
    mo.vstack(
        [
            n_h,
            mo.md(
                f"| nudge | loss before | loss after | change ÷ h |\n|---|---|---|---|\n"
                f"| `w[0] += {_h:.0e}` | {_loss(_w):.6f} | {_loss(_w + _h * np.eye(2)[0]):.6f} | **{_ratios[0]:.4f}** |\n"
                f"| `w[1] += {_h:.0e}` | {_loss(_w):.6f} | {_loss(_w + _h * np.eye(2)[1]):.6f} | **{_ratios[1]:.4f}** |"
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    Nudging costs one loss evaluation per weight. For the MSE there is an exact formula. Differentiate one squared gap with the chain rule: the 2 comes down, times how fast the inside changes. The inside is $\hat{y}_i = \sum_j x_{ij} w_j$, which changes by $x_{ij}$ per unit of $w_j$.

    $$\frac{\partial L}{\partial w_j} = \frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)\,x_{ij} \qquad\Longrightarrow\qquad \nabla L = \frac{2}{n}\,X^\top(X\mathbf{w} - \mathbf{y})$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $x_{ij}$ | row $i$, column $j$ of $X$ | `X[i, j]` |
    | $\sum_i (\hat{y}_i - y_i)\,x_{ij}$ | column $j$ of $X$ dotted with the gaps | `X[:, j] @ (y_hat - y)` |
    | $X^\top$ | "X transpose": rows and columns swapped, so `X.T @ v` dots every column of $X$ with `v` | `X.T` |
    | $\Longrightarrow$ | "which gives" | |

    Then step against the gradient and repeat:

    $$\mathbf{w} \leftarrow \mathbf{w} - \eta\,\nabla L(\mathbf{w})$$

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\leftarrow$ | assign | `=` |
    | $\eta$ | "eta": the learning rate, the size of each step | `lr` |
    """)
    return


@app.cell
def _(np):
    # TODO (Part 5): the gradient of mse(predict(X, w), y) with respect to w. Translate the ∇L formula above.
    def gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Return a vector the same shape as w."""
        raise NotImplementedError

    return (gradient,)


@app.cell
def _(X, checks, gradient, y):
    checks.check_gradient(gradient, X, y)
    return


@app.cell
def _(gradient, np):
    # TODO (Part 5): start at w = [0, 0]. Each step: w = w - lr * gradient(X, y, w).
    def fit_gd(X: np.ndarray, y: np.ndarray, lr: float, steps: int) -> tuple[np.ndarray, list[np.ndarray]]:
        """Return (final w, history), where history holds every w including the start."""
        raise NotImplementedError

    return (fit_gd,)


@app.cell
def _(X, checks, fit_gd, y):
    checks.check_fit_gd(fit_gd, X, y)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Your gradient descent, drawn. What happens with a tiny learning rate? Past about `0.096`?
    Why does the loss drop fast at first, then crawl along the valley?
    """)
    return


@app.cell
def _(mo):
    g_lr = mo.ui.slider(0.005, 0.12, step=0.005, value=0.03, label="learning rate", show_value=True)
    g_steps = mo.ui.slider(1, 500, step=1, value=60, label="steps", show_value=True)
    return g_lr, g_steps


@app.cell
def _(X, fit_gd, g_lr, g_steps, mo, viz, y):
    try:
        _, _history = fit_gd(X, y, g_lr.value, g_steps.value)
        _out = viz.gd_path(X, y, _history)
    except NotImplementedError:
        _out = mo.callout(mo.md("Write `fit_gd` above to see your descent here."), kind="neutral")
    except Exception as _e:  # noqa: BLE001
        _out = mo.callout(mo.md(f"`fit_gd` raised `{type(_e).__name__}: {_e}`"), kind="danger")
    mo.vstack([mo.hstack([g_lr, g_steps], justify="start", gap=2), _out])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 6 · The one-step answer: projection
    📺 **Picture:** Ch 7 *Inverse matrices, column space and null space*, then revisit Ch 9

    Every prediction `X @ w` is a combination of `X`'s two columns, so all possible predictions form a flat plane: the **column space** of `X` (Ch 7).
    The actual `y` is usually *off* that plane. The best prediction is the point on the plane closest to `y`, and the closest point is straight below it:
    the residual `y - X @ w` is **perpendicular** to the plane.

    To see it, shrink to 3 data points, so `y` is a vector in 3D. Drag the `y` values and rotate the 3D view.
    The red residual in the 3D picture *is* the three red gaps on the left, stacked into one vector.
    """)
    return


@app.cell
def _(mo):
    p_y1 = mo.ui.slider(-1, 5, step=0.1, value=1.0, label="y at x=1", show_value=True)
    p_y2 = mo.ui.slider(-1, 5, step=0.1, value=3.5, label="y at x=2", show_value=True)
    p_y3 = mo.ui.slider(-1, 5, step=0.1, value=2.0, label="y at x=3", show_value=True)
    return p_y1, p_y2, p_y3


@app.cell
def _(mo, np, p_y1, p_y2, p_y3, viz):
    _x3 = np.array([1.0, 2.0, 3.0])
    _X3 = np.column_stack([np.ones(3), _x3])
    _y3 = np.array([p_y1.value, p_y2.value, p_y3.value])
    mo.vstack(
        [
            mo.hstack([p_y1, p_y2, p_y3], justify="start", gap=2),
            mo.hstack(
                [viz.line_fit(_x3, _y3, viz.best_fit(_X3, _y3)), viz.projection_3d(_X3, _y3)],
                widths=[1, 1.4],
                align="center",
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    Perpendicular means the residual's dot product with each column is zero (Ch 9). Written with matrices:

    $$X^\top (y - Xw) = 0 \quad\Longrightarrow\quad X^\top X\, w = X^\top y$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $X^\top(\mathbf{y} - X\mathbf{w}) = 0$ | every column of $X$ has dot product 0 with the residual | `X.T @ (y - X @ w)` is all zeros |
    | $X^\top X$ | a small $d \times d$ matrix (here 2×2) | `X.T @ X` |
    | $\mathbf{w} = (X^\top X)^{-1}X^\top\mathbf{y}$ | the same equation as papers write it, with a matrix inverse | `np.linalg.solve(X.T @ X, X.T @ y)` |

    That's a 2×2 system of equations for `w`: no walking downhill needed. In code you solve the system; you don't compute the inverse.
    """)
    return


@app.cell
def _(np):
    # TODO (Part 6): solve X.T @ X @ w = X.T @ y for w. np.linalg.solve is fine.
    def fit_normal(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return the best-fit weights in one step."""
        raise NotImplementedError

    return (fit_normal,)


@app.cell
def _(X, checks, fit_normal, y):
    checks.check_fit_normal(fit_normal, X, y)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Done 🎉
    You built linear regression two ways and saw why they agree.

    **Next:** `housing.py` in this folder runs the same code on 20,640 real districts, where it breaks in three ways. Each break needs a piece of math to fix. Ask Claude to "start the housing notebook".
    """)
    return


if __name__ == "__main__":
    app.run()
