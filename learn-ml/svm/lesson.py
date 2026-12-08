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
    import time

    import marimo as mo
    import numpy as np

    import checks
    import tools
    import viz
    return checks, mo, np, time, tools, viz


@app.cell
def _(mo):
    mo.md(r"""
    # Exercise 2 · Support vector machines

    Exercise 1 ended with a model that predicts a **number** by least squares. This exercise starts by pointing that model at a yes/no question and watching it fail. Each part after that opens the same way: something breaks, you measure it, and the math is the fix.

    **How it works**

    - Functions marked `# TODO` are yours to write. The check under each one turns green when it's right.
    - Every formula is followed by a **Read it** table: symbol, how to say it, and the numpy that computes it. The formulas are code you already know how to write, spelled differently.
    - Stuck or curious? Ask Claude. It's set up to give hints, not answers.

    **Names used throughout**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $X$ | the data: $n$ rows (points), $d$ columns (features) | `X`, shape `(n, d)` |
    | $x_i$ | "x i": row $i$ of $X$, one point | `X[i]` |
    | $y_i$ | the label of row $i$. Here always $-1$ or $+1$ | `y[i]` |
    | $w$, $b$ | the weights (one per feature) and the bias (one number) | `w`, shape `(d,)`, and `b` |
    | $\hat{y}_i$ | "y-hat i": the model's prediction for row $i$ | `y_hat[i]` |

    Formulas count from 1 and code counts from 0, so $x_1$ is `x[0]`.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 1 · Least squares as a classifier

    The cheapest way to classify with what you already have: fit least squares to the labels $\pm 1$ as if they were numbers, then predict $+1$ wherever the fitted score is positive.

    Below, that works: 0 mistakes. The 20 diamonds are *easy* points, well inside the orange side. **Drag them farther away.** They only get easier, so nothing should change. Watch the mistake count.
    """)
    return


@app.cell
def _(mo):
    p1_far = mo.ui.slider(0, 10, step=0.5, value=0, label="push the easy points this far away", show_value=True)
    return (p1_far,)


@app.cell
def _(mo, p1_far, tools, viz):
    _X, _y, _easy = tools.dragged_blobs(p1_far.value)
    _w, _b = tools.fit_least_squares_classifier(_X, _y)
    _n_wrong = tools.count_mistakes(_X, _y, _w, _b)
    mo.vstack(
        [
            p1_far,
            viz.boundary(
                _X,
                _y,
                _w,
                _b,
                title=f"least squares on ±1 labels: {_n_wrong} of {len(_y)} misclassified",
                special=_easy,
                special_label="easy points (y = +1)",
                limits=(-3.5, 10.5, -7.5, 4.5),
                legend_loc="upper right",
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    At 10 units away the fit gets 21 of 100 points wrong, and none of the mistakes are the points you moved.

    The classifier itself is one line:

    $$\hat{y}_i = \operatorname{sign}(w \cdot x_i + b)$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $w \cdot x_i$ | "w dot x i": multiply matching entries, add them up | `X[i] @ w` |
    | $w \cdot x_i + b$ | the **score** of row $i$ | `X[i] @ w + b` |
    | $\operatorname{sign}(\cdot)$ | $+1$ if positive, $-1$ if negative | `np.sign(...)` |

    **Notation check.** Which line computes $\hat{y}_i$ for *every* row at once?

    - **A** &nbsp; `np.sign(X @ w + b)`
    - **B** &nbsp; `np.sign(X * w + b)`
    - **C** &nbsp; `np.sign(w @ X + b)`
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
                    "A": "`X @ w` takes the dot product of each row of `X` with `w`: one score per row, shape `(n,)`.",
                    "B": "`*` multiplies entry by entry. You'd get an `(n, d)` array, one number per feature per row, never added up.",
                    "C": "`w @ X` puts `w` on the left, so its length would have to match the number of rows `n`, not the number of features `d`.",
                },
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 2 · What a boundary is

    Why did the fit give up a boundary with 0 mistakes? Compare two boundaries on the data with the easy points 8 units away: the one least squares found *before* you moved anything, and the one it finds now.
    """)
    return


@app.cell
def _(mo, tools):
    _X, _y, _easy = tools.dragged_blobs(8.0)
    _X0, _y0, _ = tools.dragged_blobs(0.0)
    _rows = []
    for _name, (_w, _b) in (
        ("the old boundary (fitted at distance 0)", tools.fit_least_squares_classifier(_X0, _y0)),
        ("least squares now (fitted at distance 8)", tools.fit_least_squares_classifier(_X, _y)),
    ):
        _se = tools.squared_error(_X, _y, _w, _b)
        _rows.append(
            f"| {_name} | {tools.count_mistakes(_X, _y, _w, _b)} | {_se.sum():.0f} | {_se[_easy].sum():.0f} | {(_X[_easy] @ _w + _b).mean():.1f} |"
        )
    mo.md(
        "| Boundary | Mistakes | Total squared error | of which: the 20 easy points | Average score of an easy point |\n"
        "|---|---|---|---|---|\n" + "\n".join(_rows)
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    The boundary with **zero mistakes** has the far larger squared error, so least squares rejects it. Squared error wants every score to *equal* its label. An easy point that scores 9 when its label is $+1$ is charged $(9 - 1)^2 = 64$ for being too right, and the fit tilts the boundary to bring those scores down.

    A classifier needs two things from a point, and the score mixes them up: **which side** of the boundary it's on, and **how far**.

    The boundary is the set of points whose score is zero:

    $$w \cdot x + b = 0$$

    and the signed distance from row $i$ to it is

    $$\text{dist}_i = \frac{w \cdot x_i + b}{\lVert w \rVert}, \qquad \lVert w \rVert = \sqrt{\sum_{j=1}^{d} w_j^2}$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $w \cdot x + b = 0$ | "all points with score zero". A line in 2D, a plane in 3D, a *hyperplane* in general | |
    | $w_j$ | "w j": entry $j$ of $w$ | `w[j]` |
    | $\sum_{j=1}^{d}$ | "sum over $j$ from 1 to $d$": add up over the features | `.sum()` |
    | $\lVert w \rVert$ | "the norm of w": its length | `np.linalg.norm(w)` |

    Drag the sliders. Three things to find:

    - `w` is always perpendicular to the boundary and points at the positive side.
    - "shift" slides the boundary without turning it.
    - "scale" multiplies `w` and `b` by the same number. The **score** changes. The boundary and the **distance** don't.

    📺 Optional refresher: 3Blue1Brown, *Essence of linear algebra*, Ch 9 *Dot products and duality*.
    """)
    return


@app.cell
def _(mo):
    p2_angle = mo.ui.slider(-180, 180, step=5, value=30, label="direction of w (degrees)", show_value=True)
    p2_shift = mo.ui.slider(-3, 3, step=0.1, value=0.5, label="shift the boundary along w", show_value=True)
    p2_scale = mo.ui.slider(0.25, 3, step=0.25, value=1.0, label="scale w and b together", show_value=True)
    p2_x1 = mo.ui.slider(-3.5, 3.5, step=0.1, value=2.0, label="point x₁", show_value=True)
    p2_x2 = mo.ui.slider(-3.5, 3.5, step=0.1, value=2.5, label="point x₂", show_value=True)
    return p2_angle, p2_scale, p2_shift, p2_x1, p2_x2


@app.cell
def _(mo, np, p2_angle, p2_scale, p2_shift, p2_x1, p2_x2, viz):
    _theta = np.radians(p2_angle.value)
    _w = p2_scale.value * np.array([np.cos(_theta), np.sin(_theta)])
    _b = -p2_scale.value * p2_shift.value
    mo.hstack(
        [
            mo.vstack(
                [
                    mo.md("**Boundary**"), p2_angle, p2_shift, p2_scale,
                    mo.md("**Point**"), p2_x1, p2_x2,
                    mo.md(f"`w = [{_w[0]:.2f}, {_w[1]:.2f}]`  \n`b = {_b:.2f}`"),
                ]
            ),
            viz.hyperplane(_w, _b, (p2_x1.value, p2_x2.value)),
        ],
        justify="start",
        align="center",
        gap=2,
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Notation check.** Which line computes $\lVert w \rVert = \sqrt{\sum_{j=1}^{d} w_j^2}$ ?

    - **A** &nbsp; `np.abs(w).sum()`
    - **B** &nbsp; `np.sqrt((w ** 2).sum())`
    - **C** &nbsp; `(w ** 2).sum()`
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
                "B",
                {
                    "A": "That adds absolute values: $\\sum_j |w_j|$. It's a different way to measure size, written $\\lVert w \\rVert_1$.",
                    "B": "Square each entry, add, take the root: read the formula inside-out. `np.linalg.norm(w)` does the same.",
                    "C": "That's $\\lVert w \\rVert^2$, the squared length: the square root is missing. You'll want exactly this in Part 3.",
                },
            ),
        ]
    )
    return


@app.cell
def _(np):
    # TODO (Part 2): dist_i = (w · x_i + b) / ‖w‖ for every row of X.
    def signed_distance(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
        """Return the signed distance from each row of X to the boundary w·x + b = 0, shape (n,)."""
        raise NotImplementedError

    return (signed_distance,)


@app.cell
def _(checks, signed_distance):
    checks.check_signed_distance(signed_distance)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 3 · The margin and the hinge loss

    Counting mistakes isn't enough to pick a boundary either. These two blobs have a gap between them. Turn the boundary and watch the accuracy.
    """)
    return


@app.cell
def _(tools):
    X_sep, y_sep = tools.separable_blobs()
    X_ov, y_ov = tools.overlapping_blobs()
    return X_ov, X_sep, y_ov, y_sep


@app.cell
def _(mo):
    p3_angle = mo.ui.slider(-40, 100, step=2, value=0, label="direction of w (degrees)", show_value=True)
    return (p3_angle,)


@app.cell
def _(X_sep, mo, np, p3_angle, signed_distance, tools, viz, y_sep):
    _theta = np.radians(p3_angle.value)
    _w = np.array([np.cos(_theta), np.sin(_theta)])
    try:
        _gap = f"closest point is {(y_sep * signed_distance(X_sep, _w, 0.0)).min():.2f} away"
    except NotImplementedError:
        _gap = "(write signed_distance in Part 2 to see the gap here)"
    except Exception as _e:  # noqa: BLE001
        _gap = f"(signed_distance raised {type(_e).__name__})"
    mo.vstack(
        [
            p3_angle,
            viz.boundary(
                X_sep, y_sep, _w, 0.0, closest=True, title=f"accuracy {tools.linear_accuracy(X_sep, y_sep, _w, 0.0):.0%}   ·   {_gap}"
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    Every direction from about −20° to 80° scores 100%, so accuracy can't choose between them. The purple gap can: at −20° a new point barely off the data lands on the wrong side, and near 50° there is room to spare. The boundary with the widest gap to its closest point is the **maximum-margin** boundary.

    **Turning "widest gap" into a loss.** Part 2 showed that scaling `w` and `b` changes scores but not the boundary. Use that freedom: demand that every point score at least 1 on its own side,

    $$y_i\,(w \cdot x_i + b) \ge 1 \quad \text{for every row } i$$

    The closest points then score exactly 1, so they sit at distance $1 / \lVert w \rVert$ (your `signed_distance` formula). A wider gap means a **smaller** $\lVert w \rVert$.

    When the classes overlap, no `w` meets every demand. So charge for each violation instead of forbidding it:

    $$L(w, b) = \tfrac{1}{2}\lVert w \rVert^2 + C \sum_{i=1}^{n} \max\bigl(0,\ 1 - y_i\,(w \cdot x_i + b)\bigr)$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $y_i\,(w \cdot x_i + b)$ | "the margin of row $i$": the score, flipped so that positive always means *correct side* | `y * (X @ w + b)` |
    | $\max(0,\ \cdot\,)$ | "zero unless it's positive" | `np.maximum(0, ...)` |
    | $\max(0,\ 1 - \text{margin})$ | the **hinge loss**: how far short of 1 the margin falls, or 0 | |
    | $\sum_{i=1}^{n}$ | "sum over the rows" | `.sum()` |
    | $\tfrac{1}{2}\lVert w \rVert^2$ | "half the squared length of w" (small = wide gap) | `0.5 * w @ w` |
    | $C$ | a knob you choose: the price of one unit of violation | `C` |

    Slide one point's margin and compare what each loss charges it. Squared loss is the one from Part 1.
    """)
    return


@app.cell
def _(mo):
    p3_m = mo.ui.slider(-3, 6, step=0.1, value=4.0, label="margin of one point", show_value=True)
    return (p3_m,)


@app.cell
def _(mo, p3_m, viz):
    mo.vstack([p3_m, viz.loss_curves(p3_m.value)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Notation check.** A point has label $y_i = +1$ and score $w \cdot x_i + b = 4$. What does $\max\bigl(0,\ 1 - y_i\,(w \cdot x_i + b)\bigr)$ charge it?

    - **A** &nbsp; 0
    - **B** &nbsp; 3
    - **C** &nbsp; 9
    """)
    return


@app.cell
def _(mo):
    q3 = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q3,)


@app.cell
def _(checks, mo, q3):
    mo.vstack(
        [
            q3,
            checks.quiz(
                q3.value,
                "A",
                {
                    "A": "$1 - 4 = -3$, and $\\max(0, -3) = 0$. A point that is safely on its own side costs nothing, however far away it is.",
                    "B": "$1 - 4$ is $-3$, not $3$, and the $\\max(0, \\cdot)$ turns anything negative into 0.",
                    "C": "That's the squared loss $(1 - 4)^2$, the one that tilted the boundary in Part 1. The hinge has no square.",
                },
            ),
        ]
    )
    return


@app.cell
def _(np):
    # TODO (Part 3): L(w, b) = ½‖w‖² + C · Σ_i max(0, 1 − y_i (w · x_i + b))
    def hinge_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, C: float) -> float:
        """Return the SVM loss: one number."""
        raise NotImplementedError

    return (hinge_loss,)


@app.cell
def _(checks, hinge_loss):
    checks.check_hinge_loss(hinge_loss)
    return


@app.cell
def _(mo):
    mo.md(r"""
    To minimise $L$ by gradient steps you need its slope in each direction:

    $$\frac{\partial L}{\partial w} = w \;-\; C \sum_{i\,:\ y_i (w \cdot x_i + b) \lt 1} y_i\, x_i
    \qquad\qquad
    \frac{\partial L}{\partial b} = -\,C \sum_{i\,:\ y_i (w \cdot x_i + b) \lt 1} y_i$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\dfrac{\partial L}{\partial w}$ | "the gradient of L with respect to w": for each weight, how fast $L$ rises when you nudge it | an array shaped like `w` |
    | $\dfrac{\partial L}{\partial b}$ | the same for `b` | one number |
    | $\sum_{i\,:\ \text{condition}}$ | "sum over only the rows where the condition holds" | a boolean mask: `inside = y * (X @ w + b) < 1`, then index with `[inside]` |
    | $y_i\, x_i$ | row $i$ multiplied by its label | `y[inside, None] * X[inside]`, then `.sum(axis=0)` |

    Where each piece comes from: $\tfrac12\lVert w \rVert^2$ has slope $w$. A hinge term with margin above 1 is flat (slope 0); with margin below 1 it is the straight line $1 - y_i(w \cdot x_i + b)$, whose slope in $w$ is $-y_i x_i$.

    **The kink.** Exactly at margin $= 1$ the hinge has a corner: slope $-1$ on one side, $0$ on the other, and no single slope at the corner itself. Pick either. The formula above picks $0$ (that's the strict $\lt$). A slope chosen this way is called a *subgradient*, and gradient descent works with it.
    """)
    return


@app.cell
def _(np):
    # TODO (Part 3): the two gradients from the formulas above.
    def hinge_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, C: float) -> tuple[np.ndarray, float]:
        """Return (grad_w, grad_b): grad_w has the shape of w, grad_b is one number."""
        raise NotImplementedError

    return (hinge_grad,)


@app.cell
def _(checks, hinge_grad):
    checks.check_hinge_grad(hinge_grad)
    return


@app.cell
def _(hinge_grad, np):
    # TODO (Part 3): start at w = zeros, b = 0. Each step: w = w - lr * grad_w and b = b - lr * grad_b.
    def fit_svm(X: np.ndarray, y: np.ndarray, C: float, lr: float, steps: int) -> tuple[np.ndarray, float]:
        """Return (w, b) after `steps` gradient steps on the SVM loss."""
        raise NotImplementedError

    return (fit_svm,)


@app.cell
def _(X_ov, checks, fit_svm, y_ov):
    checks.check_fit_svm(fit_svm, X_ov, y_ov)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **What `C` buys.** These blobs overlap: the best any straight line can do is 3 mistakes out of 80, so "every margin at least 1" has no solution. Your `fit_svm` handles it. The dashed lines are where the score is $\pm 1$; the distance between them is $2 / \lVert w \rVert$.

    The circled points are the **support vectors**: the ones on or inside the dashed lines. They are the only rows in the gradient's sum, so they alone decide where the boundary goes. Move `C` from small to large. What happens to the width, and to the number of points that have a say?
    """)
    return


@app.cell
def _(mo):
    p3_C = mo.ui.slider(steps=[0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100], value=1, label="C", show_value=True)
    return (p3_C,)


@app.cell
def _(X_ov, checks, fit_svm, mo, np, p3_C, tools, viz, y_ov):
    try:
        _C = float(p3_C.value)
        _w, _b = fit_svm(X_ov, y_ov, _C, 0.002 / max(_C, 1.0), 3000)
        _support = y_ov * (X_ov @ _w + _b) <= 1.01
        _out = viz.boundary(
            X_ov,
            y_ov,
            _w,
            _b,
            margins=True,
            support=_support,
            title=(
                f"C = {_C:g}:  margin width 2/‖w‖ = {2 / np.linalg.norm(_w):.2f},  {int(_support.sum())} support vectors,  "
                f"{tools.count_mistakes(X_ov, y_ov, _w, _b)} mistakes"
            ),
        )
    except NotImplementedError:
        _out = checks.needs("hinge_grad", "fit_svm")
    except Exception as _e:  # noqa: BLE001
        _out = checks.crashed(_e)
    mo.vstack([p3_C, _out])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 4 · When no line works

    New data: a disc of orange points inside a ring of blue ones. Here is the best your `fit_svm` can do. A coin flip scores 50%.
    """)
    return


@app.cell
def _(tools):
    X_circ, y_circ = tools.circles()
    return X_circ, y_circ


@app.cell
def _(X_circ, checks, fit_svm, tools, viz, y_circ):
    try:
        _w, _b = fit_svm(X_circ, y_circ, 1.0, 0.002, 3000)
        _out = viz.boundary(
            X_circ, y_circ, _w, _b, title=f"fit_svm on the circles: {tools.linear_accuracy(X_circ, y_circ, _w, _b):.0%} correct"
        )
    except NotImplementedError:
        _out = checks.needs("hinge_grad", "fit_svm")
    except Exception as _e:  # noqa: BLE001
        _out = checks.crashed(_e)
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    No `w`, `b` or `C` fixes this: the model can only draw a straight line. But the classes do differ in one number, their distance from the origin. Hand the model that number as a third feature:

    $$\phi(x) = \bigl(x_1,\ \ x_2,\ \ x_1^2 + x_2^2\bigr)$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\phi$ | "phi": a **feature map**, a function applied to every row before the model sees it | `lift(X)` |
    | $x_1,\ x_2$ | the first and second feature of one point | `X[:, 0]`, `X[:, 1]` for all rows |
    | $(\,\cdot\,,\ \cdot\,,\ \cdot\,)$ | a point with three coordinates | a row of an `(n, 3)` array |
    """)
    return


@app.cell
def _(np):
    # TODO (Part 4): φ(x) = (x₁, x₂, x₁² + x₂²) for every row.
    def lift(X: np.ndarray) -> np.ndarray:
        """Return an (n, 3) array: the two columns of X, then x₁² + x₂²."""
        raise NotImplementedError

    return (lift,)


@app.cell
def _(checks, lift):
    checks.check_lift(lift)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Your lifted points, in 3D. Rotate the view, then set the height of the flat plane so it separates the colours. A flat plane up here is a circle back in the original 2D.
    """)
    return


@app.cell
def _(mo):
    p4_height = mo.ui.slider(0, 1.5, step=0.02, value=1.2, label="height of the plane", show_value=True)
    return (p4_height,)


@app.cell
def _(X_circ, checks, lift, mo, np, p4_height, tools, viz, y_circ):
    try:
        _Z = np.asarray(lift(X_circ), dtype=float)
        _rule = np.where(_Z[:, 2] < p4_height.value, 1.0, -1.0)
        _out = mo.vstack(
            [
                mo.md(
                    f"Rule: predict +1 below the plane, where x₁² + x₂² < {p4_height.value:.2f}. "
                    f"**Accuracy {tools.accuracy(_rule, y_circ):.0%}.**"
                ),
                viz.lift_3d(_Z, y_circ, p4_height.value),
            ]
        )
    except NotImplementedError:
        _out = checks.needs("lift")
    except Exception as _e:  # noqa: BLE001
        _out = checks.crashed(_e)
    mo.vstack([p4_height, _out])
    return


@app.cell
def _(X_circ, checks, fit_svm, lift, mo, np, tools, y_circ):
    try:
        _Z = np.asarray(lift(X_circ), dtype=float)
        _w, _b = fit_svm(_Z, y_circ, 1.0, 0.002, 3000)
        _out = mo.md(
            f"""
            You don't have to place the plane by hand. `fit_svm(lift(X), y, ...)`, the same linear code on three features, finds

            `w = [{_w[0]:.2f}, {_w[1]:.2f}, {_w[2]:.2f}]`, `b = {_b:.2f}` &nbsp;→&nbsp; **accuracy {tools.linear_accuracy(_Z, y_circ, _w, _b):.0%}**

            The first two weights are small, so its plane is nearly flat. It crosses zero where x₁² + x₂² ≈ −b / w₃ = {-_b / _w[2]:.2f}: a circle of radius {np.sqrt(max(-_b / _w[2], 0)):.2f}.
            """
        )
    except NotImplementedError:
        _out = checks.needs("fit_svm", "lift")
    except Exception as _e:  # noqa: BLE001
        _out = checks.crashed(_e)
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 5 · The kernel: features without building them

    Lifting worked because you could see which feature the circles needed. Here are two interleaved half-moons. Try the same trick.
    """)
    return


@app.cell
def _(tools):
    X_moons, y_moons = tools.moons()
    return X_moons, y_moons


@app.cell
def _(X_moons, checks, fit_svm, lift, mo, tools, viz, y_moons):
    try:
        _w, _b = fit_svm(X_moons, y_moons, 1.0, 0.002, 3000)
        _Z = lift(X_moons)
        _w3, _b3 = fit_svm(_Z, y_moons, 1.0, 0.002, 3000)
        _plain, _lifted = tools.linear_accuracy(X_moons, y_moons, _w, _b), tools.linear_accuracy(_Z, y_moons, _w3, _b3)
        _out = mo.vstack(
            [
                viz.boundary(X_moons, y_moons, _w, _b, title=f"fit_svm on the moons: {_plain:.1%} correct"),
                mo.md(f"With your `lift` feature added: **{_lifted:.1%}**. The feature that solved the circles does nothing here."),
            ]
        )
    except NotImplementedError:
        _out = checks.needs("fit_svm", "lift")
    except Exception as _e:  # noqa: BLE001
        _out = checks.crashed(_e)
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    Inventing a feature for every new dataset doesn't scale. The way out starts with a fact about your `fit_svm` loop: `w` starts at zero, and every step adds multiples of training rows to it (and shrinks it). So at every step, `w` is a weighted sum of training rows:

    $$w = \sum_{i=1}^{n} \alpha_i\, y_i\, x_i$$

    Substitute that into the score of a new point $x$:

    $$f(x) = w \cdot x + b = \sum_{i=1}^{n} \alpha_i\, y_i\,(x_i \cdot x) + b$$

    The data now appear only inside dot products $x_i \cdot x$, and a dot product is a measure of **similarity** between a training point and the new point. Swap in a different similarity $k$:

    $$f(x) = \sum_{i=1}^{n} \alpha_i\, y_i\, k(x_i, x) + b$$

    That is the whole kernel trick. Every training point votes for its own label $y_i$, weighted by how much it counts ($\alpha_i$) and by how similar it is to $x$. The similarity used most often is the RBF kernel:

    $$k(x, x') = \exp\bigl(-\gamma\, \lVert x - x' \rVert^2\bigr)$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\alpha_i$ | "alpha i": how much training row $i$ counts. One number per training row | `alpha[i]` |
    | $f(x)$ | "f of x": the score of a point $x$ | |
    | $k(x_i, x)$ | "the kernel": a similarity between two points, swapped in for their dot product | one entry of `K` |
    | $x'$ | "x prime": just a second point | |
    | $\lVert x - x' \rVert^2$ | the squared distance between the two points | `((x - x2) ** 2).sum()` |
    | $\gamma$ | "gamma": a knob you choose. Larger means similarity dies off over a shorter distance | `gamma` |
    | $\exp$ | "e to the power of" | `np.exp` |

    For many points at once, collect the similarities in a matrix. If $A$ has rows $A_1, \dots, A_n$ and $B$ has rows $B_1, \dots, B_m$:

    $$K_{ij} = k(A_i, B_j) = \exp\bigl(-\gamma\, \lVert A_i - B_j \rVert^2\bigr)$$

    | Symbol | Say it | numpy |
    |---|---|---|
    | $K_{ij}$ | "K i j": the entry in row $i$, column $j$ | `K[i, j]` |
    | $A_i$ | row $i$ of the matrix $A$ | `A[i]` |

    Two ways to get all the squared distances without a Python loop:

    - Broadcasting: `A[:, None, :] - B[None, :, :]` has shape `(n, m, d)`. Simple, but it builds an `n × m × d` array.
    - Dot products: $\lVert a - b \rVert^2 = a \cdot a - 2\, a \cdot b + b \cdot b$, so all you need is `A @ B.T` and the squared length of each row. Much less memory, and it shows that this kernel too is built from dot products.
    """)
    return


@app.cell
def _(np):
    # TODO (Part 5): K[i, j] = exp(−γ ‖A_i − B_j‖²). No Python loops.
    def rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
        """Return the kernel matrix K with one row per row of A and one column per row of B."""
        raise NotImplementedError

    return (rbf_kernel,)


@app.cell
def _(checks, rbf_kernel):
    checks.check_rbf_kernel(rbf_kernel)
    return


@app.cell
def _(mo):
    mo.md(r"""
    What your kernel measures: pick a training point $x_i$ and see how similar every location on the plane is to it. Change $\gamma$ and watch the bump grow and shrink.
    """)
    return


@app.cell
def _(mo):
    p5_i = mo.ui.slider(0, 299, step=1, value=7, label="training point i", show_value=True)
    p5_gamma = mo.ui.slider(steps=[0.03, 0.1, 0.3, 1, 3, 10, 30, 100], value=3, label="γ", show_value=True)
    return p5_gamma, p5_i


@app.cell
def _(X_moons, checks, mo, p5_gamma, p5_i, rbf_kernel, viz, y_moons):
    try:
        _xx, _yy, _points = viz.grid(X_moons)
        _k = rbf_kernel(X_moons[p5_i.value : p5_i.value + 1], _points, float(p5_gamma.value))
        _out = viz.kernel_bump(X_moons, y_moons, p5_i.value, _xx, _yy, _k, float(p5_gamma.value))
    except NotImplementedError:
        _out = checks.needs("rbf_kernel")
    except Exception as _e:  # noqa: BLE001
        _out = checks.crashed(_e)
    mo.vstack([mo.hstack([p5_i, p5_gamma], justify="start", gap=2), _out])
    return


@app.cell
def _(mo):
    mo.md(r"""
    Now the score. With `K = rbf_kernel(X_train, X_new, gamma)`, column $j$ of `K` holds the similarity of every training point to new point $j$, and

    $$f_j = \sum_{i=1}^{n} \alpha_i\, y_i\, K_{ij} + b$$

    | Symbol | Say it | numpy |
    |---|---|---|
    | $f_j$ | the score of new point $j$ | `f[j]` |
    | $\sum_{i=1}^{n} (\cdot)_i\, K_{ij}$ | "for each column $j$, sum down the rows $i$": a vector times a matrix | `v @ K` |
    """)
    return


@app.cell
def _(np):
    # TODO (Part 5): f_j = Σ_i α_i y_i K[i, j] + b for every column j of K.
    def kernel_decision(alpha: np.ndarray, y: np.ndarray, K: np.ndarray, b: float) -> np.ndarray:
        """Return one score per new point.

        alpha, y: one entry per training point, shape (n,). K: shape (n, m), training points by new points.
        """
        raise NotImplementedError

    return (kernel_decision,)


@app.cell
def _(checks, kernel_decision):
    checks.check_kernel_decision(kernel_decision)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Training.** `tools.fit_kernel_svm(K, y)` finds `alpha` and `b`. It takes the same gradient steps as your `fit_svm`, written for $\alpha$ instead of $w$. Since $w = \sum_i \alpha_i y_i x_i$, your update `w = w - lr * (w - C * Σ y_i x_i)` over the rows inside the margin is, entry by entry,

    `alpha[i] = (1 - lr) * alpha[i] + lr * C * (1 if row i is inside the margin else 0)`

    and `w` is never built. (It also shrinks `lr` as it goes, to stop the kinks making it bounce. It's about ten lines: read it in `tools.py`.) From here on $C = 1$.

    The next cell is glue around your two functions. Nothing to write.
    """)
    return


@app.cell
def _(kernel_decision, np, rbf_kernel, tools):
    def train_kernel_svm(X_train: np.ndarray, y_train: np.ndarray, gamma: float) -> tuple[np.ndarray, float]:
        """Train a kernel SVM with your rbf_kernel. Return (alpha, b)."""
        return tools.fit_kernel_svm(rbf_kernel(X_train, X_train, gamma), y_train)

    def kernel_scores(X_train: np.ndarray, y_train: np.ndarray, alpha: np.ndarray, b: float, X_new: np.ndarray, gamma: float) -> np.ndarray:
        """Score new points with your rbf_kernel and kernel_decision."""
        return kernel_decision(alpha, y_train, rbf_kernel(X_train, X_new, gamma), b)

    return kernel_scores, train_kernel_svm


@app.cell
def _(X_moons, checks, kernel_scores, mo, np, tools, train_kernel_svm, viz, y_moons):
    try:
        _gamma = 3.0
        _alpha, _b = train_kernel_svm(X_moons, y_moons, _gamma)
        _xx, _yy, _points = viz.grid(X_moons)
        _train_acc = tools.accuracy(np.sign(kernel_scores(X_moons, y_moons, _alpha, _b, X_moons, _gamma)), y_moons)
        _support = _alpha > 0.05
        _out = mo.vstack(
            [
                viz.regions(
                    X_moons,
                    y_moons,
                    _xx,
                    _yy,
                    kernel_scores(X_moons, y_moons, _alpha, _b, _points, _gamma),
                    support=_support,
                    title=f"kernel SVM, γ = 3:  {_train_acc:.1%} correct,  {int(_support.sum())} of {len(y_moons)} points with αᵢ > 0.05",
                ),
                mo.md(
                    "No feature was designed for this. The uncircled points have αᵢ near zero: they were almost never inside the margin "
                    "during training, so they barely vote. The circled ones are this model's support vectors."
                ),
            ]
        )
    except NotImplementedError:
        _out = checks.needs("rbf_kernel", "kernel_decision")
    except Exception as _e:  # noqa: BLE001
        _out = checks.crashed(_e)
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The dual, in one paragraph.** There is a second way to train this model: rewrite the whole problem in terms of $\alpha$ alone, with no `w` anywhere. That rewritten problem is called the *dual*, and it is reached with Lagrange multipliers. It describes the same model and has the same answer. What it buys: the data enter only through `K`, every point outside the margin gets $\alpha_i$ exactly zero, and libraries solve it with specialised solvers that are faster than gradient steps. You can use all of that without the derivation.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 6 · Choosing the kernel width

    If a narrow bump lets the boundary bend around the data, why not make it very narrow? Here is $\gamma = 1000$ on the moons, scored twice: on the 300 points it trained on, and on 1,000 fresh points drawn from the same source.
    """)
    return


@app.cell
def _(X_moons, checks, kernel_scores, mo, np, tools, train_kernel_svm, viz, y_moons):
    try:
        _gamma = 1000.0
        _alpha, _b = train_kernel_svm(X_moons, y_moons, _gamma)
        _X_fresh, _y_fresh = tools.moons(1000, seed=2)
        _train_acc = tools.accuracy(np.sign(kernel_scores(X_moons, y_moons, _alpha, _b, X_moons, _gamma)), y_moons)
        _fresh_acc = tools.accuracy(np.sign(kernel_scores(X_moons, y_moons, _alpha, _b, _X_fresh, _gamma)), _y_fresh)
        _xx, _yy, _points = viz.grid(X_moons, steps=140)
        _out = mo.vstack(
            [
                mo.md(f"**Training points: {_train_acc:.0%} correct. Fresh points: {_fresh_acc:.0%} correct.**"),
                viz.regions(
                    X_moons,
                    y_moons,
                    _xx,
                    _yy,
                    kernel_scores(X_moons, y_moons, _alpha, _b, _points, _gamma),
                    title="γ = 1000: a small island around each blue training point, orange everywhere else",
                ),
            ]
        )
    except NotImplementedError:
        _out = checks.needs("rbf_kernel", "kernel_decision")
    except Exception as _e:  # noqa: BLE001
        _out = checks.crashed(_e)
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    The model memorised its training points, and its score on them says nothing about new ones. You rarely get to draw fresh data, so set some aside *before* training and never train on it: a **held-out** (validation) set.

    The number to watch is accuracy on the held-out rows:

    $$\text{accuracy} = \frac{1}{n} \sum_{i=1}^{n} \mathbb{1}\bigl[\hat{y}_i = y_i\bigr]$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\mathbb{1}[\,\cdot\,]$ | "indicator": 1 if the statement inside is true, 0 if not | a comparison: `True`/`False`, which numpy adds up as 1/0 |
    | $\frac{1}{n} \sum_{i=1}^{n}$ | "the mean over the rows" | `.mean()` |

    **Notation check.** Which line computes it?

    - **A** &nbsp; `(y_hat == y).sum()`
    - **B** &nbsp; `(y_hat * y).mean()`
    - **C** &nbsp; `(y_hat == y).mean()`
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
                "C",
                {
                    "A": "That's the sum without the $\\frac{1}{n}$: the *count* of correct rows, not the fraction.",
                    "B": "With ±1 labels, `y_hat * y` is +1 for a hit and −1 for a miss, so its mean is (hits − misses) / n: 90% accuracy would come out as 0.8.",
                    "C": "`y_hat == y` is the indicator, row by row, and `.mean()` is the $\\frac{1}{n}\\sum$.",
                },
            ),
        ]
    )
    return


@app.cell
def _(np):
    # TODO (Part 6): shuffle the row order with np.random.default_rng(seed).permutation(n),
    # hold out the first int(n * val_fraction) shuffled rows, and train on the rest.
    def train_val_split(
        X: np.ndarray, y: np.ndarray, val_fraction: float, seed: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (X_train, y_train, X_val, y_val). Every row lands in exactly one of the two sets, with its label."""
        raise NotImplementedError

    return (train_val_split,)


@app.cell
def _(checks, train_val_split):
    checks.check_train_val_split(train_val_split)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Your split of the moons: 200 rows to train on (dots) and 100 held out (crosses). Sweep $\gamma$ from one end to the other. The training score keeps climbing. Where does the held-out score peak?
    """)
    return


@app.cell
def _(mo):
    p6_gamma = mo.ui.slider(
        steps=[0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000], value=1, label="γ", show_value=True, debounce=True
    )
    return (p6_gamma,)


@app.cell
def _(X_moons, checks, kernel_scores, np, tools, train_kernel_svm, train_val_split, y_moons):
    # Provided: train at one γ on your training rows and score both sets.
    def moons_run(gamma: float) -> dict:
        """Train at this γ on the training split. Return the split, alpha, b and both accuracies."""
        X_tr, y_tr, X_va, y_va = train_val_split(X_moons, y_moons, 1 / 3, 0)
        alpha, b = train_kernel_svm(X_tr, y_tr, gamma)
        return {
            "X_tr": X_tr, "y_tr": y_tr, "X_va": X_va, "y_va": y_va, "alpha": alpha, "b": b,
            "train": tools.accuracy(np.sign(kernel_scores(X_tr, y_tr, alpha, b, X_tr, gamma)), y_tr),
            "val": tools.accuracy(np.sign(kernel_scores(X_tr, y_tr, alpha, b, X_va, gamma)), y_va),
        }

    try:
        gamma_grid = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000]
        gamma_runs = [moons_run(float(_g)) for _g in gamma_grid]
        gamma_problem = None
    except NotImplementedError:
        gamma_grid, gamma_runs, gamma_problem = [], [], checks.needs("rbf_kernel", "kernel_decision", "train_val_split")
    except Exception as _e:  # noqa: BLE001
        gamma_grid, gamma_runs, gamma_problem = [], [], checks.crashed(_e)
    return gamma_grid, gamma_problem, gamma_runs, moons_run


@app.cell
def _(gamma_grid, gamma_problem, gamma_runs, kernel_scores, mo, p6_gamma, viz):
    if gamma_problem is not None:
        _out = gamma_problem
    else:
        _gamma = float(p6_gamma.value)
        _run = gamma_runs[gamma_grid.index(p6_gamma.value)]
        _xx, _yy, _points = viz.grid(_run["X_tr"], steps=110)
        _out = mo.vstack(
            [
                viz.regions(
                    _run["X_tr"],
                    _run["y_tr"],
                    _xx,
                    _yy,
                    kernel_scores(_run["X_tr"], _run["y_tr"], _run["alpha"], _run["b"], _points, _gamma),
                    X_val=_run["X_va"],
                    y_val=_run["y_va"],
                    title=f"γ = {_gamma:g}:  training {_run['train']:.0%}   ·   held out {_run['val']:.0%}",
                ),
                viz.gamma_curve(gamma_grid, [_r["train"] for _r in gamma_runs], [_r["val"] for _r in gamma_runs], _gamma),
            ]
        )
    mo.vstack([p6_gamma, _out])
    return


@app.cell
def _(mo):
    mo.md(r"""
    Small $\gamma$: bumps so wide that every point looks similar to every other, and the boundary can barely bend (underfit). Large $\gamma$: each point is similar only to itself (memorising). You choose $\gamma$, and $C$, by the held-out score, never by the training score.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 7 · Real data: is it a 3?

    1,797 handwritten digits, each an 8×8 image flattened into 64 features. The question: **is this digit a 3?** Label $+1$ for a 3, $-1$ for anything else. Nothing in your code needs to change for 64 features.

    Before training anything, here is the laziest possible classifier: always answer $-1$.
    """)
    return


@app.cell
def _(np, tools):
    X_digits, digit_labels = tools.digits()
    y_digits = np.where(digit_labels == 3, 1.0, -1.0)
    return X_digits, digit_labels, y_digits


@app.cell
def _(X_digits, digit_labels, mo, np, tools, viz, y_digits):
    _always_no = -np.ones(len(y_digits))
    mo.vstack(
        [
            viz.digit_grid(X_digits, digit_labels, target=3),
            mo.md(
                f"{int((y_digits > 0).sum())} of the {len(y_digits):,} images are a 3. "
                f"**Always answering −1 is {tools.accuracy(_always_no, y_digits):.1%} accurate**, and it never finds a single 3."
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    When one class is rare, accuracy rewards ignoring it. Count the four possible outcomes separately instead:

    $$TP = \sum_{i=1}^{n} \mathbb{1}\bigl[\hat{y}_i = +1 \text{ and } y_i = +1\bigr]$$

    and likewise $FP$ (predicted $+1$, truly $-1$) and $FN$ (predicted $-1$, truly $+1$). Then

    $$\text{precision} = \frac{TP}{TP + FP} \qquad\qquad \text{recall} = \frac{TP}{TP + FN}$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $TP$ | "true positives": flagged, and really a 3 | `((y_pred == 1) & (y_true == 1)).sum()` |
    | $FP$ | "false positives": flagged, but not a 3 | |
    | $FN$ | "false negatives": a real 3 that was missed | |
    | precision | "of the ones I flagged, what fraction were right?" | |
    | recall | "of the real 3s, what fraction did I find?" | |
    """)
    return


@app.cell
def _(np):
    # TODO (Part 7): precision = TP / (TP + FP) and recall = TP / (TP + FN).
    # If a denominator is 0 (nothing flagged, or no real positives), return 0.0 for that one.
    def precision_recall(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
        """Return (precision, recall) for ±1 labels and ±1 predictions."""
        raise NotImplementedError

    return (precision_recall,)


@app.cell
def _(checks, precision_recall):
    checks.check_precision_recall(precision_recall)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Now train your kernel SVM on 70% of the digits ($\gamma = 0.2$, $C = 1$) and score the held-out 30%. The histogram shows the score $f(x)$ of every held-out image. The classifier flags everything right of the line. Move the line: what do you give up to find every 3?

    (If the next cell takes more than a second or two, your `rbf_kernel` is building an `n × n × d` array. Switch to the dot-product form from Part 5.)
    """)
    return


@app.cell
def _(X_digits, checks, kernel_scores, train_kernel_svm, train_val_split, y_digits):
    try:
        _X_tr, _y_tr, X_digits_val, y_digits_val = train_val_split(X_digits, y_digits, 0.3, 0)
        _alpha, _b = train_kernel_svm(_X_tr, _y_tr, 0.2)
        digit_scores = kernel_scores(_X_tr, _y_tr, _alpha, _b, X_digits_val, 0.2)
        digit_train = (_X_tr, _y_tr)
        digit_problem = None
    except NotImplementedError:
        X_digits_val = y_digits_val = digit_scores = digit_train = None
        digit_problem = checks.needs("rbf_kernel", "kernel_decision", "train_val_split")
    except Exception as _e:  # noqa: BLE001
        X_digits_val = y_digits_val = digit_scores = digit_train = None
        digit_problem = checks.crashed(_e)
    return X_digits_val, digit_problem, digit_scores, digit_train, y_digits_val


@app.cell
def _(mo):
    p7_threshold = mo.ui.slider(-1.5, 1.5, step=0.05, value=0.0, label="flag as a 3 when f(x) is above", show_value=True)
    return (p7_threshold,)


@app.cell
def _(checks, digit_problem, digit_scores, mo, np, p7_threshold, precision_recall, tools, viz, y_digits_val):
    if digit_problem is not None:
        _out = digit_problem
    else:
        try:
            _pred = np.where(np.asarray(digit_scores, dtype=float) > p7_threshold.value, 1.0, -1.0)
            _never = -np.ones(len(y_digits_val))
            _p, _r = precision_recall(y_digits_val, _pred)
            _p0, _r0 = precision_recall(y_digits_val, _never)
            _out = mo.vstack(
                [
                    mo.md(
                        f"""
                        | Classifier on the {len(y_digits_val)} held-out images | Accuracy | Precision | Recall |
                        |---|---|---|---|
                        | always answer −1 | {tools.accuracy(_never, y_digits_val):.1%} | {_p0:.1%} | {_r0:.1%} |
                        | your kernel SVM, threshold {p7_threshold.value:+.2f} | {tools.accuracy(_pred, y_digits_val):.1%} | {_p:.1%} | {_r:.1%} |
                        """
                    ),
                    viz.score_hist(digit_scores, y_digits_val, p7_threshold.value),
                ]
            )
        except NotImplementedError:
            _out = checks.needs("precision_recall")
        except Exception as _e:  # noqa: BLE001
            _out = checks.crashed(_e)
    mo.vstack([p7_threshold, _out])
    return


@app.cell
def _(X_digits_val, checks, digit_problem, digit_train, mo, precision_recall, tools, y_digits_val):
    # The one library comparison in this lesson: scikit-learn's SVC solves the dual problem from Part 5.
    if digit_problem is not None:
        _out = mo.md("")
    else:
        try:
            from sklearn.svm import SVC

            _model = SVC(kernel="rbf", gamma=0.2, C=1.0).fit(*digit_train)
            _pred = _model.predict(X_digits_val)
            _p, _r = precision_recall(y_digits_val, _pred)
            _out = mo.md(
                f"**Compare with the library.** `sklearn.svm.SVC(kernel='rbf', gamma=0.2, C=1)` on the same split, at threshold 0: "
                f"accuracy {tools.accuracy(_pred, y_digits_val):.1%}, precision {_p:.1%}, recall {_r:.1%}, "
                f"using {len(_model.support_)} support vectors out of {len(digit_train[1]):,} training rows."
            )
        except NotImplementedError:
            _out = mo.md("")
        except Exception as _e:  # noqa: BLE001
            _out = checks.crashed(_e)
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### The wall

    That worked on 1,797 small images. The kernel matrix has one entry for every *pair* of training rows: $n^2$ numbers at 8 bytes each. Slide $n$ up to the size of the full MNIST training set.
    """)
    return


@app.cell
def _(mo):
    p7_n = mo.ui.slider(steps=[250, 500, 1000, 1797, 5000, 10000, 20000, 60000], value=1797, label="n (training rows)", show_value=True)
    return (p7_n,)


@app.cell
def _(mo, p7_n, viz):
    mo.vstack([p7_n, viz.kernel_memory(int(p7_n.value))])
    return


@app.cell
def _(X_digits, checks, mo, rbf_kernel, time):
    try:
        _rows = []
        for _n in (250, 500, 1000, 1797):
            _start = time.perf_counter()
            _K = rbf_kernel(X_digits[:_n], X_digits[:_n], 0.2)
            _ms = (time.perf_counter() - _start) * 1000
            _rows.append(f"| {_n:,} | {_K.nbytes / 1e6:.1f} MB | {_ms:.1f} ms |")
        _scale = (60000 / 1797) ** 2
        _out = mo.md(
            "Measured just now with your `rbf_kernel` on the digits:\n\n"
            "| n | size of K | time to build K |\n|---|---|---|\n"
            + "\n".join(_rows)
            + f"\n| 60,000 | {60000**2 * 8 / 1e9:.1f} GB | about {_ms * _scale / 1000:.0f} s, if it fit in memory |\n\n"
            f"The last row is the 1,797 row scaled by (60,000 / 1,797)² ≈ {_scale:,.0f}. Doubling the data quadruples both columns."
        )
    except NotImplementedError:
        _out = checks.needs("rbf_kernel")
    except Exception as _e:  # noqa: BLE001
        _out = checks.crashed(_e)
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Done, and three walls still standing

    You built a linear SVM from its loss and gradient, saw why a wide margin beats a merely correct boundary, and replaced dot products with a kernel to draw curved boundaries without designing features.

    Three things this model cannot do, and they are where Exercise 3 starts:

    1. **It doesn't scale.** The kernel matrix for 60,000 images is about 29 GB, before a single training step.
    2. **Its features are fixed.** The kernel is a feature map chosen by hand. You picked $\gamma$, and the features never adapt to the data. Exercise 3 *learns* the features.
    3. **It gives a side and a distance, not a probability.** A score of 0.7 doesn't mean "70% sure". Exercise 3 opens by turning scores into probabilities.

    Some things to ask Claude about:

    - Why is the closest point at distance exactly $1 / \lVert w \rVert$ once every margin is at least 1?
    - Which function would count as a valid kernel, and which wouldn't?
    - What do `alpha` and the support vectors look like for the digits? Which 3s does the model lean on?
    """)
    return


if __name__ == "__main__":
    app.run()
