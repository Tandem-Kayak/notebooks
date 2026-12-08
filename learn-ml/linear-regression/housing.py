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
    import data
    import linreg
    import viz
    return checks, data, linreg, mo, np, viz


@app.cell
def _(mo):
    mo.md(r"""
    # Linear regression on real data: three walls

    In `lesson.py` you fit a line to 30 made-up points. Here the same code meets 20,640 California census districts, and it breaks three times:

    1. Gradient descent blows up or crawls.
    2. The weights change wildly from one sample to the next.
    3. A fit with lower error predicts worse.

    Each wall is fixed by a piece of math. You know most of the ideas; the aim is to read and write them in notation. Every formula has a **Read it** table that maps each symbol to numpy.

    Functions marked `# TODO` are yours to write, and the check under each turns green when it's right. Ask Claude when you're stuck: it gives hints, not answers.
    """)
    return


@app.cell
def _(data, linreg, np):
    housing = data.load_housing()
    X_raw, y, names = housing.X, housing.y, housing.names
    Xb_raw = linreg.add_bias(X_raw)
    best_mse = linreg.mse(Xb_raw @ np.linalg.lstsq(Xb_raw, y, rcond=None)[0], y)
    return X_raw, Xb_raw, best_mse, housing, names, y


@app.cell
def _(X_raw, data, housing, mo):
    mo.md(
        rf"""
    ## The data

    Each row of $X$ is one district. The target $y$ is the district's median house value in \$100,000s.

    {data.describe(housing)}

    $$X \in \mathbb{{R}}^{{n \times d}}, \qquad n = {X_raw.shape[0]:,}, \quad d = {X_raw.shape[1]}$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $X \in \mathbb{{R}}^{{n \times d}}$ | $X$ is a table of real numbers with $n$ rows and $d$ columns | `X_raw.shape == (20640, 8)` |
    | $\mathbf{{x}}_i$ | row $i$: the $d$ features of district $i$ | `X_raw[i]` |
    | $x_{{ij}}$ | feature $j$ of district $i$ | `X_raw[i, j]` |
    | $y_i$ | the house value in district $i$ | `y[i]` |

    **Notation check.** Which is the whole `Population` column (`j = 4` in the table above): $x_{{ij}}$ for every district $i$ at once?

    - **A** `X_raw[4]`
    - **B** `X_raw[:, 4]`
    - **C** `X_raw[4, :]`
    """
    )
    return


@app.cell
def _(mo):
    q_col = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q_col,)


@app.cell
def _(checks, mo, q_col):
    mo.vstack(
        [
            q_col,
            checks.quiz(
                q_col.value,
                "B",
                {
                    "A": "`X_raw[4]` is row 4: all eight features of one district. The first index picks the row.",
                    "B": "The first index is the row $i$, the second is the column $j$. A colon means \"all of them\".",
                    "C": "`X_raw[4, :]` is row 4 again, written out in full. The column index comes second.",
                },
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 1 · Wall: gradient descent blows up

    Below is the gradient descent you wrote in `lesson.py`, run on this data for 300 steps. Nothing else has changed.

    **Find a learning rate that reaches the dashed line.**
    """)
    return


@app.cell
def _(mo):
    raw_lr = mo.ui.slider(-9, -4, step=0.25, value=-5, label="learning rate = 10 to the power", show_value=True)
    return (raw_lr,)


@app.cell
def _(Xb_raw, best_mse, linreg, mo, raw_lr, viz, y):
    _, _losses = linreg.fit_gd(Xb_raw, y, 10.0**raw_lr.value, 300)
    mo.vstack([raw_lr, viz.loss_curves(_losses, best_mse, f"raw features, learning rate {10.0**raw_lr.value:.1e}")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    You can't. Above about $3 \times 10^{-7}$ the loss blows up. Below it the loss falls a little and then crawls: it would need billions of steps.

    **Why.** Look at just two features, `MedInc` (values around 4) and `Population` (values around 1,400). The plot is the loss landscape over their two weights. Gradient descent starts at $(0, 0)$ and uses the largest safe step.

    Shrink `Population`'s units with the slider and watch the valley turn into a bowl.
    """)
    return


@app.cell
def _(mo):
    bowl_k = mo.ui.slider(0, 3, step=0.25, value=0, label="divide Population by 10 to the power", show_value=True)
    return (bowl_k,)


@app.cell
def _(X_raw, bowl_k, mo, np, viz, y):
    _A = np.column_stack([X_raw[:, 0], X_raw[:, 4] / 10.0**bowl_k.value])
    _A = _A - _A.mean(axis=0)
    mo.hstack(
        [
            mo.vstack(
                [
                    bowl_k,
                    mo.md(
                        "★ is the best pair of weights. The orange path is 50 steps of gradient descent.\n\n"
                        "The two lines are the axes of the bowl. It is steep along green and nearly flat along purple."
                    ),
                ]
            ),
            viz.bowl(_A, y - y.mean(), ("MedInc", "Population")),
        ],
        widths=[1, 1.5],
        align="center",
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The math.** The shape of the bowl is one small matrix:

    $$S = \frac{1}{n}X^\top X \qquad\qquad S\mathbf{v} = \lambda\mathbf{v} \qquad\qquad \kappa = \frac{\lambda_{\max}}{\lambda_{\min}}$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $S$ | a $d \times d$ matrix: entry $(j, k)$ is the average of column $j$ times column $k$ | `S = X.T @ X / n` |
    | $S\mathbf{v} = \lambda\mathbf{v}$ | $\mathbf{v}$ is an **eigenvector** of $S$ with **eigenvalue** $\lambda$ ("lambda"): $S$ only stretches $\mathbf{v}$, by the factor $\lambda$ | `lam, V = np.linalg.eigh(S)` |
    | $\lambda_{\max},\ \lambda_{\min}$ | the largest and smallest eigenvalue: how steep the bowl is along its steepest and flattest axis | `lam[-1]`, `lam[0]` (`eigh` sorts them ascending) |
    | $\kappa$ | "kappa", the **condition number**: how stretched the bowl is | `lam[-1] / lam[0]` |

    Two facts follow from the picture:

    - A step is safe only if it doesn't overshoot along the steepest axis: $\eta < 1 / \lambda_{\max}$.
    - With that step, progress along the flattest axis is about $\lambda_{\min} / \lambda_{\max}$ per step. So you need on the order of $\kappa$ steps.

    📺 **Picture:** Essence of linear algebra, Ch 14 *Eigenvectors and eigenvalues*
    """)
    return


@app.cell
def _(np):
    # TODO (Part 1): κ for the matrix S = X.T @ X / n. Use np.linalg.eigvalsh(S), which returns the eigenvalues sorted ascending.
    def condition_number(X: np.ndarray) -> float:
        """Return λ_max / λ_min of X.T @ X / n."""
        raise NotImplementedError

    return (condition_number,)


@app.cell
def _(checks, condition_number):
    checks.check_condition_number(condition_number)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Notation check.** Which line tests $S\mathbf{v} = \lambda\mathbf{v}$?

    - **A** `np.allclose(S @ v, lam * v)`
    - **B** `np.allclose(S * v, lam)`
    - **C** `np.allclose(S @ lam, v)`
    """)
    return


@app.cell
def _(mo):
    q_eig = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q_eig,)


@app.cell
def _(checks, mo, q_eig):
    mo.vstack(
        [
            q_eig,
            checks.quiz(
                q_eig.value,
                "A",
                {
                    "A": "Matrix times vector on the left, number times vector on the right. Both sides are vectors.",
                    "B": "`S * v` is elementwise. Writing a matrix next to a vector means the matrix product, `S @ v`.",
                    "C": "$\\lambda$ is a single number and $\\mathbf{v}$ is the vector, so `S @ lam` isn't a matrix product at all.",
                },
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The fix.** Put every feature in the same units: subtract the column's mean, divide by its standard deviation.

    $$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j} \qquad\text{where}\qquad \mu_j = \frac{1}{n}\sum_{i=1}^{n} x_{ij}, \qquad \sigma_j = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_{ij} - \mu_j)^2}$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\mu_j$ | "mu j": the mean of column $j$ | `X.mean(axis=0)[j]` |
    | $\sigma_j$ | "sigma j": the standard deviation of column $j$ | `X.std(axis=0)[j]` |
    | $\sigma_j^2$ | the variance of column $j$ | `X.var(axis=0)[j]` |
    | $z_{ij}$ | the standardized value: how many standard deviations $x_{ij}$ is from its column's mean | `Z[i, j]` |

    The subscript $j$ with a sum over $i$ means "one number per column": that is what `axis=0` does.
    """)
    return


@app.cell
def _(np):
    # TODO (Part 1): standardize every column of X. Broadcasting does the per-column arithmetic for you.
    def standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (Z, mu, sigma): the standardized matrix, the column means and the column standard deviations."""
        raise NotImplementedError

    return (standardize,)


@app.cell
def _(checks, standardize):
    checks.check_standardize(standardize)
    return


@app.cell
def _(mo):
    std_lr = mo.ui.slider(0.02, 0.6, step=0.02, value=0.1, label="learning rate", show_value=True)
    return (std_lr,)


@app.cell
def _(X_raw, Xb_raw, best_mse, condition_number, linreg, mo, standardize, std_lr, viz, y):
    try:
        _Zb = linreg.add_bias(standardize(X_raw)[0])
        _, _losses = linreg.fit_gd(_Zb, y, std_lr.value, 300)
        _out = mo.vstack(
            [
                mo.md(
                    f"Condition number with raw features: **{condition_number(Xb_raw):,.0f}**. "
                    f"After `standardize`: **{condition_number(_Zb):,.1f}**.\n\n"
                    "Same data, same model, same gradient descent. Where does it blow up now, and does that match $1/\\lambda_{\\max}$?"
                ),
                std_lr,
                viz.loss_curves(_losses, best_mse, f"standardized features, learning rate {std_lr.value:.2f}"),
            ]
        )
    except NotImplementedError:
        _out = mo.callout(mo.md("Write `condition_number` and `standardize` above to rerun gradient descent on standardized features."), kind="neutral")
    except Exception as _e:  # noqa: BLE001
        _out = mo.callout(mo.md(f"Your code raised `{type(_e).__name__}: {_e}`"), kind="danger")
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Part 2 · Wall: weights you can't trust

    From here on the features are standardized, and $y$ has its mean subtracted so no intercept is needed.

    A second survey also measured income. Add it as a ninth feature, `MedInc2`: the same quantity with a little measurement noise. More data can't hurt, can it?

    Each dot is the weight from one random sample of 2,000 districts, fit with the one-step solution from `lesson.py`. Make the two income columns more alike and watch their weights (red).

    (`AveOccup` is already unsteady for a different reason: a few districts have extreme values, and its weight depends on whether the sample includes them. Leave it aside here.)
    """)
    return


@app.cell
def _(mo):
    twin_noise = mo.ui.slider(-2.5, -0.5, step=0.25, value=-0.5, label="noise in MedInc2 = 10 to the power", show_value=True)
    return (twin_noise,)


@app.cell
def _(data, housing, linreg, mo, names, np, twin_noise, viz, y):
    _Zt = data.add_twin(housing.Z, 10.0**twin_noise.value)
    _W = data.resampled_weights(_Zt, y, linreg.fit_normal)
    _lam = np.linalg.eigvalsh(_Zt.T @ _Zt / len(_Zt))
    _sum = _W[:, 0] + _W[:, 8]
    mo.vstack(
        [
            twin_noise,
            viz.weight_spread(
                [*names, "MedInc2"],
                _W,
                highlight=(0, 8),
                title=f"MedInc {_W[:, 0].mean():+.2f} ± {_W[:, 0].std():.2f}     MedInc2 {_W[:, 8].mean():+.2f} ± {_W[:, 8].std():.2f}     their sum {_sum.mean():+.2f} ± {_sum.std():.2f}",
            ),
            mo.md(f"Smallest eigenvalue of $S$: **{_lam[0]:.2g}**. Condition number: **{_lam[-1] / _lam[0]:,.0f}**."),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    The predictions are fine: the *sum* of the two weights barely moves. But each weight alone is noise. Ask "how much is income worth?" and the answer depends on which 2,000 districts you drew.

    **Why.** Two nearly equal columns give $S$ an eigenvalue near 0, along the direction "`MedInc` minus `MedInc2`". Solving $S\mathbf{w} = \frac{1}{n}X^\top\mathbf{y}$ divides by the eigenvalues, so anything along that direction, including sampling noise, is multiplied by $1/\lambda_{\min}$.

    The statistics name for what the plot shows:

    $$\operatorname{Var}(\hat{w}_j) \qquad\qquad \operatorname{sd}(\hat{w}_j) = \sqrt{\operatorname{Var}(\hat{w}_j)}$$

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\hat{\mathbf{w}}$ | "w hat": the weights estimated from one sample. A hat means "estimated from data" | one row of `W` |
    | $\operatorname{Var}(\hat{w}_j)$ | the variance of weight $j$: how much it moves from sample to sample | `W[:, j].var()` |
    | $\operatorname{sd}(\hat{w}_j)$ | its standard deviation, the ± in the plot title | `W[:, j].std()` |

    **The fix: ridge.** Add a penalty on large weights to the loss. The one-step solution changes in one place:

    $$L(\mathbf{w}) = \frac{1}{n}\lVert X\mathbf{w} - \mathbf{y}\rVert^2 + \alpha\lVert\mathbf{w}\rVert^2 \qquad\Longrightarrow\qquad \left(S + \alpha I\right)\mathbf{w} = \frac{1}{n}X^\top\mathbf{y}$$

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\lVert\mathbf{r}\rVert^2$ | the squared length of a vector: the sum of its squared entries | `r @ r` |
    | $\frac{1}{n}\lVert X\mathbf{w} - \mathbf{y}\rVert^2$ | the MSE, written with a norm | `((X @ w - y) ** 2).mean()` |
    | $\alpha$ | "alpha": how strong the penalty is. You choose it | `alpha` |
    | $I$ | the identity matrix: ones on the diagonal, zeros elsewhere | `np.eye(d)` |

    Adding $\alpha I$ adds $\alpha$ to every eigenvalue of $S$. Nothing divides by nearly 0 any more.
    """)
    return


@app.cell
def _(np):
    # TODO (Part 2): solve (S + alpha·I) w = X.T @ y / n, with S = X.T @ X / n.
    def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
        """Return the ridge weights."""
        raise NotImplementedError

    return (fit_ridge,)


@app.cell
def _(checks, fit_ridge):
    checks.check_fit_ridge(fit_ridge)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Notation check.** Which line computes the ridge loss $\frac{1}{n}\lVert X\mathbf{w} - \mathbf{y}\rVert^2 + \alpha\lVert\mathbf{w}\rVert^2$?

    - **A** `np.linalg.norm(X @ w - y) / n + alpha * np.linalg.norm(w)`
    - **B** `((X @ w - y) ** 2).mean() + alpha * w.sum() ** 2`
    - **C** `((X @ w - y) ** 2).mean() + alpha * (w @ w)`
    """)
    return


@app.cell
def _(mo):
    q_ridge = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q_ridge,)


@app.cell
def _(checks, mo, q_ridge):
    mo.vstack(
        [
            q_ridge,
            checks.quiz(
                q_ridge.value,
                "C",
                {
                    "A": "`np.linalg.norm` is the length. Both norms in the formula are squared.",
                    "B": "`w.sum() ** 2` squares the sum. The squared norm is the sum of the squares.",
                    "C": "Mean of the squared gaps, plus alpha times the sum of the squared weights.",
                },
            ),
        ]
    )
    return


@app.cell
def _(mo):
    ridge_alpha = mo.ui.slider(-5, 0, step=0.25, value=-5, label="α = 10 to the power", show_value=True)
    ridge_noise = mo.ui.slider(-2.5, -0.5, step=0.25, value=-2, label="noise in MedInc2 = 10 to the power", show_value=True)
    return ridge_alpha, ridge_noise


@app.cell
def _(data, fit_ridge, housing, mo, names, ridge_alpha, ridge_noise, viz, y):
    try:
        _Zt = data.add_twin(housing.Z, 10.0**ridge_noise.value)
        _W = data.resampled_weights(_Zt, y, lambda A, b: fit_ridge(A, b, 10.0**ridge_alpha.value))
        _out = viz.weight_spread(
            [*names, "MedInc2"],
            _W,
            highlight=(0, 8),
            title=f"α = {10.0**ridge_alpha.value:.1e}     MedInc {_W[:, 0].mean():+.2f} ± {_W[:, 0].std():.2f}     MedInc2 {_W[:, 8].mean():+.2f} ± {_W[:, 8].std():.2f}",
        )
    except NotImplementedError:
        _out = mo.callout(mo.md("Write `fit_ridge` above to see what the penalty does to the weights."), kind="neutral")
    except Exception as _e:  # noqa: BLE001
        _out = mo.callout(mo.md(f"`fit_ridge` raised `{type(_e).__name__}: {_e}`"), kind="danger")
    mo.vstack(
        [
            mo.md("Your `fit_ridge` on the same experiment. Raise α until the two income weights settle. What do they settle to, and why is that the sensible answer for two copies of one measurement?"),
            mo.hstack([ridge_alpha, ridge_noise], justify="start", gap=2),
            _out,
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    The real data has a milder case of the same thing. `Latitude` and `Longitude` have correlation −0.92, because California runs diagonally. Their two large negative weights partly cancel, and each one alone means little.

    ---
    ## Part 3 · Wall: a better fit that predicts worse

    One feature now: income. Take 30 districts and fit a polynomial instead of a line. A higher degree always fits those 30 points better.

    Raise the degree and watch both errors. **Train** is the MSE on the 30 districts used for the fit. **Test** is the MSE on 5,000 other districts.
    """)
    return


@app.cell
def _(mo):
    wall_degree = mo.ui.slider(1, 12, step=1, value=1, label="polynomial degree", show_value=True)
    return (wall_degree,)


@app.cell
def _(data, housing):
    poly = data.poly_setup(housing)
    poly_degrees = list(range(1, 13))
    poly_errors = [data.poly_fit_errors(poly, _k)[1:] for _k in poly_degrees]
    return poly, poly_degrees, poly_errors


@app.cell
def _(data, mo, np, poly, poly_degrees, poly_errors, viz, wall_degree):
    _coef, _train, _test = data.poly_fit_errors(poly, wall_degree.value)
    _xs = np.linspace(-1, 1, 300)
    mo.vstack(
        [
            wall_degree,
            mo.hstack(
                [
                    viz.poly_fit(poly.x_train, poly.y_train, _xs, data.poly_eval(_coef, _xs), _train, _test, wall_degree.value),
                    viz.train_test_curve(poly_degrees, [e[0] for e in poly_errors], [e[1] for e in poly_errors], wall_degree.value),
                ],
                widths=[1.1, 1],
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    The training error only ever goes down. The test error ends up thousands of times worse than the straight line's. (The test districts all have incomes inside the training range, so this is not the curve running off the edge.)

    **The math.** Write down where the data comes from:

    $$y_i = \mathbf{x}_i\cdot\mathbf{w} + \varepsilon_i \qquad\qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2)$$

    **Read it**

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\varepsilon_i$ | "epsilon i": the **noise** in district $i$, the part of $y_i$ that no feature explains | |
    | $\sim$ | "is drawn from" | |
    | $\mathcal{N}(0, \sigma^2)$ | the normal (Gaussian) distribution with mean 0 and variance $\sigma^2$ | `rng.normal(0, sigma)` |

    Under that model, the probability of seeing exactly this data, as a function of $\mathbf{w}$, is the **likelihood**. Its log is

    $$\log p(\mathbf{y} \mid X, \mathbf{w}) = -\frac{1}{2\sigma^2}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \text{const}$$

    | Symbol | Say it | numpy |
    |---|---|---|
    | $p(\mathbf{y} \mid X, \mathbf{w})$ | the probability of these targets **given** these features and weights. The bar reads "given" | |
    | $\text{const}$ | terms that don't depend on $\mathbf{w}$ | |

    So squared error is not an arbitrary choice: with Gaussian noise, the most likely weights are the ones with the smallest squared error.

    A degree-12 curve has enough freedom to fit the $\varepsilon_i$ of these 30 districts. A new sample has different noise, so that part of the fit is worth nothing there. The training error can't show this, because it is measured on the same noise. What you care about is the error on a fresh draw:

    $$\mathbb{E}\left[(\hat{y} - y)^2\right] \approx \frac{1}{n_{\text{test}}}\sum_{i \in \text{test}}(\hat{y}_i - y_i)^2$$

    | Symbol | Say it | numpy |
    |---|---|---|
    | $\mathbb{E}[\,\cdot\,]$ | the **expected value**: the average over all the data you could have drawn | |
    | $i \in \text{test}$ | "for $i$ in the test set" | `for i in test_idx` |
    | the right-hand side | the estimate you can compute: the mean over rows the fit never saw | `((y_hat[test_idx] - y[test_idx]) ** 2).mean()` |

    **Notation check.** Choosing $\mathbf{w}$ to maximize $\log p(\mathbf{y} \mid X, \mathbf{w})$ is the same as choosing it to

    - **A** maximize $\sum_i (y_i - \hat{y}_i)^2$
    - **B** minimize $\sum_i (y_i - \hat{y}_i)^2$
    - **C** minimize $\sigma^2$
    """)
    return


@app.cell
def _(mo):
    q_lik = mo.ui.radio(options=["A", "B", "C"], inline=True, label="Your answer")
    return (q_lik,)


@app.cell
def _(checks, mo, q_lik):
    mo.vstack(
        [
            q_lik,
            checks.quiz(
                q_lik.value,
                "B",
                {
                    "A": "Mind the minus sign in front of the sum: making the log-likelihood large means making the sum small.",
                    "B": "The sum enters with a minus sign, so the largest log-likelihood is the smallest sum of squares.",
                    "C": "$\\sigma^2$ is a property of the noise, not something $\\mathbf{w}$ controls. Here it only scales the sum.",
                },
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The measuring tool.** Hold back part of the data before fitting.
    """)
    return


@app.cell
def _(np):
    # TODO (Part 3): shuffle the indices 0..n-1 with np.random.default_rng(seed), then cut.
    # The test set gets round(n * test_fraction) of them; the training set gets the rest.
    def train_test_split(n: int, test_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (train_idx, test_idx): two arrays of row indices with no overlap."""
        raise NotImplementedError

    return (train_test_split,)


@app.cell
def _(checks, train_test_split):
    checks.check_split(train_test_split)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The model you just watched fail**, in notation. A polynomial is still linear regression: the features are powers of $x$.

    $$\hat{y}_i = \sum_{k=0}^{p} w_k\,x_i^{\,k} = w_0 + w_1 x_i + w_2 x_i^2 + \dots + w_p x_i^p$$

    | Symbol | Say it | numpy |
    |---|---|---|
    | $p$ | the degree | `degree` |
    | $x_i^{\,k}$ | $x_i$ to the power $k$. Here the superscript is a power; the subscript is still the row | `x[i] ** k` |
    | $\sum_{k=0}^{p}$ | add up for $k$ from 0 to $p$ inclusive: $p + 1$ terms | `for k in range(p + 1)` |
    """)
    return


@app.cell
def _(np):
    # TODO (Part 3): the matrix whose column k is x ** k, for k = 0..degree. Shape (len(x), degree + 1).
    def poly_features(x: np.ndarray, degree: int) -> np.ndarray:
        """Return the matrix of powers of x."""
        raise NotImplementedError

    return (poly_features,)


@app.cell
def _(checks, poly_features):
    checks.check_poly_features(poly_features)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The fix** is the one from Part 2. Wild curves need huge weights, and ridge charges for them. This runs your `poly_features` and `fit_ridge` on the same 30 districts.

    Start at degree 12 with almost no penalty, then raise α.
    """)
    return


@app.cell
def _(mo):
    fix_degree = mo.ui.slider(1, 12, step=1, value=12, label="polynomial degree", show_value=True)
    fix_alpha = mo.ui.slider(-12, 0, step=0.5, value=-12, label="α = 10 to the power", show_value=True)
    return fix_alpha, fix_degree


@app.cell
def _(fit_ridge, fix_alpha, fix_degree, mo, np, poly, poly_features, viz):
    def _errors(alpha: float) -> tuple[np.ndarray, float, float]:
        w = fit_ridge(poly_features(poly.x_train, fix_degree.value), poly.y_train, alpha)
        train = ((poly_features(poly.x_train, fix_degree.value) @ w - poly.y_train) ** 2).mean()
        test = ((poly_features(poly.x_test, fix_degree.value) @ w - poly.y_test) ** 2).mean()
        return w, float(train), float(test)

    try:
        _alphas = 10.0 ** np.arange(-12, 0.5, 0.5)
        _curve = [_errors(_a)[1:] for _a in _alphas]
        _w, _train, _test = _errors(10.0**fix_alpha.value)
        _xs = np.linspace(-1, 1, 300)
        _out = mo.hstack(
            [
                viz.poly_fit(poly.x_train, poly.y_train, _xs, poly_features(_xs, fix_degree.value) @ _w, _train, _test, fix_degree.value),
                viz.train_test_curve(_alphas, [e[0] for e in _curve], [e[1] for e in _curve], 10.0**fix_alpha.value, xlabel="α (log scale)", logx=True),
            ],
            widths=[1.1, 1],
        )
    except NotImplementedError:
        _out = mo.callout(mo.md("Write `fit_ridge` (Part 2) and `poly_features` above to try the fix."), kind="neutral")
    except Exception as _e:  # noqa: BLE001
        _out = mo.callout(mo.md(f"Your code raised `{type(_e).__name__}: {_e}`"), kind="danger")
    mo.vstack([mo.hstack([fix_degree, fix_alpha], justify="start", gap=2), _out])
    return


@app.cell
def _(mo):
    mo.md(r"""
    Two things to notice. The penalty here also lands on $w_0$, the intercept; with α this small it makes no visible difference. And picking α by reading the test curve uses the test set to make a choice, which is a mild form of training on it. Exercise 2 adds a third split for that.

    ---
    ## Part 4 · All together

    All 8 features, with every function you wrote: split, standardize, ridge. The error is on districts the fit never saw, in dollars.
    """)
    return


@app.cell
def _(mo):
    final_alpha = mo.ui.slider(-4, 1, step=0.25, value=-2, label="α = 10 to the power", show_value=True)
    final_seed = mo.ui.slider(0, 9, step=1, value=0, label="split seed", show_value=True)
    return final_alpha, final_seed


@app.cell
def _(X_raw, final_alpha, final_seed, fit_ridge, mo, names, np, standardize, train_test_split, viz, y):
    try:
        _train, _test = train_test_split(len(y), 0.2, final_seed.value)
        _Z_train, _mu, _sigma = standardize(X_raw[_train])
        _Z_test = (X_raw[_test] - _mu) / _sigma
        _y_mean = y[_train].mean()
        _w = fit_ridge(_Z_train, y[_train] - _y_mean, 10.0**final_alpha.value)
        _rmse_train = np.sqrt(((_Z_train @ _w + _y_mean - y[_train]) ** 2).mean()) * 100_000
        _rmse_test = np.sqrt(((_Z_test @ _w + _y_mean - y[_test]) ** 2).mean()) * 100_000
        _out = mo.vstack(
            [
                mo.md(
                    f"Typical error (root of the MSE): **\\${_rmse_train:,.0f}** on the {len(_train):,} training districts, "
                    f"**\\${_rmse_test:,.0f}** on the {len(_test):,} test districts."
                ),
                viz.weights_bar(names, _w, "what the model learned"),
            ]
        )
    except NotImplementedError:
        _out = mo.callout(mo.md("This runs once `standardize`, `fit_ridge` and `train_test_split` are written."), kind="neutral")
    except Exception as _e:  # noqa: BLE001
        _out = mo.callout(mo.md(f"Your code raised `{type(_e).__name__}: {_e}`"), kind="danger")
    mo.vstack([mo.hstack([final_alpha, final_seed], justify="start", gap=2), _out])
    return


@app.cell
def _(mo):
    mo.md(r"""
    The test districts are standardized with the **training** set's $\mu$ and $\sigma$. The fit must not see the test data, not even through a mean.

    Change the split seed: the test error moves by a few hundred dollars. It is an estimate too, with its own variance.

    ---
    ## Done

    You can now read and write: $S = \frac{1}{n}X^\top X$ and its eigenvalues, the condition number, standardization, the ridge solution, the Gaussian noise model, and a test-set estimate of $\mathbb{E}[(\hat{y} - y)^2]$.

    **The next wall.** A house price is a number. Suppose the target is a category instead: is this district above or below the state median? Fitting least squares to labels of +1 and −1 fails in a specific way, and Exercise 2 (`svm`) starts there.
    """)
    return


if __name__ == "__main__":
    app.run()
