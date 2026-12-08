"""Reusable diagrams for Learn ML notebooks.

Each function takes plain numbers and returns a figure. Pair it with marimo
sliders to make it interactive: the notebook redraws when a slider moves.
2D diagrams use matplotlib; 3D diagrams use plotly so they can be rotated.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from matplotlib.axes import Axes
from matplotlib.figure import Figure

GREEN = "#43A047"  # first basis vector / first column
PURPLE = "#8E24AA"  # second basis vector / second column
BLUE = "#1E88E5"  # data / targets
ORANGE = "#FB8C00"  # results and predictions
RED = "#E53935"  # residuals / errors
GRAY = "#B0B0B0"

ArrayLike = Sequence[float] | np.ndarray


# ---------- shared helpers ----------


def _arrow(
    ax: Axes,
    start: ArrayLike,
    end: ArrayLike,
    color: str,
    label: str | None = None,
    lw: float = 2.5,
    alpha: float = 1.0,
) -> None:
    """Draw an arrow from start to end, with an optional label at the tip."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    if np.linalg.norm(end - start) < 1e-9:
        return
    ax.annotate(
        "",
        xy=tuple(end),
        xytext=tuple(start),
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw, "mutation_scale": 18, "alpha": alpha},
    )
    if label:
        ax.text(end[0], end[1], f" {label}", color=color, fontsize=12, fontweight="bold", alpha=alpha)


def _plane(ax: Axes, lim: float) -> None:
    """Set up square axes through the origin."""
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.grid(True, color="#EEEEEE")


def _fmt(v: ArrayLike) -> str:
    """Format a short vector as (a, b, ...)."""
    return "(" + ", ".join(f"{float(c):.2f}" for c in np.ravel(v)) + ")"


def best_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares weights, used as the reference point in diagrams."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def loss_surface(X: np.ndarray, y: np.ndarray, w0s: np.ndarray, w1s: np.ndarray) -> np.ndarray:
    """Mean squared error for every (intercept, slope) pair on a grid."""
    W0, W1 = np.meshgrid(w0s, w1s)
    preds = X[:, 0, None, None] * W0 + X[:, 1, None, None] * W1
    return ((preds - y[:, None, None]) ** 2).mean(axis=0)


# ---------- Part 1: vectors and span ----------


def linear_combination(v: ArrayLike, w: ArrayLike, a: float, b: float, lim: float = 5) -> Figure:
    """Show a·v + b·w built tip-to-tail, and the span of v and w."""
    v, w = np.asarray(v, float), np.asarray(w, float)
    fig = Figure(figsize=(5, 5))
    ax = fig.add_subplot()
    _plane(ax, lim)

    independent = abs(v[0] * w[1] - v[1] * w[0]) > 1e-9
    if independent:
        ax.set_facecolor("#FFF8E1")
        span_note = "span of v, w: the whole plane"
    else:
        d = v / np.linalg.norm(v)
        ax.plot(*np.outer([-3 * lim, 3 * lim], d).T, color=ORANGE, lw=6, alpha=0.2)
        span_note = "span of v, w: just a line"

    _arrow(ax, (0, 0), v, GREEN, "v", lw=1.5, alpha=0.5)
    _arrow(ax, (0, 0), w, PURPLE, "w", lw=1.5, alpha=0.5)
    _arrow(ax, (0, 0), a * v, GREEN, "a·v")
    _arrow(ax, a * v, a * v + b * w, PURPLE, "b·w")
    _arrow(ax, (0, 0), a * v + b * w, ORANGE)
    ax.set_title(f"a·v + b·w = {_fmt(a * v + b * w)}\n{span_note}", fontsize=11)
    return fig


# ---------- Part 2: matrices as transformations ----------


def transform_grid(A: np.ndarray, x: ArrayLike, lim: float = 5) -> Figure:
    """Show how the 2×2 matrix A moves the grid, the basis vectors, and the vector x."""
    A, x = np.asarray(A, float), np.asarray(x, float)
    fig = Figure(figsize=(5.5, 5.5))
    ax = fig.add_subplot()
    _plane(ax, lim)

    t = np.linspace(-4 * lim, 4 * lim, 2)
    for k in range(-4 * int(lim), 4 * int(lim) + 1):
        for line in (np.stack([t, np.full_like(t, k)]), np.stack([np.full_like(t, k), t])):
            ax.plot(*(A @ line), color=BLUE, lw=0.7, alpha=0.35)

    square = A @ np.array([[0, 1, 1, 0], [0, 0, 1, 1]])
    ax.fill(*square, color=ORANGE, alpha=0.15)

    _arrow(ax, (0, 0), A[:, 0], GREEN, "î")
    _arrow(ax, (0, 0), A[:, 1], PURPLE, "ĵ")
    _arrow(ax, (0, 0), x, "black", "x", lw=1.5, alpha=0.4)
    _arrow(ax, (0, 0), A @ x, ORANGE, "A·x")
    ax.set_title(f"A·x = {x[0]:.1f}·(green) + {x[1]:.1f}·(purple) = {_fmt(A @ x)}", fontsize=11)
    return fig


# ---------- Part 3: dot products ----------


def dot_projection(a: ArrayLike, b: ArrayLike, lim: float = 5) -> Figure:
    """Show a·b as (length of a's shadow on b) × (length of b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    fig = Figure(figsize=(5, 5))
    ax = fig.add_subplot()
    _plane(ax, lim)

    nb = np.linalg.norm(b)
    if nb < 1e-9:
        ax.set_title("b is zero, so a·b = 0", fontsize=11)
        _arrow(ax, (0, 0), a, ORANGE, "a")
        return fig

    d = b / nb
    shadow = a @ d
    p = shadow * d
    ax.plot(*np.outer([-3 * lim, 3 * lim], d).T, color=GREEN, lw=1, alpha=0.3)
    ax.plot(*np.stack([a, p]).T, color="black", ls="--", lw=1)
    ax.plot(*np.stack([(0, 0), p]).T, color=RED if shadow < 0 else ORANGE, lw=7, alpha=0.35)
    _arrow(ax, (0, 0), b, GREEN, "b")
    _arrow(ax, (0, 0), a, ORANGE, "a")
    sign = "negative: a points away from b" if shadow < -1e-9 else ("zero: perpendicular" if abs(shadow) < 1e-9 else "positive")
    ax.set_title(
        f"a·b = {a @ b:.2f} = (shadow {shadow:.2f}) × (|b| {nb:.2f})\n{sign}",
        fontsize=11,
    )
    return fig


# ---------- Part 4: regression as a matrix ----------


def _fit_panel(ax: Axes, x: np.ndarray, y: np.ndarray, w: ArrayLike) -> float:
    """Scatter the data, draw the line w[0] + w[1]·x with its residuals, return the MSE."""
    w = np.asarray(w, float)
    pred = w[0] + w[1] * x
    ax.vlines(x, pred, y, color=RED, lw=1.2, alpha=0.7)
    ax.scatter(x, y, color=BLUE, s=22, zorder=3)
    xs = np.linspace(x.min() - 0.3, x.max() + 0.3, 2)
    ax.plot(xs, w[0] + w[1] * xs, color=ORANGE, lw=2.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, color="#EEEEEE")
    return float(((pred - y) ** 2).mean())


def _contour_panel(ax: Axes, X: np.ndarray, y: np.ndarray, center: np.ndarray) -> None:
    """Draw the MSE landscape over (intercept, slope) around center."""
    w0s = np.linspace(center[0] - 3, center[0] + 3, 120)
    w1s = np.linspace(center[1] - 1.5, center[1] + 1.5, 120)
    L = loss_surface(X, y, w0s, w1s)
    ax.contourf(w0s, w1s, np.log10(L), levels=25, cmap="Blues_r", alpha=0.85)
    ax.contour(w0s, w1s, np.log10(L), levels=12, colors="white", linewidths=0.5, alpha=0.6)
    ax.plot(*center, marker="*", color="white", ms=16, mec="black")
    ax.set_xlim(w0s[0], w0s[-1])
    ax.set_ylim(w1s[0], w1s[-1])
    ax.set_xlabel("w[0]  (intercept)")
    ax.set_ylabel("w[1]  (slope)")


def regression_fit(X: np.ndarray, y: np.ndarray, w: ArrayLike) -> Figure:
    """Left: the line and its residuals. Right: where w sits on the loss landscape."""
    w = np.asarray(w, float)
    fig = Figure(figsize=(10.5, 4.3), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    loss = _fit_panel(ax1, X[:, 1], y, w)
    ax1.set_title(f"prediction = {w[0]:.2f} + {w[1]:.2f}·x      MSE = {loss:.3f}", fontsize=11)
    _contour_panel(ax2, X, y, best_fit(X, y))
    ax2.plot(*w, marker="o", color=ORANGE, ms=11, mec="black")
    ax2.set_title("loss landscape (darker = lower; ★ = best)", fontsize=11)
    return fig


def line_fit(x: np.ndarray, y: np.ndarray, w: ArrayLike) -> Figure:
    """Just the line, data and residuals."""
    fig = Figure(figsize=(4.5, 4.3), layout="constrained")
    ax = fig.add_subplot()
    loss = _fit_panel(ax, x, y, w)
    ax.set_title(f"best line   MSE = {loss:.3f}", fontsize=11)
    return fig


# ---------- Part 5: gradient descent ----------


def gd_path(X: np.ndarray, y: np.ndarray, history: Sequence[ArrayLike]) -> Figure:
    """Left: the path gradient descent took on the landscape. Right: loss per step."""
    H = np.array([np.asarray(h, float) for h in history])
    with np.errstate(all="ignore"):
        losses = ((H @ X.T - y) ** 2).mean(axis=1)
    diverged = not np.all(np.isfinite(losses)) or losses[-1] > losses[0] * 10

    fig = Figure(figsize=(10.5, 4.3), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    _contour_panel(ax1, X, y, best_fit(X, y))
    ax1.plot(H[:, 0], H[:, 1], color=ORANGE, lw=1.5, marker="o", ms=3, mec="none")
    ax1.plot(*H[-1], marker="o", color=ORANGE, ms=11, mec="black")
    ax1.set_title("diverged! learning rate too big" if diverged else f"after {len(H) - 1} steps: w = {_fmt(H[-1])}", fontsize=11, color=RED if diverged else "black")

    finite = np.isfinite(losses)
    ax2.semilogy(np.arange(len(losses))[finite], losses[finite], color=ORANGE, lw=2)
    ax2.axhline(((X @ best_fit(X, y) - y) ** 2).mean(), color="black", ls="--", lw=1, label="best possible")
    ax2.set_xlabel("step")
    ax2.set_ylabel("MSE (log scale)")
    ax2.legend()
    ax2.grid(True, color="#EEEEEE")
    ax2.set_title("loss per step", fontsize=11)
    return fig


# ---------- Part 6: projection onto the column space ----------


def _vec3(start: np.ndarray, end: np.ndarray, color: str, name: str, dash: str = "solid") -> list[go.BaseTraceType]:
    """A 3D arrow as a line plus a cone head."""
    d = end - start
    traces: list[go.BaseTraceType] = [
        go.Scatter3d(
            x=[start[0], end[0]], y=[start[1], end[1]], z=[start[2], end[2]],
            mode="lines", line={"color": color, "width": 7, "dash": dash}, name=name,
        )
    ]
    if np.linalg.norm(d) > 1e-6:
        traces.append(
            go.Cone(
                x=[end[0]], y=[end[1]], z=[end[2]], u=[d[0]], v=[d[1]], w=[d[2]],
                anchor="tip", sizemode="absolute", sizeref=0.35,
                colorscale=[[0, color], [1, color]], showscale=False, showlegend=False, hoverinfo="skip",
            )
        )
    return traces


def _camera_eye(c1: np.ndarray, c2: np.ndarray) -> dict[str, float]:
    """A view that looks at the plane at an angle, so neither the plane nor the residual is edge-on."""
    n = np.cross(c1, c2)
    n /= np.linalg.norm(n)
    u = c1 / np.linalg.norm(c1)
    e = 2.0 * (0.6 * n - 0.5 * u + 0.6 * np.cross(n, u))
    return {"x": float(e[0]), "y": float(e[1]), "z": float(e[2])}


def projection_3d(X: np.ndarray, y: np.ndarray) -> go.Figure:
    """For 3 data points: y, the plane of all possible predictions Xw, and the perpendicular drop."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    c1, c2 = X[:, 0], X[:, 1]
    w = best_fit(X, y)
    p = X @ w
    o = np.zeros(3)

    s = np.linspace(min(0, w[0]) - 0.5, max(0, w[0]) + 0.5, 12)
    t = np.linspace(min(0, w[1]) - 0.4, max(0, w[1]) + 0.4, 12)
    S, T = np.meshgrid(s, t)
    plane = [S * c1[i] + T * c2[i] for i in range(3)]

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=plane[0], y=plane[1], z=plane[2], opacity=0.25, showscale=False,
            colorscale=[[0, BLUE], [1, BLUE]], name="column space of X", showlegend=True, hoverinfo="skip",
        )
    )
    for tr in (
        _vec3(o, c1, GREEN, "column 1 (all ones)")
        + _vec3(o, c2, PURPLE, "column 2 (the x values)")
        + _vec3(o, y, BLUE, "y (actual)")
        + _vec3(o, p, ORANGE, "Xw (best prediction)")
        + _vec3(p, y, RED, "residual y − Xw", dash="dash")
    ):
        fig.add_trace(tr)

    r = y - p
    fig.update_layout(
        title={"text": f"residual · column 1 = {round(r @ c1, 3) + 0.0:.3f}     residual · column 2 = {round(r @ c2, 3) + 0.0:.3f}", "font": {"size": 14}},
        scene={
            "aspectmode": "data",
            "camera": {"eye": _camera_eye(c1, c2)},
            "xaxis_title": "point 1",
            "yaxis_title": "point 2",
            "zaxis_title": "point 3",
        },
        height=520,
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        legend={"orientation": "h", "x": 0, "y": -0.02},
    )
    return fig


# ---------- housing.py · Part 1: scale and the shape of the bowl ----------


def loss_curves(losses: Sequence[float], best: float, title: str) -> Figure:
    """Loss per gradient-descent step on a log axis, marking where it blows up."""
    L = np.asarray(losses, float)
    ok = np.isfinite(L) & (L < 1e12)
    diverged = not ok.all()
    fig = Figure(figsize=(7.5, 3.6), layout="constrained")
    ax = fig.add_subplot()
    ax.semilogy(np.arange(len(L))[ok], L[ok], color=RED if diverged else ORANGE, lw=2)
    ax.axhline(best, color="black", ls="--", lw=1, label=f"best possible ({best:.3f})")
    if diverged:
        ax.set_title(f"{title}\nblew up after {int(ok.sum())} steps", fontsize=11, color=RED)
    else:
        ax.set_title(f"{title}\nMSE after {len(L)} steps: {L[-1]:.3f}", fontsize=11)
    ax.set_xlabel("step")
    ax.set_ylabel("MSE (log scale)")
    ax.set_xlim(0, len(L))
    ax.legend(loc="upper right")
    ax.grid(True, color="#EEEEEE")
    return fig


def bowl(A: np.ndarray, y: np.ndarray, names: tuple[str, str], steps: int = 50) -> Figure:
    """The MSE landscape for two centered features, its eigen-axes, and a gradient-descent path.

    Gradient descent starts at w = 0 and uses the largest safe step, 0.9 / λ_max.
    """
    n = len(y)
    S = A.T @ A / n
    lam, V = np.linalg.eigh(S)
    w_star = np.linalg.solve(S, A.T @ y / n)
    lr = 0.9 / lam[-1]
    path = [np.zeros(2)]
    for _ in range(steps):
        path.append(path[-1] - lr * 2 * (S @ path[-1] - A.T @ y / n))
    P = np.array(path)

    half = 1.35 * max(np.abs(w_star).max(), 1e-12)
    g0 = np.linspace(w_star[0] - half, w_star[0] + half, 200)
    g1 = np.linspace(w_star[1] - half, w_star[1] + half, 200)
    D0, D1 = np.meshgrid(g0 - w_star[0], g1 - w_star[1])
    L = S[0, 0] * D0**2 + 2 * S[0, 1] * D0 * D1 + S[1, 1] * D1**2  # loss above its minimum

    fig = Figure(figsize=(5.6, 5.2), layout="constrained")
    ax = fig.add_subplot()
    ax.contourf(g0, g1, np.log10(L + 1e-300), levels=25, cmap="Blues_r", alpha=0.85)
    for k, color in ((1, GREEN), (0, PURPLE)):
        length = half * 0.9 * max(np.sqrt(lam[0] / lam[k]), 0.08)
        ax.plot(*np.column_stack([w_star - length * V[:, k], w_star + length * V[:, k]]), color=color, lw=2, label=f"eigenvector, λ = {lam[k]:.3g}")
    ax.plot(P[:, 0], P[:, 1], color=ORANGE, lw=1.3, marker="o", ms=3, mec="none")
    ax.plot(*P[-1], marker="o", color=ORANGE, ms=10, mec="black")
    ax.plot(*w_star, marker="*", color="white", ms=16, mec="black")
    ax.set_xlim(g0[0], g0[-1])
    ax.set_ylim(g1[0], g1[-1])
    ax.set_aspect("equal")
    ax.set_xlabel(f"weight on {names[0]}")
    ax.set_ylabel(f"weight on {names[1]}")
    ax.legend(loc="upper left", fontsize=9)
    gap0 = float((w_star) @ S @ (w_star))
    d = P[-1] - w_star
    done = 1 - float(d @ S @ d) / gap0
    ax.set_title(f"condition number λ_max / λ_min = {lam[-1] / lam[0]:,.0f}\n{steps} steps close {done:.1%} of the gap to ★", fontsize=11)
    return fig


# ---------- housing.py · Part 2: weights across resamples ----------


def weight_spread(names: Sequence[str], W: np.ndarray, highlight: Sequence[int] = (), title: str = "") -> Figure:
    """One dot per resample for each weight. W has one row per resample, one column per feature."""
    W = np.asarray(W, float)
    fig = Figure(figsize=(8.5, 3.8), layout="constrained")
    ax = fig.add_subplot()
    rng = np.random.default_rng(0)
    for j in range(W.shape[1]):
        color = RED if j in highlight else BLUE
        ax.scatter(j + rng.uniform(-0.18, 0.18, len(W)), W[:, j], s=14, color=color, alpha=0.7, lw=0)
        ax.plot([j - 0.3, j + 0.3], [W[:, j].mean()] * 2, color="black", lw=1.5)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(range(W.shape[1]))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("weight")
    ax.grid(True, axis="y", color="#EEEEEE")
    ax.set_title(title, fontsize=11)
    return fig


# ---------- housing.py · Part 3: polynomial fits ----------


def poly_fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    xs: np.ndarray,
    curve: np.ndarray,
    train_mse: float,
    test_mse: float,
    degree: int,
) -> Figure:
    """The training points and the fitted curve."""
    fig = Figure(figsize=(5.4, 4.2), layout="constrained")
    ax = fig.add_subplot()
    ax.scatter(x_train, y_train, color=BLUE, s=26, zorder=3, label=f"{len(x_train)} training districts")
    ax.plot(xs, curve, color=ORANGE, lw=2.5)
    ax.set_ylim(-1, 7)
    ax.set_xlabel("median income (scaled to −1…1)")
    ax.set_ylabel("median house value ($100k)")
    ax.grid(True, color="#EEEEEE")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"degree {degree}:  train MSE {train_mse:.3f}   test MSE {test_mse:,.3g}", fontsize=11)
    return fig


def train_test_curve(
    xs: Sequence[float],
    train: Sequence[float],
    test: Sequence[float],
    current: float,
    xlabel: str = "polynomial degree",
    logx: bool = False,
) -> Figure:
    """Train and test error against a setting (degree or α), on a log error axis."""
    fig = Figure(figsize=(5.0, 4.2), layout="constrained")
    ax = fig.add_subplot()
    ax.plot(xs, train, color=BLUE, marker="o", ms=4, lw=2, label="train")
    ax.plot(xs, test, color=RED, marker="o", ms=4, lw=2, label="test")
    ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    else:
        ax.set_xticks(list(xs))
    ax.axvline(current, color=GRAY, lw=1.2, ls="--")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("MSE (log scale)")
    ax.grid(True, color="#EEEEEE")
    ax.legend(loc="upper center")
    ax.set_title("error on data the fit has not seen", fontsize=11)
    return fig


# ---------- housing.py · Part 4: the final model ----------


def weights_bar(names: Sequence[str], w: np.ndarray, title: str = "") -> Figure:
    """Horizontal bars, one per feature weight."""
    w = np.asarray(w, float)
    fig = Figure(figsize=(6.5, 3.6), layout="constrained")
    ax = fig.add_subplot()
    ax.barh(range(len(w)), w, color=[ORANGE if v >= 0 else BLUE for v in w])
    ax.set_yticks(range(len(w)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("weight ($100k per standard deviation of the feature)")
    ax.grid(True, axis="x", color="#EEEEEE")
    ax.set_title(title, fontsize=11)
    return fig
