"""Diagrams for the SVM lesson.

Each function takes plain numbers and arrays and returns a figure. Pair it with marimo
sliders to make it interactive: the notebook redraws when a slider moves.
2D diagrams use matplotlib; the 3D diagram uses plotly so it can be rotated.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

BLUE = "#1E88E5"  # class -1
ORANGE = "#FB8C00"  # class +1
RED = "#E53935"  # mistakes
GREEN = "#43A047"  # the normal vector w
PURPLE = "#8E24AA"  # the point being measured
GRAY = "#B0B0B0"

ArrayLike = Sequence[float] | np.ndarray

_SIDES = ListedColormap(["#DCEBFA", "#FDE9CF"])  # pale blue / pale orange


# ---------- shared helpers ----------


def _arrow(ax: Axes, start: ArrayLike, end: ArrayLike, color: str, label: str | None = None, lw: float = 2.5) -> None:
    """Draw an arrow from start to end, with an optional label at the tip."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    if np.linalg.norm(end - start) < 1e-9:
        return
    ax.annotate("", xy=tuple(end), xytext=tuple(start), arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw, "mutation_scale": 18})
    if label:
        ax.text(end[0], end[1], f" {label}", color=color, fontsize=12, fontweight="bold")


def _scatter(ax: Axes, X: np.ndarray, y: np.ndarray, s: float = 26, alpha: float = 1.0) -> None:
    """Plot class -1 in blue and class +1 in orange."""
    ax.scatter(*X[y < 0].T, color=BLUE, s=s, zorder=3, alpha=alpha, label="y = −1")
    ax.scatter(*X[y > 0].T, color=ORANGE, s=s, zorder=3, alpha=alpha, label="y = +1")


def _line(ax: Axes, w: np.ndarray, b: float, offset: float = 0.0, **style: object) -> None:
    """Draw the line w·x + b = offset across the current axes."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    span = 4 * max(x1 - x0, y1 - y0)
    n2 = float(w @ w)
    if n2 < 1e-12:
        return
    foot = (offset - b) * w / n2
    along = np.array([-w[1], w[0]]) / np.sqrt(n2)
    ax.plot(*np.stack([foot - span * along, foot + span * along]).T, scalex=False, scaley=False, **style)


def _limits(X: np.ndarray, pad: float = 0.6) -> tuple[float, float, float, float]:
    """Axis limits that fit the data with some padding."""
    return X[:, 0].min() - pad, X[:, 0].max() + pad, X[:, 1].min() - pad, X[:, 1].max() + pad


def grid(X: np.ndarray, steps: int = 70, pad: float = 0.6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A grid of points covering the data. Returns (xx, yy, points) with points of shape (steps², 2)."""
    x0, x1, y0, y1 = _limits(X, pad)
    xx, yy = np.meshgrid(np.linspace(x0, x1, steps), np.linspace(y0, y1, steps))
    return xx, yy, np.column_stack([xx.ravel(), yy.ravel()])


# ---------- Parts 1 and 3: a linear boundary over data ----------


def boundary(
    X: np.ndarray,
    y: np.ndarray,
    w: ArrayLike,
    b: float,
    title: str = "",
    special: np.ndarray | None = None,
    special_label: str = "",
    margins: bool = False,
    support: np.ndarray | None = None,
    closest: bool = False,
    limits: tuple[float, float, float, float] | None = None,
    legend_loc: str = "best",
) -> Figure:
    """Data, the boundary w·x + b = 0, and red rings on the mistakes.

    special: mask of points to draw as diamonds. margins: also draw w·x + b = ±1.
    support: mask of points to circle in black. closest: draw the gap from the boundary to the nearest point.
    """
    w = np.asarray(w, float)
    fig = Figure(figsize=(6.4, 5.2), layout="constrained")
    ax = fig.add_subplot()
    x0, x1, y0, y1 = limits or _limits(X)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.grid(True, color="#EEEEEE")

    f = X @ w + b
    plain = np.ones(len(y), bool) if special is None else ~special
    _scatter(ax, X[plain], y[plain])
    if special is not None:
        ax.scatter(*X[special].T, color=ORANGE, marker="D", s=30, zorder=3, edgecolor="black", linewidth=0.6, label=special_label)
    wrong = np.sign(f) != y
    if wrong.any():
        ax.scatter(*X[wrong].T, s=130, facecolor="none", edgecolor=RED, linewidth=1.8, zorder=4, label="misclassified")
    if support is not None and support.any():
        ax.scatter(*X[support].T, s=95, facecolor="none", edgecolor="black", linewidth=1.1, zorder=4, label="support vectors")

    _line(ax, w, b, color="black", lw=2.2)
    if margins:
        _line(ax, w, b, 1.0, color=ORANGE, lw=1.2, ls="--")
        _line(ax, w, b, -1.0, color=BLUE, lw=1.2, ls="--")
    norm = np.linalg.norm(w)
    if closest and norm > 1e-9:
        dist = y * f / norm
        i = int(np.argmin(dist))
        foot = X[i] - (f[i] / norm) * (w / norm)
        ax.plot(*np.stack([X[i], foot]).T, color=PURPLE, lw=3, zorder=5)
        ax.scatter(*X[i], s=120, facecolor="none", edgecolor=PURPLE, linewidth=2, zorder=5, label="closest point")
    ax.legend(loc=legend_loc, fontsize=9, framealpha=0.9)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title(title, fontsize=11)
    return fig


# ---------- Part 2: the geometry of w·x + b = 0 ----------


def hyperplane(w: ArrayLike, b: float, point: ArrayLike, lim: float = 4.0) -> Figure:
    """The line w·x + b = 0, its normal vector w, and one point's signed distance to it."""
    w, p = np.asarray(w, float), np.asarray(point, float)
    fig = Figure(figsize=(5.6, 5.6), layout="constrained")
    ax = fig.add_subplot()
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.grid(True, color="#EEEEEE")
    norm = np.linalg.norm(w)
    if norm < 1e-9:
        ax.set_title("w is zero: there is no boundary", fontsize=11)
        return fig

    xx, yy = np.meshgrid(np.linspace(-lim, lim, 200), np.linspace(-lim, lim, 200))
    ax.contourf(xx, yy, np.sign(w[0] * xx + w[1] * yy + b), levels=[-2, 0, 2], cmap=_SIDES, alpha=0.7)
    _line(ax, w, b, color="black", lw=2.2)

    origin_foot = -b * w / norm**2  # the point of the line nearest the origin
    _arrow(ax, origin_foot, origin_foot + w, GREEN, "w")
    f = float(w @ p + b)
    foot = p - (f / norm) * (w / norm)
    ax.plot(*np.stack([p, foot]).T, color=PURPLE, lw=2.5, ls="--")
    ax.scatter(*p, color=PURPLE, s=70, zorder=5)
    ax.text(p[0] + 0.15, p[1] + 0.15, "x", color=PURPLE, fontsize=13, fontweight="bold")
    ax.set_xlabel("orange side: w·x + b > 0          blue side: w·x + b < 0", fontsize=10)
    side = "on the boundary" if abs(f) < 1e-9 else ("the side w points to" if f > 0 else "the side w points away from")
    ax.set_title(
        f"score  w·x + b = {f:.2f}      ‖w‖ = {norm:.2f}\nsigned distance = {f:.2f} / {norm:.2f} = {f / norm:.2f}   ({side})",
        fontsize=11,
    )
    return fig


# ---------- Part 3: loss curves ----------


def loss_curves(m: float) -> Figure:
    """0-1, squared and hinge loss as functions of the margin m = y·(w·x + b), with one point marked."""
    ms = np.linspace(-3, 6, 400)
    curves = [
        ("0-1 loss (count of mistakes)", (ms <= 0).astype(float), float(m <= 0), "black"),
        ("squared loss (1 − m)²", (1 - ms) ** 2, (1 - m) ** 2, BLUE),
        ("hinge loss max(0, 1 − m)", np.maximum(0, 1 - ms), max(0.0, 1 - m), ORANGE),
    ]
    fig = Figure(figsize=(7.6, 4.4), layout="constrained")
    ax = fig.add_subplot()
    for name, values, at_m, color in curves:
        ax.plot(ms, values, color=color, lw=2.4, label=f"{name} = {at_m:.2f}")
        ax.scatter([m], [min(at_m, 8.6)], color=color, s=55, zorder=4)
    ax.axvline(m, color=PURPLE, lw=1.2, ls="--")
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.axvspan(-3, 0, color=RED, alpha=0.06)
    ax.text(-2.9, 8.3, "wrong side", color=RED, fontsize=10)
    ax.set_ylim(-0.3, 9)
    ax.set_xlim(-3, 6)
    ax.set_xlabel("margin  m = y · (w·x + b)")
    ax.set_ylabel("loss charged for this point")
    ax.grid(True, color="#EEEEEE")
    ax.legend(loc="upper center", fontsize=9, title=f"at m = {m:.2f}")
    return fig


# ---------- Part 4: lifting circles into 3D ----------


def lift_3d(Z: np.ndarray, y: np.ndarray, height: float) -> go.Figure:
    """The lifted points (x₁, x₂, x₁² + x₂²) and a flat plane at the given height."""
    fig = go.Figure()
    for label, color, name in ((-1, BLUE, "y = −1"), (1, ORANGE, "y = +1")):
        pts = Z[y == label]
        fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers", marker={"size": 4, "color": color}, name=name))
    lim = float(np.abs(Z[:, :2]).max()) + 0.2
    corners = np.array([-lim, lim])
    fig.add_trace(
        go.Surface(
            x=corners,
            y=corners,
            z=np.full((2, 2), height),
            opacity=0.45,
            showscale=False,
            colorscale=[[0, GRAY], [1, GRAY]],
            name="plane",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        scene={
            "xaxis_title": "x₁",
            "yaxis_title": "x₂",
            "zaxis_title": "x₁² + x₂²",
            "camera": {"eye": {"x": 1.6, "y": -1.6, "z": 0.5}},
            "aspectmode": "cube",
        },
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        height=460,
        legend={"x": 0.02, "y": 0.98},
    )
    return fig


# ---------- Part 5: what a kernel measures ----------


def kernel_bump(X: np.ndarray, y: np.ndarray, i: int, xx: np.ndarray, yy: np.ndarray, k_grid: np.ndarray, gamma: float) -> Figure:
    """Heatmap of k(xᵢ, x) over the plane: how similar every location is to training point i."""
    fig = Figure(figsize=(6.4, 5.0), layout="constrained")
    ax = fig.add_subplot()
    mesh = ax.pcolormesh(xx, yy, np.asarray(k_grid, float).reshape(xx.shape), cmap="Purples", vmin=0, vmax=1, shading="auto")
    fig.colorbar(mesh, ax=ax, label="k(xᵢ, x)")
    _scatter(ax, X, y, s=16, alpha=0.75)
    ax.scatter(*X[i], s=170, facecolor="none", edgecolor="black", linewidth=2.2, zorder=5, label=f"xᵢ  (i = {i})")
    ax.set_aspect("equal")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title(f"similarity to point {i}:  k(xᵢ, x) = exp(−{gamma:g} · ‖xᵢ − x‖²)", fontsize=11)
    return fig


# ---------- Parts 5 and 6: curved decision regions ----------


def regions(
    X: np.ndarray,
    y: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    f_grid: np.ndarray,
    title: str = "",
    support: np.ndarray | None = None,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> Figure:
    """Decision regions from the scores f_grid on the grid (xx, yy), with the training points on top.

    support: mask of training points to circle. X_val, y_val: held-out points, drawn as crosses.
    """
    F = np.asarray(f_grid, float).reshape(xx.shape)
    fig = Figure(figsize=(6.4, 5.0), layout="constrained")
    ax = fig.add_subplot()
    ax.contourf(xx, yy, np.sign(F), levels=[-2, 0, 2], cmap=_SIDES, alpha=0.9)
    if F.min() < 0 < F.max():
        ax.contour(xx, yy, F, levels=[0], colors="black", linewidths=2)
    _scatter(ax, X, y, s=20)
    if support is not None and support.any():
        ax.scatter(*X[support].T, s=80, facecolor="none", edgecolor="black", linewidth=1.0, zorder=4, label="support vectors")
    if X_val is not None and y_val is not None:
        ax.scatter(*X_val[y_val < 0].T, color="#0D47A1", marker="x", s=28, zorder=4, label="held out, y = −1")
        ax.scatter(*X_val[y_val > 0].T, color="#BF360C", marker="x", s=28, zorder=4, label="held out, y = +1")
    ax.set_aspect("equal")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title(title, fontsize=11)
    return fig


def gamma_curve(gammas: ArrayLike, train_acc: ArrayLike, val_acc: ArrayLike, gamma_now: float) -> Figure:
    """Training and validation accuracy against the kernel width γ, with the current γ marked."""
    gammas, train_acc, val_acc = np.asarray(gammas, float), np.asarray(train_acc, float), np.asarray(val_acc, float)
    best = int(np.argmax(val_acc))
    fig = Figure(figsize=(7.6, 4.0), layout="constrained")
    ax = fig.add_subplot()
    ax.semilogx(gammas, train_acc, color=GRAY, lw=2.2, marker="o", ms=4, label="training points")
    ax.semilogx(gammas, val_acc, color=PURPLE, lw=2.4, marker="o", ms=4, label="held-out points")
    ax.axvline(gamma_now, color="black", lw=1.2, ls="--", label=f"slider: γ = {gamma_now:g}")
    ax.scatter([gammas[best]], [val_acc[best]], marker="*", s=260, color=PURPLE, edgecolor="black", zorder=5)
    ax.set_xlabel("γ  (log scale; small = wide bumps, large = narrow bumps)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(min(0.5, val_acc.min() - 0.03), 1.02)
    ax.grid(True, color="#EEEEEE")
    ax.legend(loc="lower center", fontsize=9)
    ax.set_title(f"★ best on held-out points: γ = {gammas[best]:g}  ({val_acc[best]:.1%})", fontsize=11)
    return fig


# ---------- Part 7: digits ----------


def digit_grid(images: np.ndarray, labels: np.ndarray, target: int, count: int = 20) -> Figure:
    """The first `count` digits as 8×8 images. The target digit gets an orange title."""
    fig = Figure(figsize=(8.2, 2.3), layout="constrained")
    axes = fig.subplots(2, count // 2)
    for ax, image, label in zip(axes.ravel(), images[:count], labels[:count]):
        ax.imshow(np.asarray(image).reshape(8, 8), cmap="Greys")
        hit = int(label) == target
        ax.set_title("+1" if hit else "−1", fontsize=9, color=ORANGE if hit else BLUE, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
    return fig


def score_hist(scores: ArrayLike, y: np.ndarray, threshold: float) -> Figure:
    """Histogram of the scores f(x) for each class, with the decision threshold drawn."""
    scores = np.asarray(scores, float)
    lo, hi = min(scores.min(), -2.0), max(scores.max(), 2.0)
    bins = np.linspace(lo, hi, 45)
    fig = Figure(figsize=(7.6, 3.8), layout="constrained")
    ax = fig.add_subplot()
    ax.hist(scores[y < 0], bins=bins, color=BLUE, alpha=0.75, label="y = −1  (not the digit)")
    ax.hist(scores[y > 0], bins=bins, color=ORANGE, alpha=0.8, label="y = +1  (the digit)")
    ax.axvline(threshold, color="black", lw=2)
    ax.axvspan(threshold, hi, color=ORANGE, alpha=0.08)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 20, 50, 100], labels=["0", "2", "4", "6", "8", "10", "20", "50", "100"])
    ax.text(threshold, 0.62, "  flag as +1 →", fontsize=10, transform=ax.get_xaxis_transform())
    ax.set_xlim(lo, hi)
    ax.set_xlabel("score  f(x)")
    ax.set_ylabel("held-out images (axis compressed above 10)")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
    ax.grid(True, color="#EEEEEE")
    return fig


def kernel_memory(n: int, ram_gb: float = 16.0) -> Figure:
    """Size of the n×n kernel matrix in 8-byte floats, against n, with the current n marked."""
    ns = np.logspace(2, 5, 100)
    gb = ns**2 * 8 / 1e9
    here = n**2 * 8 / 1e9
    fig = Figure(figsize=(7.6, 4.0), layout="constrained")
    ax = fig.add_subplot()
    ax.loglog(ns, gb, color=PURPLE, lw=2.4, label="n² × 8 bytes")
    ax.axhline(ram_gb, color=RED, lw=1.4, ls="--", label=f"{ram_gb:g} GB of laptop memory")
    for mark, name in ((1797, "digits\n1,797"), (60000, "MNIST\n60,000")):
        ax.axvline(mark, color=GRAY, lw=1)
        ax.text(mark * 0.93, 2e-4, name, fontsize=9, color="#555555", ha="right", va="bottom")
    ax.scatter([n], [here], s=110, color=ORANGE, edgecolor="black", zorder=5)
    ax.set_ylim(1e-4, 200)
    ax.set_xlabel("n  (training rows)")
    ax.set_ylabel("kernel matrix size (GB)")
    ax.grid(True, which="both", color="#EEEEEE")
    ax.legend(loc="upper left", fontsize=9)
    size = f"{here:.1f} GB" if here >= 1 else f"{here * 1000:.1f} MB"
    ax.set_title(f"n = {n:,}  →  {n:,}² entries  =  {size}", fontsize=11)
    return fig
