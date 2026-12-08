"""Diagrams for the deep network lesson.

Each function takes plain numbers and returns a matplotlib figure. Pair it
with marimo sliders to make it interactive: the notebook redraws when a
slider moves.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

GREEN = "#43A047"
PURPLE = "#8E24AA"
BLUE = "#1E88E5"  # class 0
ORANGE = "#FB8C00"  # class 1, results
RED = "#E53935"  # errors, the thing that fails
GRAY = "#B0B0B0"

CLASS_MAP = LinearSegmentedColormap.from_list("classes", [BLUE, "#FFFFFF", ORANGE])

Line = tuple[np.ndarray, float]  # (w, b) for the line w·x + b = 0


# ---------- shared helpers ----------


def _grid(ax: Axes) -> None:
    """Light grid behind the data."""
    ax.grid(True, color="#EEEEEE")
    ax.set_axisbelow(True)


def _draw_line(ax: Axes, w: np.ndarray, b: float, lim: float, **style: object) -> None:
    """Draw the line w·x + b = 0 across a square plot of half-width lim."""
    w = np.asarray(w, float).reshape(-1)
    if np.linalg.norm(w) < 1e-12:
        return
    along = np.array([-w[1], w[0]]) / np.linalg.norm(w)
    foot = -b * w / (w @ w)
    ends = foot + np.outer([-4 * lim, 4 * lim], along)
    ax.plot(ends[:, 0], ends[:, 1], **style)


def _decision_panel(
    ax: Axes,
    X: np.ndarray,
    y: np.ndarray,
    proba: Callable[[np.ndarray], np.ndarray],
    folds: Sequence[Line] = (),
    dashed: Line | None = None,
    lim: float = 2.6,
) -> float:
    """Shade P(class 1) over the plane, draw the 0.5 boundary and the points. Returns the accuracy on X."""
    xs = np.linspace(-lim, lim, 140)
    G = np.column_stack([a.ravel() for a in np.meshgrid(xs, xs)])
    with np.errstate(all="ignore"):
        P = np.nan_to_num(np.asarray(proba(G), float).reshape(len(xs), len(xs)), nan=0.5)
        acc = float(((np.asarray(proba(X), float).reshape(-1) > 0.5) == (y > 0.5)).mean())
    ax.contourf(xs, xs, P, levels=np.linspace(0, 1, 21), cmap=CLASS_MAP, alpha=0.75)
    if P.min() < 0.5 < P.max():
        ax.contour(xs, xs, P, levels=[0.5], colors="black", linewidths=2)
    for w, b in folds:
        _draw_line(ax, w, b, lim, color=GREEN, lw=0.9, alpha=0.7)
    if dashed is not None:
        _draw_line(ax, dashed[0], dashed[1], lim, color="white", lw=2.5, ls=(0, (4, 3)))
    ax.scatter(*X[y < 0.5].T, color="#1565C0", s=24, edgecolor="black", linewidth=0.5, zorder=3)
    ax.scatter(*X[y > 0.5].T, color="#EF6C00", s=24, edgecolor="black", linewidth=0.5, zorder=3)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return acc


def decision(
    X: np.ndarray,
    y: np.ndarray,
    proba: Callable[[np.ndarray], np.ndarray],
    title: str,
    folds: Sequence[Line] = (),
    dashed: Line | None = None,
) -> Figure:
    """Where a model says class 0 (blue) and class 1 (orange). The black curve is P = 0.5.

    proba maps an m×2 array of points to P(class 1) for each. `folds` are thin green lines,
    `dashed` is one white dashed line. The accuracy on X is added to the title.
    """
    fig = Figure(figsize=(5.2, 5.4), layout="constrained")
    ax = fig.add_subplot()
    acc = _decision_panel(ax, X, y, proba, folds, dashed)
    ax.set_title(f"{title}\naccuracy {acc:.1%}", fontsize=11)
    return fig


# ---------- Part 1: scores, sigmoid, losses ----------


def score_wall(scores: np.ndarray, y: np.ndarray) -> Figure:
    """The SVM's scores for every point, with the 0..1 band a probability would have to stay in."""
    rng = np.random.default_rng(0)
    fig = Figure(figsize=(9, 2.6), layout="constrained")
    ax = fig.add_subplot()
    ax.axvspan(0, 1, color=GREEN, alpha=0.18)
    ax.text(0.5, 1.02, "a probability\nlives here", color=GREEN, ha="center", va="bottom", fontsize=9, transform=ax.get_xaxis_transform())
    jitter = rng.uniform(-0.3, 0.3, len(y))
    for label, color in ((0, BLUE), (1, ORANGE)):
        mask = y == label
        ax.scatter(scores[mask], label + jitter[mask], color=color, s=14, alpha=0.8)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks([0, 1], ["class 0", "class 1"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel(f"SVM score w·x + b   (from {scores.min():.2f} to {scores.max():.2f})")
    _grid(ax)
    return fig


def sigmoid_and_losses(m: float) -> Figure:
    """Left: the sigmoid, with the point at score m. Right: hinge loss and log loss for a point with margin m."""
    zs = np.linspace(-5, 5, 300)
    sig = 1 / (1 + np.exp(-zs))
    p = 1 / (1 + np.exp(-m))
    hinge, logl = max(0.0, 1 - m), float(np.log1p(np.exp(-m)))

    fig = Figure(figsize=(10.5, 3.9), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    ax1.plot(zs, sig, color=ORANGE, lw=2.5)
    ax1.axhline(0.5, color=GRAY, lw=0.8, ls="--")
    ax1.plot([m, m, -5], [0, p, p], color="black", lw=0.8, ls=":")
    ax1.plot(m, p, "o", color=ORANGE, ms=11, mec="black")
    ax1.set_xlabel("score z")
    ax1.set_ylabel("σ(z)")
    ax1.set_xlim(-5, 5)
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_title(f"σ({m:.1f}) = {p:.3f}: the model says {p:.0%} for the true class", fontsize=11)
    _grid(ax1)

    ax2.plot(zs, np.maximum(0, 1 - zs), color=PURPLE, lw=2.5, label="hinge: max(0, 1 − m)   (Exercise 2)")
    ax2.plot(zs, np.log1p(np.exp(-zs)), color=ORANGE, lw=2.5, label="log loss: −log σ(m)")
    ax2.plot(m, hinge, "o", color=PURPLE, ms=10, mec="black")
    ax2.plot(m, logl, "o", color=ORANGE, ms=10, mec="black")
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_xlabel("margin m   (positive = right side of the boundary)")
    ax2.set_ylabel("loss for this one point")
    ax2.set_xlim(-5, 5)
    ax2.set_ylim(-0.1, 6)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.set_title(f"hinge {hinge:.3f}     log loss {logl:.3f}", fontsize=11)
    _grid(ax2)
    return fig


# ---------- Part 4: what a gradient costs ----------


def gradient_cost(hiddens: Sequence[int], counts: Sequence[int], nudge: Sequence[float], backprop: Sequence[float], current: int) -> Figure:
    """Seconds to get one full gradient, by nudge-and-measure and by backprop, against the number of weights."""
    fig = Figure(figsize=(8.5, 4), layout="constrained")
    ax = fig.add_subplot()
    ax.loglog(counts, nudge, color=RED, lw=2.5, marker="o", label="nudge-and-measure: 2 forward passes per weight")
    ax.loglog(counts, backprop, color=GREEN, lw=2.5, marker="o", label="backprop: 1 forward pass + 1 backward pass")
    i = list(hiddens).index(current)
    ax.plot(counts[i], nudge[i], "o", color=RED, ms=13, mec="black")
    ax.plot(counts[i], backprop[i], "o", color=GREEN, ms=13, mec="black")
    ax.set_xlabel("number of weights in the network")
    ax.set_ylabel("seconds for one gradient (log scale)")
    ax.legend(loc="center right", fontsize=9)
    ax.grid(True, which="both", color="#EEEEEE")
    ax.set_title(
        f"{current} hidden units = {counts[i]:,} weights:  nudge-and-measure {nudge[i] * 1e3:,.0f} ms,  "
        f"backprop {backprop[i] * 1e3:.2f} ms  ({nudge[i] / backprop[i]:,.0f}× faster)",
        fontsize=10.5,
    )
    return fig


# ---------- Part 5: where training starts ----------


def distinct_units(W1: np.ndarray, b1: np.ndarray) -> int:
    """How many hidden units have their own weights (columns of W1 with b1 that differ from the others)."""
    return len(np.unique(np.round(np.vstack([W1, b1]), 6), axis=1).T)


def symmetry(X: np.ndarray, y: np.ndarray, proba: Callable[[np.ndarray], np.ndarray], W1: np.ndarray, b1: np.ndarray, title: str) -> Figure:
    """Left: the trained network's decision. Right: each hidden unit's weight vector (a column of W1) as an arrow."""
    fig = Figure(figsize=(10.5, 5), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    acc = _decision_panel(ax1, X, y, proba)
    ax1.set_title(f"{title}\naccuracy {acc:.1%}", fontsize=11)

    count = distinct_units(W1, b1)
    lim = max(1.0, float(np.abs(W1).max()) * 1.15)
    for j in range(W1.shape[1]):
        ax2.annotate("", xy=tuple(W1[:, j]), xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "color": GREEN, "lw": 1.8, "alpha": 0.75})
    ax2.plot(0, 0, "o", color="black", ms=4)
    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_aspect("equal")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_xlabel("W1[0, j]")
    ax2.set_ylabel("W1[1, j]")
    _grid(ax2)
    units = W1.shape[1]
    note = "all on top of each other" if count == 1 and units > 1 else "each unit does its own job"
    if not np.any(W1):
        note = "none has moved from zero"
    ax2.set_title(f"after training: {units} hidden units, {count} distinct\n({note})", fontsize=11, color=RED if count < units else "black")
    return fig


# ---------- Part 6: ten classes ----------


def softmax_bars(z: np.ndarray, true_class: int) -> Figure:
    """Ten scores turned into "probabilities" two ways: a sigmoid per class, and softmax across classes."""
    z = np.asarray(z, float)
    sig = 1 / (1 + np.exp(-z))
    soft = np.exp(z - z.max())
    soft /= soft.sum()
    classes = np.arange(len(z))
    colors = [ORANGE if k == true_class else GRAY for k in classes]

    fig = Figure(figsize=(10.5, 3.8), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, sharey=True)
    ax1.bar(classes, sig, color=colors)
    ax1.set_title(f"a sigmoid per class: they add up to {sig.sum():.2f}", fontsize=11, color=RED)
    ax2.bar(classes, soft, color=colors)
    ax2.set_title(
        f"softmax: they add up to {soft.sum():.2f}     loss = −log({soft[true_class]:.3f}) = {-np.log(soft[true_class]):.2f}",
        fontsize=11,
    )
    for ax in (ax1, ax2):
        ax.set_xticks(classes)
        ax.set_xlabel(f"class k   (true class {true_class} in orange)")
        ax.set_ylim(0, 1.05)
        _grid(ax)
    ax1.set_ylabel("“probability”")
    return fig


# ---------- Part 7: minibatches ----------


def loss_curves(curves: dict[str, Sequence[float]], title: str, chance: float | None = None) -> Figure:
    """Training loss per pass over the data (epoch) for each named run. With several runs, the first is drawn in red."""
    fig = Figure(figsize=(8.5, 4), layout="constrained")
    ax = fig.add_subplot()
    colors = (GREEN,) if len(curves) == 1 else (RED, GREEN, BLUE, PURPLE)
    for (name, losses), color in zip(curves.items(), colors, strict=False):
        losses = np.asarray(losses, float)
        ok = np.isfinite(losses)
        ax.plot(np.arange(len(losses))[ok], losses[ok], color=color, lw=2.5, marker="o", ms=3.5, label=name)
    if chance is not None:
        ax.axhline(chance, color="black", ls="--", lw=1, label=f"guessing: {chance:.2f}")
    ax.set_xlabel("passes over the training data (epochs)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("training loss")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9)
    _grid(ax)
    ax.set_title(title, fontsize=11)
    return fig


def gradient_spread(points: np.ndarray, full: float, batch_size: int, sizes: Sequence[int], noise: Sequence[float], lim: float) -> Figure:
    """Left: many minibatch gradients, seen along two fixed directions, around the full gradient (★).

    Right: their mean squared distance from the full gradient for every batch size, with a 1/B guide line.
    """
    fig = Figure(figsize=(10.5, 4.4), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    ax1.scatter(points[:, 0], points[:, 1], color=BLUE, s=14, alpha=0.6, label=f"{len(points)} minibatch gradients")
    ax1.plot(full, 0, marker="*", color=ORANGE, ms=20, mec="black", ls="none", label="full-batch gradient")
    ax1.plot(0, 0, "+", color="black", ms=10)
    ax1.set_xlim(full - lim, full + lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_aspect("equal")
    ax1.set_xlabel("along the full gradient")
    ax1.set_ylabel("along the noisiest other direction")
    ax1.legend(loc="lower right", fontsize=9)
    _grid(ax1)
    ax1.set_title(f"batch size {batch_size}: each dot is one batch's estimate", fontsize=11)

    sizes_arr, noise_arr = np.asarray(sizes, float), np.asarray(noise, float)
    positive = noise_arr > 1e-12  # at B = n every batch is the whole set, so the noise is exactly zero
    ax2.loglog(sizes_arr[positive], noise_arr[positive], color=BLUE, lw=2, marker="o", label="measured")
    ax2.loglog(sizes_arr, noise_arr[0] * sizes_arr[0] / sizes_arr, color="black", ls="--", lw=1, label="(value at B=1) / B")
    i = list(sizes).index(batch_size)
    if positive[i]:
        ax2.plot(sizes_arr[i], noise_arr[i], "o", color=ORANGE, ms=13, mec="black")
    ax2.set_xlabel("batch size B")
    ax2.set_ylabel("mean squared distance from ★")
    ax2.legend(fontsize=9)
    ax2.grid(True, which="both", color="#EEEEEE")
    if positive[i]:
        ax2.set_title(f"noise at B={batch_size}: {noise_arr[i]:.4f}", fontsize=11)
    else:
        ax2.set_title(f"B={batch_size} is the whole training set: no noise at all", fontsize=11)
    return fig


def digit_prediction(image: np.ndarray, P_row: np.ndarray, label: int) -> Figure:
    """One 8×8 digit and the network's ten probabilities for it."""
    guess = int(np.argmax(P_row))
    fig = Figure(figsize=(8.5, 2.9), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, width_ratios=[1, 2.6])
    ax1.imshow(np.asarray(image).reshape(8, 8), cmap="gray_r")
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title(f"true label: {label}", fontsize=11)
    colors = [(GREEN if k == label else RED) if k == guess else (ORANGE if k == label else GRAY) for k in range(len(P_row))]
    ax2.bar(np.arange(len(P_row)), P_row, color=colors)
    ax2.set_xticks(np.arange(len(P_row)))
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("class k")
    ax2.set_ylabel("P[i, k]")
    _grid(ax2)
    verdict = "right" if guess == label else "wrong"
    ax2.set_title(f"argmax = {guess} ({verdict}), with probability {P_row[guess]:.2f}", fontsize=11, color="black" if guess == label else RED)
    return fig


def weight_images(W1: np.ndarray, count: int = 16) -> Figure:
    """The first `count` columns of W1 (64×hidden), each drawn as an 8×8 image: orange = positive, blue = negative."""
    count = min(count, W1.shape[1])
    cols = 8
    rows = int(np.ceil(count / cols))
    fig = Figure(figsize=(9, 1.25 * rows + 0.5), layout="constrained")
    axes = np.atleast_1d(fig.subplots(rows, cols)).ravel()
    for j, ax in enumerate(axes):
        ax.set_xticks([])
        ax.set_yticks([])
        if j >= count:
            ax.axis("off")
            continue
        w = W1[:, j].reshape(8, 8)
        top = float(np.abs(w).max()) or 1.0
        ax.imshow(w, cmap=CLASS_MAP, vmin=-top, vmax=top)
        ax.set_title(f"unit {j}", fontsize=8)
    fig.suptitle("what each hidden unit looks for: one column of W1 per picture", fontsize=11)
    return fig


# ---------- Part 8: depth ----------


def depth_wall(
    depths: Sequence[int],
    train_acc: Sequence[float],
    current: int,
    shallow_losses: Sequence[float],
    deep_losses: Sequence[float],
) -> Figure:
    """Left: training loss per epoch for 1 hidden layer and for `current` hidden layers. Right: accuracy for every depth."""
    fig = Figure(figsize=(10.5, 4.2), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    ax1.plot(shallow_losses, color=GREEN, lw=2.5, label="1 hidden layer")
    ax1.plot(deep_losses, color=RED, lw=2.5, label=f"{current} hidden layers")
    ax1.axhline(np.log(10), color="black", ls="--", lw=1, label="guessing: log 10 = 2.30")
    ax1.set_xlabel("passes over the training data (epochs)")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.set_ylabel("training loss")
    ax1.set_ylim(0, 2.6)
    ax1.legend(fontsize=9, loc="center right")
    _grid(ax1)
    ax1.set_title("same data, same code, same settings", fontsize=11)

    i = list(depths).index(current)
    ax2.plot(depths, train_acc, color=GRAY, lw=2, marker="o")
    ax2.plot(depths[i], train_acc[i], "o", color=RED, ms=13, mec="black")
    ax2.axhline(0.1, color="black", ls="--", lw=1)
    ax2.text(depths[-1], 0.12, "guessing", ha="right", fontsize=9)
    ax2.set_xlabel("hidden layers")
    ax2.set_ylabel("training accuracy after 20 epochs")
    ax2.set_ylim(0, 1.05)
    ax2.set_xticks(list(depths))
    _grid(ax2)
    ax2.set_title(f"{current} hidden layers: {train_acc[i]:.1%} on the training set", fontsize=11, color=RED if train_acc[i] < 0.9 else "black")
    return fig
