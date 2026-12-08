"""Diagrams for the deep-fix lesson.

Each function takes plain numbers (lists or numpy arrays, never tensors) and
returns a matplotlib figure. Pair it with marimo sliders to make it
interactive: the notebook redraws when a slider moves.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

GREEN = "#43A047"  # the fix / healthy
PURPLE = "#8E24AA"  # second comparison series
BLUE = "#1E88E5"  # data / the shallow baseline
ORANGE = "#FB8C00"  # the model under study
RED = "#E53935"  # failures
GRAY = "#B0B0B0"

SERIES = [BLUE, ORANGE, GREEN, PURPLE, RED]

ArrayLike = Sequence[float] | np.ndarray

_FLOOR = 1e-30  # smallest value drawn on a log axis


# ---------- shared helpers ----------


def _clean(ax: Axes) -> None:
    """Light grid, no top or right border."""
    ax.grid(True, color="#EEEEEE", which="major")
    ax.spines[["top", "right"]].set_visible(False)


def _log_safe(values: ArrayLike) -> np.ndarray:
    """Replace zeros, infinities and NaNs so the values can go on a log axis."""
    v = np.asarray(values, dtype=float)
    v = np.where(np.isfinite(v), v, np.nan)
    return np.clip(v, _FLOOR, None)


def smooth(values: ArrayLike, window: int = 10) -> np.ndarray:
    """Moving average over the last `window` values (shorter at the start)."""
    v = np.asarray(values, dtype=float)
    out = np.empty_like(v)
    for i in range(len(v)):
        out[i] = v[max(0, i - window + 1) : i + 1].mean()
    return out


def _sci(v: float) -> str:
    """Short scientific format, with a word for values that left the float range."""
    if not np.isfinite(v):
        return "overflow"
    return f"{v:.1e}" if (v != 0 and (abs(v) < 1e-2 or abs(v) >= 1e3)) else f"{v:.2f}"


# ---------- Part 1: autograd and loss curves ----------


def tangent(ws: ArrayLike, losses: ArrayLike, w: float, loss: float, grad: float) -> Figure:
    """Loss as a function of one weight, with the tangent line whose slope is the gradient."""
    ws, losses = np.asarray(ws, float), np.asarray(losses, float)
    fig = Figure(figsize=(5.6, 3.6), layout="constrained")
    ax = fig.subplots()
    ax.plot(ws, losses, color=BLUE, lw=2, label="loss(w)")
    half = (ws.max() - ws.min()) * 0.18
    xs = np.array([w - half, w + half])
    ax.plot(xs, loss + grad * (xs - w), color=ORANGE, lw=2.5, label="slope = w.grad")
    ax.plot([w], [loss], "o", color=ORANGE, ms=8)
    ax.set_ylim(min(losses.min(), 0) - 0.5, losses.max() + 0.5)
    ax.set_xlabel("w")
    ax.set_ylabel("loss")
    ax.set_title(f"w = {w:.2f}    loss = {loss:.2f}    w.grad = {grad:.2f}", fontsize=11)
    ax.legend(frameon=False, loc="upper center")
    _clean(ax)
    return fig


def loss_curves(curves: Mapping[str, ArrayLike], title: str = "Training loss", chance: float = float(np.log(10))) -> Figure:
    """Smoothed training loss per step for several runs, on a log axis.

    `chance` is the loss of guessing all 10 classes equally: ln(10) = 2.30.
    A run that blew up to NaN or infinity is drawn until it left the chart and is marked in the legend.
    """
    fig = Figure(figsize=(7.2, 3.8), layout="constrained")
    ax = fig.subplots()
    ax.axhline(chance, color=GRAY, lw=1.2, ls="--")
    ax.text(0, chance * 1.06, " guessing: ln 10 = 2.30", color="#808080", fontsize=9, va="bottom")
    for (name, losses), color in zip(curves.items(), SERIES):
        v = np.asarray(losses, dtype=float)
        blew_up = not np.isfinite(v).all() or v.max() > 50
        s = smooth(np.where(np.isfinite(v), v, np.nan))
        end = v[np.isfinite(v)][-10:].mean() if np.isfinite(v).any() else float("nan")
        label = f"{name}: blew up" if blew_up else f"{name}: ends at {end:.2f}"
        ax.plot(np.arange(1, len(s) + 1), np.clip(s, None, 9.5), color=color, lw=2, label=label)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 10)
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 3, 10])
    ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    ax.set_xlabel("training step")
    ax.set_ylabel("loss (log scale)")
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    _clean(ax)
    return fig


# ---------- Part 2: per-layer statistics ----------


def layer_stats(series: Mapping[str, tuple[ArrayLike, ArrayLike]], title: str = "") -> Figure:
    """Per-layer activation spread (forward) and gradient size (backward), both on log axes.

    `series` maps a label to (activation std per layer, gradient norm per layer).
    A healthy network gives two roughly flat lines.
    """
    fig = Figure(figsize=(9.2, 3.6), layout="constrained")
    ax_a, ax_g = fig.subplots(1, 2)
    for (name, (act, grad)), color in zip(series.items(), SERIES):
        layers = np.arange(1, len(act) + 1)
        marker = "o" if len(layers) <= 12 else None
        ax_a.plot(layers, _log_safe(act), color=color, lw=2, marker=marker, ms=4, label=name)
        ax_g.plot(layers, _log_safe(grad), color=color, lw=2, marker=marker, ms=4, label=name)
    panels = (
        (ax_a, "activation std", "layer l    (the signal travels forward →)"),
        (ax_g, "gradient norm  ‖∂L/∂W‖", "layer l    (← the gradient travels backward)"),
    )
    for ax, name, xlabel in panels:
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(name, fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo / 3, 1e-3), max(hi * 3, 1e1))
        _clean(ax)
    ax_a.legend(frameon=False, fontsize=9, loc="best")
    if title:
        fig.suptitle(title, fontsize=11)
    return fig


# ---------- Part 3: products of matrices ----------


def _resolve(sv: ArrayLike) -> tuple[np.ndarray, float, bool]:
    """Sort singular values largest first and clip them at what float64 can tell apart from zero.

    Returns (values, floor, hit) where hit says whether any value was clipped.
    """
    v = np.sort(np.asarray(sv, dtype=float))[::-1]
    floor = max(float(v[0]) * 1e-15, _FLOOR)
    return np.clip(v, floor, None), floor, bool((v < floor).any())


def depth_product(norms: ArrayLike, predicted: ArrayLike, sv_one: ArrayLike, sv_product: ArrayLike) -> Figure:
    """Left: the length of a vector after each matrix. Right: singular values of one matrix and of the whole product."""
    norms, predicted = _log_safe(norms), _log_safe(predicted)
    fig = Figure(figsize=(9.6, 3.7), layout="constrained")
    ax_n, ax_s = fig.subplots(1, 2)
    layers = np.arange(len(norms))
    ax_n.plot(layers, predicted, color=GRAY, lw=1.5, ls="--", label="‖x‖ · gain^l")
    ax_n.plot(layers, norms, color=ORANGE, lw=2.5, label="‖W(l) ⋯ W(1) x‖, your signal_norms")
    ax_n.set_yscale("log")
    ax_n.set_xlabel("matrices applied, l")
    ax_n.set_title(f"length of the vector: {_sci(float(norms[0]))} → {_sci(float(norms[-1]))}", fontsize=11)
    ax_n.legend(frameon=False, fontsize=9)
    ax_n.xaxis.set_major_locator(MaxNLocator(integer=True))
    lo, hi = ax_n.get_ylim()
    ax_n.set_ylim(min(lo, 1e-2), max(hi, 1e2))
    _clean(ax_n)

    one, _, _ = _resolve(sv_one)
    prod, floor, hit = _resolve(sv_product)
    rank = np.arange(1, len(one) + 1)
    smallest = "too small for a float" if hit else _sci(prod[-1])
    ax_s.plot(rank, one, color=BLUE, lw=2, label="one matrix")
    ax_s.plot(rank, prod, color=RED, lw=2, label="the product of all of them")
    if hit:
        ax_s.axhline(floor, color=GRAY, lw=1, ls=":")
    ax_s.set_yscale("log")
    ax_s.set_xlabel("singular values, largest first")
    ax_s.set_title(
        f"one matrix: σ_max = {_sci(one[0])}, σ_min = {_sci(one[-1])}\nthe product: σ_max = {_sci(prod[0])}, σ_min = {smallest}",
        fontsize=10,
    )
    ax_s.legend(frameon=False, fontsize=9, loc="best")
    _clean(ax_s)
    return fig


# ---------- Part 4: variance through one layer ----------


def variance_one_layer(z: ArrayLike, predicted_var: float, ms_in: float, ms_out: float, depth: int = 30) -> Figure:
    """Left: histogram of one unit's z over many inputs. Right: mean square going into and out of the layer."""
    z = np.asarray(z, dtype=float)
    fig = Figure(figsize=(9.2, 3.4), layout="constrained")
    ax_h, ax_b = fig.subplots(1, 2, width_ratios=[1.5, 1])
    lim = max(4.0, 3.5 * float(np.sqrt(predicted_var)))
    ax_h.hist(z, bins=60, range=(-lim, lim), color=BLUE, alpha=0.75)
    sd = float(np.sqrt(predicted_var))
    for s in (-sd, sd):
        ax_h.axvline(s, color=ORANGE, lw=2, ls="--")
    ax_h.set_title(f"z across {len(z):,} units    measured Var(z) = {z.var():.2f}    formula = {predicted_var:.2f}", fontsize=10)
    ax_h.set_xlabel("z   (dashed: ± the formula's standard deviation)")
    ax_h.set_yticks([])
    _clean(ax_h)

    ratio = ms_out / ms_in
    color = GREEN if 0.9 <= ratio <= 1.1 else RED
    ax_b.bar(["E[x²] in", "E[x²] out\n(after ReLU)"], [ms_in, ms_out], color=[GRAY, color], width=0.6)
    ax_b.set_ylim(0, max(2.2, ms_out * 1.15))
    ax_b.set_title(f"×{ratio:.2f} per layer  →  ×{_sci(ratio**depth)} after {depth}", fontsize=10, color=color)
    _clean(ax_b)
    return fig


# ---------- Part 6: skip connections ----------


def skip_singular_values(sv_plain: ArrayLike, sv_skip: ArrayLike, depth: int) -> Figure:
    """Singular values of a product of plain matrices beside a product of (I + small) matrices."""
    plain, floor, hit = _resolve(sv_plain)
    skip, _, _ = _resolve(sv_skip)
    fig = Figure(figsize=(7.4, 3.9), layout="constrained")
    ax = fig.subplots()
    rank = np.arange(1, len(plain) + 1)
    ax.axhline(1.0, color=GRAY, lw=1.2, ls="--")
    ratio_plain = "more than 1e15" if hit else _sci(plain[0] / plain[-1])
    ax.plot(rank, plain, color=RED, lw=2, label="plain:  W(L) ⋯ W(1)")
    ax.plot(rank, skip, color=GREEN, lw=2, label="skip:  (I + εW(L)) ⋯ (I + εW(1))")
    if hit:
        ax.axhline(floor, color=GRAY, lw=1, ls=":")
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, 1e-3), max(hi, 1e2))
    ax.set_xlabel("singular values, largest first")
    ax.set_title(
        f"L = {depth}.  σ_max / σ_min:  plain = {ratio_plain},  skip = {_sci(skip[0] / skip[-1])}",
        fontsize=11,
    )
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _clean(ax)
    return fig
