"""Checks for the deep-fix lesson.

Each check calls the learner's function on a few cases and returns a marimo
callout: green when it's right, otherwise a message about what went wrong.
(Reading this file gives away parts of the answers.)
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import Any

import marimo as mo
import numpy as np
import torch

# ---------- helpers ----------


def _ok(msg: str) -> mo.Html:
    """Green callout."""
    return mo.callout(mo.md(f"✅ {msg}"), kind="success")


def _wrong(msg: str) -> mo.Html:
    """Yellow callout."""
    return mo.callout(mo.md(f"❌ {msg}"), kind="warn")


def _todo(name: str) -> mo.Html:
    """Grey callout for a function that isn't written yet."""
    return mo.callout(mo.md(f"`{name}` isn't written yet. Fill in the `# TODO` above."), kind="neutral")


def _show(v: Any) -> str:
    """Short readable form of a number, list, array or tensor."""
    if isinstance(v, torch.Tensor):
        v = v.detach().numpy()
    if isinstance(v, (list, tuple, np.ndarray)):
        try:
            return str(np.round(np.asarray(v, dtype=float), 3).tolist())
        except (TypeError, ValueError):
            return repr(v)
    try:
        return f"{float(v):.4g}"
    except (TypeError, ValueError):
        return repr(v)


def _call(name: str, fn: Callable[..., Any], *args: Any) -> tuple[Any, mo.Html | None]:
    """Call fn on copies of args. Return (result, None) or (None, callout explaining the failure)."""
    try:
        got = fn(*copy.deepcopy(args))
    except NotImplementedError:
        return None, _todo(name)
    except Exception as e:  # noqa: BLE001 - show any learner error
        return None, mo.callout(mo.md(f"💥 `{name}` raised `{type(e).__name__}: {e}`"), kind="danger")
    if got is None:
        return None, _wrong(f"`{name}` returned `None`. Did you forget `return`?")
    return got, None


def _close(got: Any, expected: Any, tol: float = 1e-6) -> bool:
    """True if got matches expected in shape and value."""
    try:
        if isinstance(got, torch.Tensor):
            got = got.detach().numpy()
        if isinstance(got, (list, tuple)):
            got = [float(v) for v in got]
        g = np.asarray(got, dtype=float)
    except (TypeError, ValueError, RuntimeError):
        return False
    e = np.asarray(expected, dtype=float)
    return g.shape == e.shape and np.allclose(g, e, atol=tol, rtol=tol)


def _args(args: tuple[Any, ...]) -> str:
    """Format call arguments."""
    return ", ".join(_show(a) for a in args)


def _run_cases(name: str, fn: Callable[..., Any], cases: list[tuple[tuple[Any, ...], Any]], tol: float = 1e-6) -> mo.Html | None:
    """Run simple input → expected cases. Return a callout on the first failure, else None."""
    for args, expected in cases:
        got, problem = _call(name, fn, *args)
        if problem:
            return problem
        if not _close(got, expected, tol):
            return _wrong(f"`{name}({_args(args)})` returned `{_show(got)}`, expected `{_show(expected)}`.")
    return None


def quiz(choice: str | None, correct: str, explain: dict[str, str]) -> mo.Html:
    """Callout for a multiple-choice question: neutral until answered, then why the choice is right or wrong."""
    if choice is None:
        return mo.callout(mo.md("Pick an answer."), kind="neutral")
    if choice == correct:
        return _ok(explain[correct])
    return _wrong(explain.get(choice, "Not that one."))


def attempt(thunk: Callable[[], Any], needs: str) -> tuple[Any, mo.Html | None]:
    """Run a diagram's computation. Return (result, None), or (None, callout) if a learner function isn't ready.

    `needs` names the function(s) the diagram is waiting for, already formatted for markdown.
    """
    try:
        return thunk(), None
    except NotImplementedError:
        return None, mo.callout(mo.md(f"Write {needs} above to see this."), kind="neutral")
    except Exception as e:  # noqa: BLE001 - show any learner error
        return None, mo.callout(mo.md(f"💥 This diagram runs {needs}, which raised `{type(e).__name__}: {e}`"), kind="danger")


# ---------- Part 2 ----------


def check_frobenius(frobenius: Callable[[torch.Tensor], float]) -> mo.Html:
    """Check the square root of the sum of squared entries."""
    G = torch.tensor([[3.0, 4.0]])
    got, problem = _call("frobenius", frobenius, G)
    if problem:
        return problem
    if _close(got, 25.0):
        return _wrong("`frobenius([[3, 4]])` returned `25`. That's the sum of squares; the formula has a square root around it.")
    if _close(got, 7.0):
        return _wrong("`frobenius([[3, 4]])` returned `7`. That's the sum of the entries; square each one first, then take the root of the total.")
    cases = [
        ((G,), 5.0),
        ((torch.tensor([[1.0, 2.0], [3.0, 4.0]]),), math.sqrt(30.0)),
        ((torch.tensor([[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0]]),), 2.0),
    ]
    return _run_cases("frobenius", frobenius, cases, tol=1e-5) or _ok(
        "`frobenius` works. It treats the matrix as one long vector and measures its length. The plot below now uses it."
    )


# ---------- Part 3 ----------


def check_signal_norms(signal_norms: Callable[[list[np.ndarray], np.ndarray], Any]) -> mo.Html:
    """Check the length of x after each matrix, including the start and non-square matrices."""
    Ws = [2.0 * np.eye(2), 3.0 * np.eye(2)]
    x = np.array([3.0, 4.0])
    got, problem = _call("signal_norms", signal_norms, Ws, x)
    if problem:
        return problem
    try:
        n = len(got)
    except TypeError:
        return _wrong(f"`signal_norms` should return a list with one length per step. It returned `{_show(got)}`.")
    if n == 2 and _close(got, [10.0, 30.0]):
        return _wrong("You returned `[10, 30]` for two matrices. Include the start too: `l = 0` is `‖x‖ = 5`, before any matrix.")
    if n != 3:
        return _wrong(f"With 2 matrices the result should have 3 entries (l = 0, 1, 2). It has {n}.")
    if not _close(got, [5.0, 10.0, 30.0]):
        return _wrong(f"For `W_1 = 2I`, `W_2 = 3I`, `x = [3, 4]` you returned `{_show(got)}`, expected `[5, 10, 30]`.")
    W1 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # 3×2
    W2 = np.array([[1.0, 1.0, 1.0]])  # 1×3
    x2 = np.array([1.0, 2.0])
    got, problem = _call("signal_norms", signal_norms, [W1, W2], x2)
    if problem:
        return _wrong(
            "It works for square matrices but fails when `W_1` is 3×2 and `W_2` is 1×3. "
            "`W_1` must be applied first: it is the rightmost matrix in the formula."
        )
    if not _close(got, [math.sqrt(5.0), math.sqrt(14.0), 6.0]):
        return _wrong(f"For a 3×2 then a 1×3 matrix you returned `{_show(got)}`, expected `{_show([math.sqrt(5.0), math.sqrt(14.0), 6.0])}`.")
    return _ok("`signal_norms` works: one length per step, starting from `‖x‖`. Drag the sliders below.")


# ---------- Part 4 ----------


def check_he_std(he_std: Callable[[int], float]) -> mo.Html:
    """Check the He standard deviation, with hints for the two usual slips."""
    got, problem = _call("he_std", he_std, 8)
    if problem:
        return problem
    if _close(got, 0.25):
        return _wrong("`he_std(8)` returned `0.25`. That's the variance, `2 / fan_in`. The standard deviation is its square root.")
    if _close(got, math.sqrt(1 / 8)):
        return _wrong("`he_std(8)` returned `0.354`, which is `sqrt(1 / fan_in)`. That is right without ReLU. ReLU zeroes half the values, so the formula has a 2.")
    cases = [((8,), 0.5), ((2,), 1.0), ((200,), 0.1), ((64,), math.sqrt(2 / 64))]
    return _run_cases("he_std", he_std, cases) or _ok(
        f"`he_std` works. For this network's 64-wide layers it gives `{math.sqrt(2 / 64):.3f}`, the flat spot you found by hand in Part 2."
    )


# ---------- Part 5 ----------


def check_normalize(normalize: Callable[[torch.Tensor], torch.Tensor]) -> mo.Html:
    """Check per-column standardization, the ε guard, and that autograd can see through it."""
    g = torch.Generator().manual_seed(0)
    z = torch.randn(200, 5, generator=g) * torch.tensor([1.0, 5.0, 0.1, 2.0, 3.0]) + torch.tensor([0.0, 10.0, -3.0, 2.0, 50.0])
    got, problem = _call("normalize", normalize, z)
    if problem:
        return problem
    if not isinstance(got, torch.Tensor):
        return _wrong(f"`normalize` should return a tensor. It returned a `{type(got).__name__}`. Stay in torch: `z.mean(...)`, `z.std(...)`.")
    if got.shape != z.shape:
        return _wrong(f"The result should have the same shape as `z`, {tuple(z.shape)}. It has {tuple(got.shape)}.")
    col_mean, col_std = got.mean(dim=0), got.std(dim=0)
    if not torch.allclose(col_mean, torch.zeros(5), atol=1e-3) or not torch.allclose(col_std, torch.ones(5), atol=0.02):
        if abs(got.mean().item()) < 1e-3 and abs(got.std().item() - 1) < 0.02:
            return _wrong(
                "The whole batch has mean 0 and std 1, but the columns don't. The formula has a subscript `j` on μ and σ: "
                "one mean and one std per column, so pass `dim=0`."
            )
        if torch.allclose(got.mean(dim=1), torch.zeros(200), atol=1e-3):
            return _wrong("Each row now has mean 0. The formula averages over `i`, the rows of the batch, so each column should: use `dim=0`, not `dim=1`.")
        if torch.allclose(col_mean, torch.zeros(5), atol=1e-3):
            return _wrong(f"The column means are 0, but the column stds are `{_show(col_std)}`, not 1. Divide by `σ_j + ε`.")
        return _wrong(f"After `normalize`, each column should have mean 0 and std 1. The means are `{_show(col_mean)}` and the stds `{_show(col_std)}`.")
    flat = torch.cat([torch.full((50, 1), 3.0), torch.randn(50, 1, generator=g)], dim=1)
    got_flat, problem = _call("normalize", normalize, flat)
    if problem:
        return problem
    if not torch.isfinite(got_flat).all():
        return _wrong("A column whose values are all equal has `σ_j = 0`, and your result has `nan` or `inf` there. That's what the `ε` in the formula is for.")
    leaf = z.clone().requires_grad_(True)
    out, problem = _call("normalize", normalize, leaf)
    if problem:
        return problem
    if not out.requires_grad:
        return _wrong("The result is cut off from autograd, so the network can't train through it. Avoid `.detach()`, `.numpy()` and `.item()` here.")
    return _ok("`normalize` works: every column comes out with mean 0 and std 1, and autograd can differentiate it for you.")


# ---------- Part 6 ----------


def check_forward_skip(forward_skip: Callable[[torch.Tensor, list[Callable[[torch.Tensor], torch.Tensor]]], torch.Tensor]) -> mo.Html:
    """Check that every block gets its own skip connection."""
    blocks = [lambda v: 2 * v, lambda v: v + 1]
    x = torch.tensor([1.0, -2.0])
    got, problem = _call("forward_skip", forward_skip, x, blocks)
    if problem:
        return problem
    note = "with `f_1(x) = 2x`, `f_2(x) = x + 1` and `x = [1, -2]`"
    if _close(got, [3.0, -3.0]):
        return _wrong(f"You returned `[3, -3]` {note}. That's the plain chain `f_2(f_1(x))`. Add each block's input back onto its output.")
    if _close(got, [4.0, -5.0]):
        return _wrong(f"You returned `[4, -5]` {note}. That's one skip around the whole stack. The formula has one per block: every `l` gets its own `x_(l-1) +`.")
    if not _close(got, [7.0, -11.0]):
        return _wrong(f"You returned `{_show(got)}` {note}, expected `[7, -11]`: after block 1, `x + 2x = [3, -6]`; after block 2, `x + (x + 1) = [7, -11]`.")
    got, problem = _call("forward_skip", forward_skip, x, [])
    if problem or not _close(got, [1.0, -2.0]):
        return _wrong("With no blocks at all, `forward_skip` should return `x` unchanged.")
    mine = torch.tensor([1.0, -2.0])
    try:
        forward_skip(mine, blocks)
    except Exception as e:  # noqa: BLE001 - show any learner error
        return mo.callout(mo.md(f"💥 `forward_skip` raised `{type(e).__name__}: {e}`"), kind="danger")
    if not _close(mine, [1.0, -2.0]):
        return _wrong(
            "The values are right, but the tensor passed in was changed in place (`x += ...`). "
            "Autograd needs the old `x` to compute gradients, so build a new tensor: `x = x + ...`."
        )
    return _ok("`forward_skip` works. If every block returned 0, the output would be the input: the identity is now the easy thing to learn.")
