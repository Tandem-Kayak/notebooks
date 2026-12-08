"""Checks for the SVM lesson.

Each check calls the learner's function on a few cases and returns a marimo
callout: green when it's right, otherwise a message about what went wrong.
(Reading this file gives away parts of the answers.)
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from typing import Any

import marimo as mo
import numpy as np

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
    """Short readable form of a number, list or array."""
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
        g = np.asarray(got, dtype=float)
    except (TypeError, ValueError):
        return False
    e = np.asarray(expected, dtype=float)
    return g.shape == e.shape and np.allclose(g, e, atol=tol, rtol=tol)


def _shape(v: Any) -> str:
    """Shape of a value as text, or its type if it has none."""
    try:
        return str(np.asarray(v, dtype=float).shape)
    except (TypeError, ValueError):
        return type(v).__name__


def _pair(name: str, out: Any, first: str, second: str) -> mo.Html | None:
    """Callout if out is not a 2-tuple, else None."""
    if isinstance(out, (tuple, list)) and len(out) == 2:
        return None
    return _wrong(f"`{name}` should return a pair: `({first}, {second})`.")


def needs(*names: str) -> mo.Html:
    """Grey callout for a diagram that is waiting on functions the learner hasn't written yet."""
    listed = " and ".join(f"`{n}`" for n in names)
    return mo.callout(mo.md(f"Write {listed} above to see this."), kind="neutral")


def crashed(error: Exception) -> mo.Html:
    """Red callout for a diagram that failed while running the learner's code."""
    return mo.callout(
        mo.md(f"💥 This cell ran your code and it raised `{type(error).__name__}: {error}`. Check the ✅/❌ boxes above."),
        kind="danger",
    )


def quiz(choice: str | None, correct: str, explain: dict[str, str]) -> mo.Html:
    """React to a multiple-choice answer: grey for no choice, green for right, yellow with the reason for wrong."""
    if choice is None:
        return mo.callout(mo.md("Pick an answer."), kind="neutral")
    if choice == correct:
        return _ok(f"**{choice}.** {explain[correct]}")
    return _wrong(f"**{choice}.** {explain.get(choice, 'Not this one.')}")


# ---------- reference pieces used by several checks ----------


def _ref_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, C: float) -> float:
    return float(0.5 * w @ w + C * np.maximum(0, 1 - y * (X @ w + b)).sum())


def _ref_fit(X: np.ndarray, y: np.ndarray, C: float, lr: float, steps: int) -> tuple[np.ndarray, float]:
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        inside = y * (X @ w + b) < 1
        w, b = w - lr * (w - C * y[inside] @ X[inside]), b + lr * C * y[inside].sum()
    return w, float(b)


def _toy(seed: int = 0, n: int = 12, d: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """A small random problem: X, ±1 labels, w, b."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    return X, y, rng.normal(size=d), float(rng.normal())


# ---------- Part 2 ----------


def check_signed_distance(signed_distance: Callable[[np.ndarray, np.ndarray, float], np.ndarray]) -> mo.Html:
    """Check distances on a 3-4-5 triangle and on a shifted boundary."""
    X = np.array([[3.0, 4.0], [0.0, 0.0], [-3.0, -4.0], [4.0, -3.0]])
    w, b = np.array([3.0, 4.0]), 5.0
    score = X @ w + b  # [30, 5, -20, 5]
    expected = score / 5.0
    got, problem = _call("signed_distance", signed_distance, X, w, b)
    if problem:
        return problem
    if not _close(got, expected):
        msg = f"With `w = [3, 4]`, `b = 5`, the rows of `X = {_show(X)}` should be at `{_show(expected)}`. You returned `{_show(got)}`."
        if _close(got, score):
            msg += " That's the raw score `w·x + b`. Divide by the length of `w` (here 5)."
        elif _close(got, score / 25.0):
            msg += " You divided by `‖w‖²` (25). The length is the square root of that."
        elif _close(got, np.abs(expected)):
            msg += " Keep the sign: negative means the other side of the boundary."
        elif _close(got, (X @ w) / 5.0):
            msg += " You left out `b`."
        elif _shape(got) != str(expected.shape):
            msg += f" Expected one number per row, shape `{expected.shape}`; got shape `{_shape(got)}`."
        return _wrong(msg)
    X2, _, w2, b2 = _toy(1, n=6, d=5)
    got, problem = _call("signed_distance", signed_distance, X2, w2, b2)
    if problem:
        return problem
    if not _close(got, (X2 @ w2 + b2) / np.linalg.norm(w2)):
        return _wrong("Right in 2D, but wrong for 5 features. `‖w‖` sums over every entry of `w`.")
    return _ok(
        "`signed_distance` works. Try it: `signed_distance(X, 10 * w, 10 * b)` gives the same answer, "
        "because scaling `w` and `b` together doesn't move the boundary."
    )


# ---------- Part 3 ----------


def check_hinge_loss(hinge_loss: Callable[..., float]) -> mo.Html:
    """Check the SVM loss on four hand-checkable points, with hints for common slips."""
    X = np.array([[1.0, 0.0], [0.25, 0.0], [-0.5, 0.0], [0.1, 0.0]])
    y = np.array([1.0, 1.0, -1.0, -1.0])
    w, b, C = np.array([2.0, 0.0]), 0.0, 3.0
    m = y * (X @ w + b)  # [2, 0.5, 1, -0.2]
    slack = np.maximum(0, 1 - m)  # [0, 0.5, 0, 1.2]
    expected = 0.5 * 4.0 + C * slack.sum()  # 2 + 3 * 1.7 = 7.1
    got, problem = _call("hinge_loss", hinge_loss, X, y, w, b, C)
    if problem:
        return problem
    if not _close(got, expected):
        msg = (
            f"With `w = [2, 0]`, `b = 0`, `C = 3` the four margins are `{_show(m)}`, so the hinge terms are `{_show(slack)}` "
            f"and the loss is `½·4 + 3·1.7 = {expected:.4g}`. You returned `{_show(got)}`."
        )
        slips = [
            (C * slack.sum(), "You left out the `½‖w‖²` term."),
            (0.5 * 4.0 + slack.sum(), "You left out `C`."),
            (0.5 * 4.0 + C * slack.mean(), "The formula has a sum `Σ`, not a mean."),
            (0.5 * 4.0 + C * (1 - m).sum(), "You left out the `max(0, …)`: points with margin above 1 must cost nothing."),
            (0.5 * 2.0 + C * slack.sum(), "`‖w‖²` is the squared length: no square root."),
            (4.0 + C * slack.sum(), "You left out the `½`."),
            (0.5 * 4.0 + C * np.maximum(0, 1 - (X @ w + b)).sum(), "Multiply each score by its label `yᵢ` before comparing with 1."),
        ]
        for value, hint in slips:
            if _close(got, value):
                msg += f" {hint}"
                break
        return _wrong(msg)
    X2, y2, w2, b2 = _toy(2)
    got, problem = _call("hinge_loss", hinge_loss, X2, y2, w2, b2, 0.7)
    if problem:
        return problem
    if not _close(got, _ref_loss(X2, y2, w2, b2, 0.7)):
        return _wrong("Right on the 2D example, but wrong on random 3D data with a nonzero `b`. Did you hard-code something?")
    return _ok("`hinge_loss` works. Points with margin ≥ 1 cost nothing, however far away they are.")


def _numeric_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, C: float, h: float = 1e-6) -> tuple[np.ndarray, float]:
    """Estimate the gradient of the SVM loss by nudging each weight, then b."""
    gw = np.array([(_ref_loss(X, y, w + h * e, b, C) - _ref_loss(X, y, w - h * e, b, C)) / (2 * h) for e in np.eye(len(w))])
    gb = (_ref_loss(X, y, w, b + h, C) - _ref_loss(X, y, w, b - h, C)) / (2 * h)
    return gw, float(gb)


def check_hinge_grad(hinge_grad: Callable[..., tuple[np.ndarray, float]]) -> mo.Html:
    """Compare the learner's gradient with a nudge-and-measure estimate at points away from the kink."""
    for seed, C in ((3, 1.0), (4, 2.5), (5, 0.3)):
        X, y, w, b = _toy(seed)
        out, problem = _call("hinge_grad", hinge_grad, X, y, w, b, C)
        if problem:
            return problem
        if bad := _pair("hinge_grad", out, "grad_w", "grad_b"):
            return bad
        gw, gb = out
        ew, eb = _numeric_grad(X, y, w, b, C)
        if _close(gw, ew, tol=1e-4) and _close(gb, eb, tol=1e-4):
            continue
        data_w = ew - w  # the part that comes from the hinge terms
        msg = (
            f"With `C = {C:g}`, nudging each weight and watching the loss says `grad_w ≈ {_show(ew)}` and `grad_b ≈ {_show(eb)}`. "
            f"You returned `{_show(gw)}` and `{_show(gb)}`."
        )
        if _shape(gw) != str(ew.shape):
            msg += f" `grad_w` should have the same shape as `w`, `{ew.shape}`; yours has shape `{_shape(gw)}`."
        elif _close(gw, ew, tol=1e-4) and _close(gb, -eb, tol=1e-4):
            msg += " `grad_w` is right; `grad_b` has its sign flipped."
        elif _close(gw, ew, tol=1e-4):
            msg += " `grad_w` is right; look again at `grad_b`."
        elif _close(gw, data_w, tol=1e-4):
            msg += " `grad_w` is missing the `w` that comes from the `½‖w‖²` term."
        elif _close(gw, w - data_w, tol=1e-4):
            msg += " The hinge part has its sign flipped: it should be subtracted."
        elif _close(gw, w + data_w / C, tol=1e-4):
            msg += " You left out `C`."
        else:
            msg += " Only the points with margin below 1 contribute to the sum."
        return _wrong(msg)
    return _ok("`hinge_grad` matches the nudge-and-measure estimate for both `w` and `b`.")


def check_fit_svm(fit_svm: Callable[..., tuple[np.ndarray, float]], X: np.ndarray, y: np.ndarray) -> mo.Html:
    """Check that gradient steps bring the loss down to where a reference run ends up."""
    C, lr, steps = 1.0, 0.002, 3000
    out, problem = _call("fit_svm", fit_svm, X, y, C, lr, steps)
    if problem:
        return problem
    if bad := _pair("fit_svm", out, "w", "b"):
        return bad
    w, b = out
    try:
        w = np.asarray(w, dtype=float)
        b = float(b)
    except (TypeError, ValueError):
        return _wrong("`fit_svm` should return `(w, b)` with `w` an array and `b` a number.")
    if w.shape != (X.shape[1],):
        return _wrong(f"`w` should have one entry per feature, shape `({X.shape[1]},)`. Yours has shape `{w.shape}`.")
    if not (np.all(np.isfinite(w)) and np.isfinite(b)):
        return _wrong("`w` or `b` came back as `inf` or `nan`. The steps are going uphill: subtract `lr` times the gradient.")
    ref_w, ref_b = _ref_fit(X, y, C, lr, steps)
    ref, start, got = _ref_loss(X, y, ref_w, ref_b, C), _ref_loss(X, y, np.zeros_like(w), 0.0, C), _ref_loss(X, y, w, b, C)
    if got > ref * 1.01:
        msg = f"After {steps} steps with `C = 1`, `lr = {lr}` your loss is `{got:.4g}`. It starts at `{start:.4g}` (all zeros) and should reach about `{ref:.4g}`."
        if _close(got, start):
            msg += " `w` and `b` never moved. Are you returning the starting values?"
        elif got > start:
            msg += " It went up. Check the sign of the step."
        return _wrong(msg)
    width = 2 / np.linalg.norm(w)
    acc = float((np.sign(X @ w + b) == y).mean())
    return _ok(
        f"`fit_svm` brings the loss from `{start:.4g}` down to `{got:.4g}`: `w = {_show(w)}`, `b = {b:.3f}`, "
        f"margin width `2/‖w‖ = {width:.2f}`, accuracy {acc:.0%}."
    )


# ---------- Part 4 ----------


def check_lift(lift: Callable[[np.ndarray], np.ndarray]) -> mo.Html:
    """Check the lifted features."""
    X = np.array([[1.0, 2.0], [0.0, 0.0], [-3.0, 4.0]])
    expected = np.array([[1.0, 2.0, 5.0], [0.0, 0.0, 0.0], [-3.0, 4.0, 25.0]])
    got, problem = _call("lift", lift, X)
    if problem:
        return problem
    if not _close(got, expected):
        msg = f"`lift({_show(X)})` should be `{_show(expected)}`. You returned `{_show(got)}`"
        shape = _shape(got)
        if shape in ("(3,)", "(3, 1)"):
            msg += ". Keep the two original columns and add the new one as a third."
        elif shape != "(3, 3)":
            msg += f", which has shape `{shape}`; expected `(3, 3)`."
        elif _close(got, np.column_stack([X, X.sum(axis=1)])):
            msg += ". Square each coordinate before adding."
        elif _close(got, np.column_stack([X, np.sqrt((X**2).sum(axis=1))])):
            msg += ". No square root: the third column is `x₁² + x₂²`."
        else:
            msg += "."
        return _wrong(msg)
    return _ok("`lift` works: each row keeps `x₁` and `x₂` and gains `x₁² + x₂²`, its squared distance from the origin.")


# ---------- Part 5 ----------


def _ref_rbf(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    return np.exp(-gamma * ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))


def check_rbf_kernel(rbf_kernel: Callable[[np.ndarray, np.ndarray, float], np.ndarray]) -> mo.Html:
    """Check the kernel matrix: shape, values, and the 64-feature case."""
    A = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    B = np.array([[0.0, 0.0], [1.0, 1.0]])
    gamma = 0.5
    sq = np.array([[0.0, 2.0], [1.0, 1.0], [4.0, 2.0]])
    expected = np.exp(-gamma * sq)
    got, problem = _call("rbf_kernel", rbf_kernel, A, B, gamma)
    if problem:
        return problem
    if not _close(got, expected):
        msg = (
            f"`A` has 3 rows and `B` has 2, so `K` is 3×2. The squared distances are `{_show(sq)}`, "
            f"so with `gamma = 0.5`, `K` should be `{_show(expected)}`. You returned `{_show(got)}`"
        )
        shape = _shape(got)
        if _close(got, expected.T):
            msg += ". That's the transpose: `K[i, j]` pairs row `i` of `A` with row `j` of `B`."
        elif shape != "(3, 2)":
            msg += f", which has shape `{shape}`."
        elif _close(got, np.exp(gamma * sq)):
            msg += ". The minus sign is missing: similarity must fall as distance grows."
        elif _close(got, np.exp(-gamma * np.sqrt(sq))):
            msg += ". Use the squared distance: no square root."
        elif _close(got, np.exp(-sq)):
            msg += ". You left out `gamma`."
        elif _close(got, sq) or _close(got, -gamma * sq):
            msg += ". You left out the `exp`."
        else:
            msg += "."
        return _wrong(msg)
    rng = np.random.default_rng(6)
    A2, B2 = rng.normal(size=(7, 64)), rng.normal(size=(4, 64))
    got, problem = _call("rbf_kernel", rbf_kernel, A2, B2, 0.01)
    if problem:
        return problem
    if not _close(got, _ref_rbf(A2, B2, 0.01)):
        return _wrong("Right in 2D, but wrong for rows with 64 features. `‖a − b‖²` sums over every feature.")
    A3 = rng.normal(size=(400, 64))
    start = time.perf_counter()
    got, problem = _call("rbf_kernel", rbf_kernel, A3, A3, 0.01)
    took = time.perf_counter() - start
    if problem:
        return problem
    msg = (
        "`rbf_kernel` works. `rbf_kernel(A, A, gamma)` has ones on its diagonal (every point is fully similar to itself) "
        "and is symmetric."
    )
    start = time.perf_counter()
    A3 @ A3.T  # the main cost of the dot-product form
    baseline = time.perf_counter() - start
    if took > 0.02 and took > 15 * baseline:
        msg += (
            f" One note: 400 rows of 64 features took {took * 1000:.0f} ms, which suggests an `n × m × d` array or a loop. "
            "Fine for the moons. Part 7 will be slow until you switch to the dot-product form."
        )
    return _ok(msg)


def check_kernel_decision(kernel_decision: Callable[..., np.ndarray]) -> mo.Html:
    """Check the kernel scoring function on a 3-training-point, 2-new-point case."""
    alpha, y = np.array([1.0, 0.5, 2.0]), np.array([1.0, -1.0, -1.0])
    K = np.array([[1.0, 0.5], [0.4, 0.2], [0.0, 0.25]])
    b = 0.1
    expected = (alpha * y) @ K + b  # [0.9, 0.0]
    try:
        kernel_decision(alpha.copy(), y.copy(), K.copy(), b)
    except NotImplementedError:
        pass
    except ValueError as e:
        if "matmul" in str(e) or "shapes" in str(e) or "broadcast" in str(e):
            return _wrong(
                "The shapes don't line up. Here `K` is 3×2: one row per training point, one column per new point, and `alpha * y` "
                "has 3 entries, one per **row**. `K @ v` needs `v` to match the columns; a vector that matches the rows goes on the "
                f"other side. (numpy said: `{str(e)[:80]}…`)"
            )
    got, problem = _call("kernel_decision", kernel_decision, alpha, y, K, b)
    if problem:
        return problem
    if not _close(got, expected):
        msg = (
            f"With 3 training points and 2 new points (`K` is 3×2), the scores should be `{_show(expected)}`: "
            f"for new point 0, `1·(+1)·1 + 0.5·(−1)·0.4 + 2·(−1)·0 + 0.1 = 0.9`. You returned `{_show(got)}`"
        )
        if _close(got, expected - b):
            msg += ". You left out `b`."
        elif _close(got, alpha @ K + b):
            msg += ". You left out the labels `yᵢ`."
        elif _close(got, y @ K + b):
            msg += ". You left out `αᵢ`."
        elif _shape(got) != "(2,)":
            msg += f", which has shape `{_shape(got)}`. Expected one score per new point: shape `(2,)`. Sum over `i`, the rows of `K`."
        else:
            msg += "."
        return _wrong(msg)
    return _ok("`kernel_decision` works: each score is a weighted vote of the training points, weighted by similarity.")


# ---------- Part 6 ----------


def check_train_val_split(train_val_split: Callable[..., tuple[np.ndarray, ...]]) -> mo.Html:
    """Check sizes, that no row is lost or duplicated, that labels follow their rows, and that it shuffles."""
    n = 50
    X = np.column_stack([np.arange(n, dtype=float), np.arange(n, dtype=float) * 10])
    y = np.where(np.arange(n) < 25, -1.0, 1.0)  # sorted by label, like many real files
    out, problem = _call("train_val_split", train_val_split, X, y, 0.3, 0)
    if problem:
        return problem
    if not (isinstance(out, (tuple, list)) and len(out) == 4):
        return _wrong("`train_val_split` should return four arrays: `(X_train, y_train, X_val, y_val)`.")
    try:
        X_tr, y_tr, X_va, y_va = (np.asarray(a, dtype=float) for a in out)
    except (TypeError, ValueError):
        return _wrong("`train_val_split` should return four arrays: `(X_train, y_train, X_val, y_val)`.")
    if X_tr.ndim != 2 or X_va.ndim != 2 or y_tr.ndim != 1 or y_va.ndim != 1:
        return _wrong(f"Shapes look off: got `{X_tr.shape}`, `{y_tr.shape}`, `{X_va.shape}`, `{y_va.shape}`. The order is `X_train, y_train, X_val, y_val`.")
    if len(X_va) != 15 or len(X_tr) != 35 or len(y_va) != 15 or len(y_tr) != 35:
        return _wrong(f"With 50 rows and `val_fraction=0.3`, expected 35 training rows and 15 held-out rows. Got {len(X_tr)} and {len(X_va)}.")
    ids = np.concatenate([X_tr[:, 0], X_va[:, 0]])
    if not np.array_equal(np.sort(ids), np.arange(n)):
        return _wrong("Every row must land in exactly one of the two sets. Some rows are missing or appear twice.")
    if not (np.array_equal(y_tr, y[X_tr[:, 0].astype(int)]) and np.array_equal(y_va, y[X_va[:, 0].astype(int)])):
        return _wrong("The labels got separated from their rows. Index `X` and `y` with the same shuffled indices.")
    if np.array_equal(np.sort(X_va[:, 0]), np.arange(15)) or np.array_equal(np.sort(X_va[:, 0]), np.arange(35, 50)):
        return _wrong(
            "The held-out set is just the first or last 15 rows. This data is sorted by label, so your held-out set "
            f"contains only `y = {y_va[0]:+.0f}`. Shuffle the row order first."
        )
    again, problem = _call("train_val_split", train_val_split, X, y, 0.3, 0)
    if problem:
        return problem
    if not np.array_equal(np.asarray(again[2], dtype=float), X_va):
        return _wrong("The same `seed` should give the same split every time. Build the generator with `np.random.default_rng(seed)`.")
    return _ok(f"`train_val_split` works: 35 rows to train on, 15 held out ({int((y_va > 0).sum())} of them `+1`), nothing lost.")


# ---------- Part 7 ----------


def check_precision_recall(precision_recall: Callable[[np.ndarray, np.ndarray], tuple[float, float]]) -> mo.Html:
    """Check precision and recall, including the classifier that never says yes."""
    y_true = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
    y_pred = np.array([1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
    out, problem = _call("precision_recall", precision_recall, y_true, y_pred)
    if problem:
        return problem
    if bad := _pair("precision_recall", out, "precision", "recall"):
        return bad
    if not _close(out, (0.5, 0.25)):
        msg = (
            "Here 2 rows are predicted `+1` and 1 of them is right (TP = 1, FP = 1), and 4 rows are truly `+1` (FN = 3). "
            f"So precision is `1/2` and recall is `1/4`. You returned `{_show(out)}`."
        )
        if _close(out, (0.25, 0.5)):
            msg += " They're swapped."
        elif _close(out[0], 0.6) or _close(out[1], 0.6):
            msg += " `0.6` is the accuracy."
        return _wrong(msg)
    never = -np.ones(10)
    out, problem = _call("precision_recall", precision_recall, y_true, never)
    if problem:
        return problem
    try:
        usable = bool(np.all(np.isfinite(np.asarray(out, dtype=float))))
    except (TypeError, ValueError):
        usable = False
    if not usable or not _close(out, (0.0, 0.0)):
        return _wrong(
            f"For a classifier that never predicts `+1`, TP + FP is 0 and precision is `0/0`. Return `0.0` in that case. You returned `{_show(out)}`."
        )
    return _ok("`precision_recall` works, including the classifier that never says yes: `(0.0, 0.0)`.")
