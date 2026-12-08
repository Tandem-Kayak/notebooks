"""Checks for the deep network lesson.

Each check calls the learner's function on a few cases and returns a marimo
callout: green when it's right, otherwise a message about what went wrong.
(Reading this file gives away parts of the answers.)
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import marimo as mo
import numpy as np

import provided

Params = dict[str, np.ndarray]


# ---------- helpers ----------


def _ok(msg: str) -> mo.Html:
    """Green callout."""
    return mo.callout(mo.md(f"✅ {msg}"), kind="success")


def _wrong(msg: str) -> mo.Html:
    """Yellow callout."""
    return mo.callout(mo.md(f"❌ {msg}"), kind="warn")


def _todo(name: str) -> mo.Html:
    """Grey callout for a function that isn't written yet."""
    return mo.callout(
        mo.md(f"`{name}` isn't finished yet: it, or a function it calls, still raises `NotImplementedError`. Fill in the `# TODO` above."),
        kind="neutral",
    )


def _show(v: Any) -> str:
    """Short readable form of a number, list or array."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return str(np.round(np.asarray(v, dtype=float), 3).tolist())
    try:
        return f"{float(v):.4g}"
    except (TypeError, ValueError):
        return repr(v)


def _call(name: str, fn: Callable[..., Any], *args: Any) -> tuple[Any, mo.Html | None]:
    """Call fn on copies of args. Return (result, None) or (None, callout explaining the failure)."""
    try:
        with np.errstate(all="ignore"):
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
    """Shape of an array as text, e.g. 5×3, or 'a number' for a scalar."""
    shape = np.shape(v)
    return "×".join(str(s) for s in shape) if shape else "a single number"


def _args(args: tuple[Any, ...]) -> str:
    """Format call arguments."""
    return ", ".join(_show(a) for a in args)


def _run_cases(name: str, fn: Callable[..., Any], cases: list[tuple[tuple[Any, ...], Any]]) -> mo.Html | None:
    """Run simple input → expected cases. Return a callout on the first failure, else None."""
    for args, expected in cases:
        got, problem = _call(name, fn, *args)
        if problem:
            return problem
        if not _close(got, expected):
            return _wrong(f"`{name}({_args(args)})` returned `{_show(got)}`, expected `{_show(expected)}`.")
    return None


def quiz(choice: str | None, correct: str, explain: dict[str, str]) -> mo.Html:
    """React to a multiple-choice answer: neutral until one is picked, then why it is right or wrong."""
    if not choice:
        return mo.callout(mo.md("Pick an answer."), kind="neutral")
    if choice == correct:
        return _ok(explain[correct])
    return _wrong(explain.get(choice, "Not that one."))


# ---------- Part 1 ----------


def check_sigmoid(sigmoid: Callable[[np.ndarray], np.ndarray]) -> mo.Html:
    """Check the sigmoid on numbers, vectors and matrices."""
    z = np.array([-2.0, 0.0, 3.0])
    got, problem = _call("sigmoid", sigmoid, z)
    if problem:
        return problem
    expected = provided._sigmoid(z)
    if _close(got, 1 - expected):
        return _wrong(f"`sigmoid({_show(z)})` returned `{_show(got)}`: that curve goes *down* as z goes up. Check the sign inside the exponent.")
    cases = [
        ((z,), expected),
        ((np.array(0.0),), 0.5),
        ((np.array([[1.0, -1.0], [4.0, 0.5]]),), provided._sigmoid(np.array([[1.0, -1.0], [4.0, 0.5]]))),
        ((np.array([-800.0, 800.0]),), [0.0, 1.0]),
    ]
    return _run_cases("sigmoid", sigmoid, cases) or _ok(
        "`sigmoid` works: `sigmoid(0) = 0.5`, big scores go to 1, very negative scores go to 0, and the shape is kept."
    )


def check_log_loss(log_loss: Callable[[np.ndarray, np.ndarray], float]) -> mo.Html:
    """Check the log loss, with hints for common slips."""
    p, y = np.array([0.9, 0.2, 0.6]), np.array([1.0, 0.0, 0.0])
    expected = float(-(np.log(0.9) + np.log(0.8) + np.log(0.4)) / 3)
    got, problem = _call("log_loss", log_loss, p, y)
    if problem:
        return problem
    call = "`log_loss(p=[0.9, 0.2, 0.6], y=[1, 0, 0])`"
    if np.shape(got) != ():
        return _wrong(f"{call} returned something of shape {_shape(got)}. It should be a single number: the average over rows.")
    if _close(got, -expected):
        return _wrong(f"{call} returned `{_show(got)}`, a negative loss. The formula starts with a minus sign.")
    if _close(got, 3 * expected):
        return _wrong(f"{call} returned `{_show(got)}`. That's the *sum* over rows; the formula has 1/n in front.")
    if _close(got, -(np.log(0.9) + np.log(0.2) + np.log(0.6)) / 3):
        return _wrong(f"{call} returned `{_show(got)}`. You used log p for every row. Rows with y = 0 should use log(1 − p).")
    if not _close(got, expected):
        return _wrong(f"{call} returned `{_show(got)}`, expected `{_show(expected)}`.")
    sure, problem = _call("log_loss", log_loss, np.array([0.01]), np.array([1.0]))
    if problem:
        return problem
    if not _close(sure, -np.log(0.01)):
        return _wrong(f"`log_loss(p=[0.01], y=[1])` returned `{_show(sure)}`, expected `{_show(-np.log(0.01))}`.")
    return _ok(
        f"`log_loss` works. Being confidently wrong is expensive: `p = 0.01` for a true label of 1 costs `{-np.log(0.01):.2f}`, "
        f"while `p = 0.9` costs `{-np.log(0.9):.2f}`."
    )


def _logistic_numeric(X: np.ndarray, y: np.ndarray, w: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Estimate the gradient of the log loss by nudging each weight."""

    def loss(v: np.ndarray) -> float:
        return provided._loss(provided._sigmoid(X @ v)[:, None], y[:, None])

    return np.array([(loss(w + h * e) - loss(w - h * e)) / (2 * h) for e in np.eye(len(w))])


def check_logistic_grad(logistic_grad: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray], X: np.ndarray, y: np.ndarray) -> mo.Html:
    """Compare the learner's gradient of the log loss with a numerical estimate."""
    for w in (np.zeros(X.shape[1]), np.array([0.5, -1.0, 2.0])):
        got, problem = _call("logistic_grad", logistic_grad, X, y, w)
        if problem:
            return problem
        expected = _logistic_numeric(X, y, w)
        if _close(got, expected, tol=1e-4):
            continue
        msg = (
            f"At `w = {_show(w)}`, `logistic_grad` returned `{_show(got)}`. "
            f"Nudging each weight and watching the log loss says it should be about `{_show(expected)}`."
        )
        if np.shape(got) != expected.shape:
            msg = f"`logistic_grad` returned shape {_shape(got)}. It should have the shape of `w`: {_shape(expected)}."
        elif _close(got, -expected, tol=1e-4):
            msg += " You have the sign flipped: it's (p − y), not (y − p)."
        elif _close(got, expected * len(y), tol=1e-4):
            msg += f" You're off by a factor of n = {len(y)}: the formula has 1/n in front."
        elif _close(got, X.T @ (X @ w - y) / len(y), tol=1e-4):
            msg += " That is Exercise 1's gradient: p is σ(Xw), not Xw."
        return _wrong(msg)
    return _ok("`logistic_grad` matches nudge-and-measure. Same shape as Exercise 1's gradient: `X.T @ (prediction − target)`.")


# ---------- Part 2 ----------


def check_collapse(collapse: Callable[..., tuple[np.ndarray, np.ndarray]]) -> mo.Html:
    """Check that two linear layers fold into one, weights and biases."""
    rng = np.random.default_rng(0)
    for d, h, k in ((3, 3, 3), (2, 8, 1), (5, 4, 2)):
        W1, b1, W2, b2 = rng.normal(size=(d, h)), rng.normal(size=h), rng.normal(size=(h, k)), rng.normal(size=k)
        X = rng.normal(size=(6, d))
        out, problem = _call("collapse", collapse, W1, b1, W2, b2)
        if problem:
            return problem
        if not (isinstance(out, tuple) and len(out) == 2):
            return _wrong("`collapse` should return a pair: `(W, b)`.")
        W, b = out
        where = f"With `W1` {d}×{h} and `W2` {h}×{k}"
        if d == h == k and _close(W, W2 @ W1):
            return _wrong(f"{where}, your `W` is `W2 @ W1`. Rows flow left to right: `X @ W1 @ W2`, so the single matrix is `W1 @ W2`.")
        if np.shape(W) != (d, k):
            return _wrong(f"{where}, `W` should be {d}×{k} (inputs × outputs). Yours is {_shape(W)}.")
        if not _close(W, W1 @ W2):
            return _wrong(f"{where}, `X @ W` doesn't match `X @ W1 @ W2`.")
        if np.shape(b) != (k,):
            return _wrong(f"{where}, `b` should have {k} entries, one per output. Yours has shape {_shape(b)}.")
        if _close(b, b2):
            return _wrong("Your `b` is just `b2`. `b1` is added before `W2`, so it goes through `W2` too.")
        if not _close(X @ np.asarray(W) + np.asarray(b), (X @ W1 + b1) @ W2 + b2):
            return _wrong(f"{where}, `W` is right but `X @ W + b` doesn't match `(X @ W1 + b1) @ W2 + b2`. Check `b`.")
    return _ok(
        "`collapse` works: two layers, one matrix, the same outputs for every input. "
        "Fold it over ten layers and you still have one matrix, which is why the boundary above never bends."
    )


# ---------- Part 3 ----------


def check_forward(forward: Callable[[np.ndarray, Params], tuple[np.ndarray, np.ndarray, np.ndarray]]) -> mo.Html:
    """Check the forward pass of the 2-layer network."""
    rng = np.random.default_rng(1)
    for n, d, h, k in ((5, 3, 4, 2), (7, 2, 6, 1)):
        X = rng.normal(size=(n, d))
        params = {"W1": rng.normal(size=(d, h)), "b1": rng.normal(size=h), "W2": rng.normal(size=(h, k)), "b2": rng.normal(size=k)}
        out, problem = _call("forward", forward, X, params)
        if problem:
            return problem
        if not (isinstance(out, tuple) and len(out) == 3):
            return _wrong("`forward` should return three arrays: `(Z1, A1, Z2)`.")
        Z1, A1, Z2 = out
        eZ1 = X @ params["W1"] + params["b1"]
        eA1 = np.maximum(0.0, eZ1)
        eZ2 = eA1 @ params["W2"] + params["b2"]
        where = f"With `X` {n}×{d}, `W1` {d}×{h}, `W2` {h}×{k}"
        if np.shape(Z1) != eZ1.shape:
            return _wrong(f"{where}: `Z1` should be {n}×{h} (one row per example, one column per hidden unit). Yours is {_shape(Z1)}.")
        if _close(Z1, X @ params["W1"]):
            return _wrong("`Z1` is missing `b1`.")
        if not _close(Z1, eZ1):
            return _wrong(f"{where}: `Z1` should be `X @ W1 + b1`. Yours doesn't match.")
        if _close(A1, eZ1):
            return _wrong("`A1` equals `Z1`: the relu is missing, so this is still a linear model.")
        if _close(A1, np.tanh(eZ1)):
            return _wrong("`A1` is tanh(Z1). That's a fine activation, but this network uses relu so the later parts line up.")
        if not _close(A1, eA1):
            return _wrong("`A1` should be relu(Z1): every negative entry replaced by 0, the rest unchanged.")
        if np.shape(Z2) != eZ2.shape:
            return _wrong(f"{where}: `Z2` should be {n}×{k}. Yours is {_shape(Z2)}.")
        if _close(Z2, eZ1 @ params["W2"] + params["b2"]):
            return _wrong("`Z2` was computed from `Z1`. The second layer reads the activations `A1`.")
        if _close(Z2, provided._output(eZ2)):
            return _wrong("`Z2` looks like probabilities. Return the raw scores; the sigmoid or softmax is applied outside `forward`.")
        if not _close(Z2, eZ2):
            return _wrong(f"{where}: `Z2` should be `A1 @ W2 + b2`. Yours doesn't match.")
    return _ok("`forward` works: scores in, a fold, scores out. `Z1` and `A1` are returned because backprop needs them.")


# ---------- Part 4 ----------


def check_backward(backward: Callable[..., Params]) -> mo.Html:
    """Compare each of the learner's four gradients with nudge-and-measure."""
    rng = np.random.default_rng(2)
    for n, d, h, k in ((6, 3, 5, 2), (8, 2, 4, 1)):
        X = rng.normal(size=(n, d))
        params = {"W1": rng.normal(size=(d, h)), "b1": rng.normal(size=h), "W2": rng.normal(size=(h, k)), "b2": rng.normal(size=k)}
        Y = provided.one_hot(rng.integers(0, k, n), k) if k > 1 else rng.integers(0, 2, (n, 1)).astype(float)
        Z1 = X @ params["W1"] + params["b1"]
        A1 = np.maximum(0.0, Z1)
        D2 = (provided._output(A1 @ params["W2"] + params["b2"]) - Y) / n
        grads, problem = _call("backward", backward, X, Z1, A1, D2, params)
        if problem:
            return problem
        if not isinstance(grads, dict) or set(grads) != {"W1", "b1", "W2", "b2"}:
            return _wrong('`backward` should return a dict with exactly the keys `"W1"`, `"b1"`, `"W2"`, `"b2"`.')
        expected = provided.numeric_grads(lambda q: provided.two_layer_loss(X, Y, q), copy.deepcopy(params))
        D1_no_mask = D2 @ params["W2"].T
        for name in ("W2", "b2", "W1", "b1"):
            got, want = grads[name], expected[name]
            if _close(got, want, tol=1e-5):
                continue
            msg = f'`grads["{name}"]` doesn\'t match nudge-and-measure (network {d} → {h} → {k}, {n} rows).'
            if np.shape(got) != want.shape:
                msg = f'`grads["{name}"]` has shape {_shape(got)}. It must have the shape of `{name}`: {_shape(want)}.'
                if name.startswith("b") and np.shape(got) == ():
                    msg += " Sum over the rows only (`axis=0`), so one number per column is left."
                elif np.shape(got) == want.T.shape:
                    msg += " It's transposed: the layer's *input* is the one that gets `.T`."
            elif name == "W1" and _close(got, X.T @ D1_no_mask, tol=1e-5):
                msg += " You sent the error back through `W2.T` but skipped ⊙ relu′(Z1): units that were off (Z1 ≤ 0) pass no error back."
            elif name == "b1" and _close(got, D1_no_mask.sum(axis=0), tol=1e-5):
                msg += " The ⊙ relu′(Z1) mask is missing from Δ₁."
            elif _close(got, -want, tol=1e-5):
                msg += " The sign is flipped."
            elif _close(got, want * n, tol=1e-5) or _close(got, want / n, tol=1e-5):
                msg += (
                    " It's off by a factor of n. Add up the rows of the delta, don't average them: `D2` already includes the 1/n."
                    if name.startswith("b")
                    else " It's off by a factor of n. `D2` already includes the 1/n, so don't divide again."
                )
            else:
                msg += f" First entries: yours `{_show(np.ravel(got)[:3])}`, expected about `{_show(np.ravel(want)[:3])}`."
            if name in ("W1", "b1"):
                msg += " (`W2` and `b2` are right, so the problem is in Δ₁ or after it.)"
            return _wrong(msg)
    return _ok(
        "`backward` matches nudge-and-measure for all four arrays, with one output and with several. "
        "That's backprop: two matrix products going forward, two going back."
    )


# ---------- Part 5 ----------


def check_init_params(init_params: Callable[..., Params]) -> mo.Html:
    """Check shapes, zero biases, and that weights are random with the right spread."""
    d, h, k, scale = 50, 60, 10, 0.1
    params, problem = _call("init_params", init_params, d, h, k, scale, np.random.default_rng(0))
    if problem:
        return problem
    if not isinstance(params, dict) or set(params) != {"W1", "b1", "W2", "b2"}:
        return _wrong('`init_params` should return a dict with exactly the keys `"W1"`, `"b1"`, `"W2"`, `"b2"`.')
    shapes = {"W1": (d, h), "b1": (h,), "W2": (h, k), "b2": (k,)}
    for name, shape in shapes.items():
        if np.shape(params[name]) != shape:
            want = "×".join(map(str, shape))
            return _wrong(f"With d={d}, hidden={h}, k={k}: `{name}` should have shape {want}. Yours is {_shape(params[name])}.")
        if not np.issubdtype(np.asarray(params[name]).dtype, np.floating):
            return _wrong(f"`{name}` holds integers. Use floats (`np.zeros` gives floats), or the update `params -= lr * grads` will fail.")
    for name in ("b1", "b2"):
        if np.any(params[name] != 0):
            return _wrong(f"`{name}` should start at zero. Only the weights need to be random.")
    for name in ("W1", "W2"):
        W = np.asarray(params[name])
        if np.ptp(W) == 0:
            return _wrong(f"Every entry of `{name}` is the same number, so every hidden unit starts identical. Draw them with `rng.normal`.")
        if abs(W.std() - scale) > 0.2 * scale:
            hint = " 𝒩(0, s²) is written with the variance, but `rng.normal` takes the standard deviation s." if abs(W.std() - scale**2) < 0.2 * scale**2 else ""
            return _wrong(f"With `scale={scale}` the entries of `{name}` should have standard deviation about {scale}. Yours is `{W.std():.3g}`.{hint}")
        if abs(W.mean()) > 0.2 * scale:
            return _wrong(f"The entries of `{name}` should average about 0. Yours average `{W.mean():.3g}`.")
    again, problem = _call("init_params", init_params, d, h, k, scale, np.random.default_rng(0))
    if problem:
        return problem
    if not _close(again["W1"], params["W1"]):
        return _wrong("Two calls with identically seeded `rng`s gave different weights. Draw from the `rng` that's passed in, not `np.random`.")
    return _ok("`init_params` works: zero biases, and weights drawn from 𝒩(0, scale²) so no two hidden units start the same.")


# ---------- Part 6 ----------


def check_softmax(softmax: Callable[[np.ndarray], np.ndarray]) -> mo.Html:
    """Check softmax row by row, including scores large enough to overflow."""
    Z = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [-1.0, 4.0, 0.5]])
    expected = provided._softmax(Z)
    got, problem = _call("softmax", softmax, Z)
    if problem:
        return problem
    if np.shape(got) != Z.shape:
        return _wrong(f"`softmax` of a 3×3 matrix should be 3×3. Yours is {_shape(got)}.")
    got = np.asarray(got, float)
    if not _close(got, expected):
        if np.allclose(got.sum(axis=0), 1) and not np.allclose(got.sum(axis=1), 1):
            return _wrong("Your *columns* add up to 1. Each *row* is one example, so normalise along `axis=1`.")
        if np.isclose(got.sum(), 1):
            return _wrong("The whole matrix adds up to 1. Each row should add up to 1 on its own: use `axis=1, keepdims=True`.")
        return _wrong(f"`softmax([[1, 2, 3]])` should be `{_show(expected[0])}`. Yours is `{_show(got[0])}`.")
    big = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, 0.0, 1000.0]])
    got_big, problem = _call("softmax", softmax, big)
    if problem:
        return problem
    if not np.all(np.isfinite(np.asarray(got_big, float))):
        return _wrong(
            f"`softmax([[1000, 1001, 1002]])` returned `{_show(np.asarray(got_big)[0])}`: e^1000 overflows. "
            "Subtract each row's largest score before `np.exp`; the answer doesn't change."
        )
    if not _close(got_big, provided._softmax(big)):
        return _wrong(f"`softmax([[1000, 1001, 1002]])` should equal `softmax([[1, 2, 3]])` = `{_show(expected[0])}`. Yours is `{_show(np.asarray(got_big)[0])}`.")
    return _ok("`softmax` works: every row adds up to 1, and scores of 1000 don't overflow.")


def check_cross_entropy(cross_entropy: Callable[[np.ndarray, np.ndarray], float]) -> mo.Html:
    """Check cross-entropy with integer labels."""
    P = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.25, 0.25, 0.5]])
    y = np.array([0, 1, 0])
    expected = float(-(np.log(0.7) + np.log(0.8) + np.log(0.25)) / 3)
    got, problem = _call("cross_entropy", cross_entropy, P, y)
    if problem:
        return problem
    call = "`cross_entropy(P, y=[0, 1, 0])` on the 3×3 test matrix"
    if np.shape(got) != ():
        return _wrong(f"{call} returned shape {_shape(got)}. It should be one number. (`P[:, y]` picks whole columns; you want one entry per row.)")
    if _close(got, -expected):
        return _wrong(f"{call} returned `{_show(got)}`, a negative loss. The formula starts with a minus sign.")
    if _close(got, 3 * expected):
        return _wrong(f"{call} returned `{_show(got)}`. That's the sum over rows; the formula has 1/n in front.")
    if _close(got, -np.log(P[:, y]).mean()):
        return _wrong(f"{call} returned `{_show(got)}`. `P[:, y]` picks whole columns (an n×n array). You want one entry per row: `P[i, y[i]]`.")
    if _close(got, -np.log(P).mean()) or _close(got, -np.log(P).sum(axis=1).mean()):
        return _wrong(f"{call} returned `{_show(got)}`. You used every entry of `P`. Only the true class's probability counts: `P[i, y[i]]`.")
    if not _close(got, expected):
        return _wrong(f"{call} returned `{_show(got)}`, expected `{_show(expected)}`.")
    return _ok(f"`cross_entropy` works. A model that guesses 1/10 for every digit scores `log 10 = {np.log(10):.2f}`. Remember that number.")


# ---------- Part 7 ----------


def check_minibatches(minibatches: Callable[..., Any]) -> mo.Html:
    """Check that the batches are shuffled, the right size, and cover every row exactly once."""
    rng = np.random.default_rng(0)
    out, problem = _call("minibatches", lambda n, b: list(minibatches(n, b, rng)), 50, 8)
    if problem:
        return problem
    try:
        batches = [np.asarray(b) for b in out]
        sizes = [len(b) for b in batches]
        everything = np.concatenate(batches)
    except (TypeError, ValueError):
        return _wrong("`minibatches` should yield (or return a list of) 1-D arrays of row indices.")
    if not np.issubdtype(everything.dtype, np.integer):
        return _wrong("The batches should hold integer row indices, so `X[idx]` works.")
    if len(everything) < 50 and len(set(everything.tolist())) == len(everything) and set(sizes) == {8}:
        return _wrong(f"With n=50 and batch_size=8 you returned {len(sizes)} full batches, {len(everything)} rows. The last 2 rows need a (smaller) batch too.")
    if sorted(everything.tolist()) != list(range(50)):
        return _wrong(f"With n=50, the batches together should contain each of 0..49 exactly once. Yours contain {len(everything)} indices, {len(set(everything.tolist()))} distinct.")
    if sizes != [8] * 6 + [2]:
        return _wrong(f"With n=50 and batch_size=8, the batch sizes should be six 8s and a final 2. Yours: `{sizes}`.")
    if everything.tolist() == list(range(50)):
        return _wrong("The rows come out in their original order. Shuffle first (`rng.permutation(n)`), or every epoch sees the same batches.")
    second, problem = _call("minibatches", lambda n, b: list(minibatches(n, b, rng)), 50, 8)
    if problem:
        return problem
    if np.concatenate([np.asarray(b) for b in second]).tolist() == everything.tolist():
        return _wrong("Two calls gave the same order. Use the `rng` that's passed in, so each epoch is shuffled differently.")
    exact, problem = _call("minibatches", lambda n, b: list(minibatches(n, b, rng)), 12, 4)
    if problem:
        return problem
    if [len(b) for b in exact] != [4, 4, 4]:
        return _wrong(f"With n=12 and batch_size=4 there should be exactly three batches of 4. Yours: `{[len(b) for b in exact]}`.")
    return _ok("`minibatches` works: every row once per epoch, in a new random order each time.")
