"""Checks for the linear regression lesson.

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
        return str(np.round(np.asarray(v, dtype=float), 3).tolist())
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
    """Feedback for a multiple-choice notation question."""
    if choice is None:
        return mo.callout(mo.md("Pick one."), kind="neutral")
    if choice == correct:
        return _ok(explain[correct])
    return _wrong(explain[choice])


# ---------- Part 2 ----------


def check_matvec(matvec: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> mo.Html:
    """Check matrix-times-vector, including a non-square matrix."""
    cases = [
        ((np.array([[2.0, 0.0], [0.0, 3.0]]), np.array([1.0, 1.0])), [2.0, 3.0]),
        ((np.array([[0.0, -1.0], [1.0, 0.0]]), np.array([1.0, 0.0])), [0.0, 1.0]),
        ((np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([2.0, 3.0])), [5.0, 3.0]),
        ((np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), np.array([1.0, -1.0])), [-1.0, -1.0, -1.0]),
    ]
    return _run_cases("matvec", matvec, cases) or _ok(
        "`matvec` works, including the 3×2 case, which takes a 2D vector to 3D. Hold on to that for Part 4."
    )


# ---------- Part 3 ----------


def check_dot(dot: Callable[[Any, Any], float]) -> mo.Html:
    """Check the dot product."""
    cases = [
        (([1.0, 2.0], [3.0, 4.0]), 11.0),
        (([1.0, 0.0, -2.0], [3.0, 5.0, 1.0]), 1.0),
        (([2.0, -1.0], [1.0, 2.0]), 0.0),
    ]
    return _run_cases("dot", dot, cases) or _ok(
        "`dot` works. Notice `dot([2, -1], [1, 2]) = 0`: those two vectors are perpendicular. That fact comes back in Part 6."
    )


# ---------- Part 4 ----------


def check_predict(predict: Callable[[np.ndarray, np.ndarray], np.ndarray], X: np.ndarray) -> mo.Html:
    """Check predictions for a few weight vectors."""
    small = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    cases = [
        ((small, np.array([1.0, 2.0])), [1.0, 3.0, 5.0]),
        ((small, np.array([0.0, -1.0])), [0.0, -1.0, -2.0]),
        ((X, np.array([1.5, 0.8])), X @ np.array([1.5, 0.8])),
    ]
    return _run_cases("predict", predict, cases) or _ok(
        f"`predict` works: one prediction per data point ({len(X)} of them)."
    )


def check_mse(mse: Callable[[np.ndarray, np.ndarray], float]) -> mo.Html:
    """Check mean squared error, with hints for common slips."""
    a, b = np.array([1.0, 2.0]), np.array([2.0, 4.0])
    got, problem = _call("mse", mse, a, b)
    if problem:
        return problem
    if _close(got, 5.0):
        return _wrong("`mse([1, 2], [2, 4])` returned `5`. That's the *sum* of squared errors; MSE is the *mean*.")
    if _close(got, np.sqrt(2.5)):
        return _wrong("`mse([1, 2], [2, 4])` returned `1.58`. That's the *root* of the MSE; leave off the square root.")
    cases = [
        ((a, b), 2.5),
        ((np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])), 0.0),
        ((np.array([0.0, 0.0, 0.0, 0.0]), np.array([1.0, -1.0, 2.0, -2.0])), 2.5),
    ]
    return _run_cases("mse", mse, cases) or _ok("`mse` works. Now drag the sliders below and try to get it as low as you can.")


# ---------- Part 5 ----------


def _numeric_gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Estimate the gradient of the MSE by nudging each weight."""
    def loss(v: np.ndarray) -> float:
        return float(((X @ v - y) ** 2).mean())

    return np.array([(loss(w + h * e) - loss(w - h * e)) / (2 * h) for e in np.eye(len(w))])


def check_gradient(gradient: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray], X: np.ndarray, y: np.ndarray) -> mo.Html:
    """Compare the learner's gradient with a numerical estimate."""
    for w in (np.array([0.0, 0.0]), np.array([1.0, -0.5]), np.array([3.0, 2.0])):
        got, problem = _call("gradient", gradient, X, y, w)
        if problem:
            return problem
        expected = _numeric_gradient(X, y, w)
        if _close(got, expected, tol=1e-4):
            continue
        msg = (
            f"At `w = {_show(w)}`, `gradient` returned `{_show(got)}`. "
            f"Nudging each weight a tiny bit and watching the loss says it should be about `{_show(expected)}`."
        )
        if _close(got, expected / 2, tol=1e-4):
            msg += " You're off by exactly a factor of 2."
        elif _close(got, -expected, tol=1e-4):
            msg += " You have the sign flipped."
        elif _close(got, expected * len(y) / 2, tol=1e-4) or _close(got, expected * len(y), tol=1e-4):
            msg += f" You're off by a factor related to the number of points ({len(y)})."
        return _wrong(msg)
    return _ok("`gradient` matches the numerical estimate.")


def check_fit_gd(fit_gd: Callable[..., tuple[np.ndarray, list[np.ndarray]]], X: np.ndarray, y: np.ndarray) -> mo.Html:
    """Check that gradient descent starts at zero, keeps its history, and reaches the best fit."""
    out, problem = _call("fit_gd", fit_gd, X, y, 0.05, 2000)
    if problem:
        return problem
    if not (isinstance(out, tuple) and len(out) == 2):
        return _wrong("`fit_gd` should return a pair: `(w, history)`.")
    w, history = out
    if len(history) != 2001:
        return _wrong(f"With `steps=2000`, `history` should have 2001 entries (the start plus one per step). It has {len(history)}.")
    if not _close(history[0], [0.0, 0.0]):
        return _wrong(f"`history[0]` should be the starting point `[0, 0]`. It's `{_show(history[0])}`.")
    best = np.linalg.lstsq(X, y, rcond=None)[0]
    if not _close(w, best, tol=1e-3):
        return _wrong(f"After 2000 steps with `lr=0.05`, `w` is `{_show(w)}`, but the best fit is about `{_show(best)}`.")
    return _ok(f"`fit_gd` finds the best fit: `w = {_show(w)}`. Play with the learning rate below.")


# ---------- Part 6 ----------


def check_fit_normal(fit_normal: Callable[[np.ndarray, np.ndarray], np.ndarray], X: np.ndarray, y: np.ndarray) -> mo.Html:
    """Check the one-shot solution and show that the residual is perpendicular to both columns."""
    got, problem = _call("fit_normal", fit_normal, X, y)
    if problem:
        return problem
    best = np.linalg.lstsq(X, y, rcond=None)[0]
    if not _close(got, best, tol=1e-6):
        return _wrong(f"`fit_normal` returned `{_show(got)}`, but the best fit is `{_show(best)}`.")
    r = y - X @ np.asarray(got, float)
    return _ok(
        f"`fit_normal` returns `{_show(got)}` in one step, the same answer gradient descent crawled toward. "
        f"Residual · column 1 = `{r @ X[:, 0]:.1e}`, residual · column 2 = `{r @ X[:, 1]:.1e}`: both zero, so perpendicular."
    )


# ---------- housing.py ----------


def check_condition_number(condition_number: Callable[[np.ndarray], float]) -> mo.Html:
    """Check λ_max / λ_min of XᵀX / n."""
    A = np.array([[2.0, 0.0], [0.0, 1.0], [-2.0, 0.0], [0.0, -1.0]])  # S = diag(2, 0.5)
    got, problem = _call("condition_number", condition_number, A)
    if problem:
        return problem
    if _close(got, 2.0):
        return _wrong("For the 4×2 test matrix `condition_number` returned `2`, expected `4`. Take the eigenvalues of `X.T @ X / n`, not of `X` or its singular values.")
    if _close(got, 0.25):
        return _wrong("`condition_number` returned `0.25`, expected `4`. It's largest over smallest.")
    rng = np.random.default_rng(1)
    B = rng.normal(size=(50, 3)) * np.array([1.0, 10.0, 100.0])
    lam = np.linalg.eigvalsh(B.T @ B / 50)
    cases = [((A,), 4.0), ((B,), lam[-1] / lam[0])]
    return _run_cases("condition_number", condition_number, cases) or _ok("`condition_number` works.")


def check_standardize(standardize: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]) -> mo.Html:
    """Check that each column ends up with mean 0 and standard deviation 1."""
    X = np.array([[1.0, 100.0], [2.0, 300.0], [3.0, 500.0], [6.0, 700.0]])
    out, problem = _call("standardize", standardize, X)
    if problem:
        return problem
    if not (isinstance(out, tuple) and len(out) == 3):
        return _wrong("`standardize` should return three things: `(Z, mu, sigma)`.")
    Z, mu, sigma = (np.asarray(v, float) for v in out)
    if Z.shape != X.shape:
        return _wrong(f"`Z` should have the same shape as `X`, {X.shape}. It has shape {Z.shape}.")
    if mu.shape != (2,) or sigma.shape != (2,):
        return _wrong("`mu` and `sigma` should each have one entry per column. Did you forget `axis=0`?")
    if not _close(mu, X.mean(axis=0)):
        return _wrong(f"`mu` is `{_show(mu)}`, expected the column means `{_show(X.mean(axis=0))}`.")
    if not _close(sigma, X.std(axis=0)):
        return _wrong(f"`sigma` is `{_show(sigma)}`, expected the column standard deviations `{_show(X.std(axis=0))}`.")
    if not (_close(Z.mean(axis=0), [0, 0]) and _close(Z.std(axis=0), [1, 1])):
        return _wrong(f"The columns of `Z` should have mean 0 and standard deviation 1. They have means `{_show(Z.mean(axis=0))}` and standard deviations `{_show(Z.std(axis=0))}`.")
    return _ok("`standardize` works: every column of `Z` has mean 0 and standard deviation 1.")


def check_fit_ridge(fit_ridge: Callable[[np.ndarray, np.ndarray, float], np.ndarray]) -> mo.Html:
    """Check the ridge solution, with hints for the usual slips."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.1 * rng.normal(size=40)
    n, d = X.shape
    for alpha in (0.0, 0.1, 5.0):
        got, problem = _call("fit_ridge", fit_ridge, X, y, alpha)
        if problem:
            return problem
        expected = np.linalg.solve(X.T @ X / n + alpha * np.eye(d), X.T @ y / n)
        if _close(got, expected):
            continue
        msg = f"With `alpha = {alpha}`, `fit_ridge` returned `{_show(got)}`, expected `{_show(expected)}`."
        if _close(got, np.linalg.solve(X.T @ X + alpha * np.eye(d), X.T @ y)):
            msg += " You left out the `1/n`: the formula uses `X.T @ X / n` and `X.T @ y / n`."
        elif _close(got, np.linalg.solve(X.T @ X / n, X.T @ y / n)):
            msg += " That's the plain least-squares answer: `alpha` isn't being used."
        return _wrong(msg)
    return _ok("`fit_ridge` works. With `alpha = 0` it is `fit_normal`; larger `alpha` pulls the weights toward 0.")


def check_split(train_test_split: Callable[[int, float, int], tuple[np.ndarray, np.ndarray]]) -> mo.Html:
    """Check that the split is shuffled, disjoint, complete and repeatable."""
    out, problem = _call("train_test_split", train_test_split, 100, 0.2, 0)
    if problem:
        return problem
    if not (isinstance(out, tuple) and len(out) == 2):
        return _wrong("`train_test_split` should return a pair: `(train_idx, test_idx)`.")
    train, test = (np.asarray(v) for v in out)
    if len(test) != 20 or len(train) != 80:
        return _wrong(f"With `n=100` and `test_fraction=0.2`, expected 80 train and 20 test indices. Got {len(train)} and {len(test)}.")
    if sorted(np.concatenate([train, test]).tolist()) != list(range(100)):
        return _wrong("Every index from 0 to n−1 should appear exactly once, in either `train_idx` or `test_idx`.")
    if np.array_equal(np.sort(test), np.arange(80, 100)) or np.array_equal(np.sort(test), np.arange(20)):
        return _wrong("The test set is just one end of the data. Shuffle the indices first: real data is often sorted.")
    again, _ = _call("train_test_split", train_test_split, 100, 0.2, 0)
    other, _ = _call("train_test_split", train_test_split, 100, 0.2, 1)
    if not np.array_equal(np.asarray(again[1]), test):
        return _wrong("The same `seed` should give the same split every time. Use `np.random.default_rng(seed)`.")
    if np.array_equal(np.asarray(other[1]), test):
        return _wrong("A different `seed` should give a different split.")
    return _ok("`train_test_split` works: shuffled, no overlap, and repeatable for a given seed.")


def check_poly_features(poly_features: Callable[[np.ndarray, int], np.ndarray]) -> mo.Html:
    """Check the matrix of powers."""
    x = np.array([2.0, -1.0, 0.5])
    cases = [
        ((x, 1), np.column_stack([np.ones(3), x])),
        ((x, 3), np.column_stack([np.ones(3), x, x**2, x**3])),
    ]
    got, problem = _call("poly_features", poly_features, x, 3)
    if problem:
        return problem
    g = np.asarray(got, float)
    if g.shape == (3, 3):
        return _wrong("With `degree=3` the result should have 4 columns: powers 0, 1, 2 and 3. You have 3.")
    if g.shape == (3, 4) and _close(g[:, ::-1], cases[1][1]):
        return _wrong("The columns are in the reverse order. Column `k` should be `x ** k`, starting with the ones.")
    return _run_cases("poly_features", poly_features, cases) or _ok("`poly_features` works: column `k` is `x ** k`.")
