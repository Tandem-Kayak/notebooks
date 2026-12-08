"""Provided code for the SVM lesson: the datasets, `fit_normal` from Exercise 1, small scoring helpers,
and the kernel trainer used from Part 5 on.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits, make_blobs, make_circles, make_moons

# ---------- from Exercise 1 ----------


def fit_normal(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares weights in one step: solve X.T @ X @ w = X.T @ y."""
    return np.linalg.solve(X.T @ X, X.T @ y)


def fit_least_squares_classifier(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit least squares to ±1 labels. Return (w, b) so that the prediction is sign(X @ w + b)."""
    wb = fit_normal(np.column_stack([X, np.ones(len(X))]), y)
    return wb[:-1], float(wb[-1])


# ---------- scoring helpers ----------


def accuracy(y_pred: np.ndarray, y: np.ndarray) -> float:
    """Fraction of predictions that match the labels."""
    return float((np.asarray(y_pred) == np.asarray(y)).mean())


def linear_accuracy(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    """Accuracy of the linear classifier with weights w and bias b."""
    return accuracy(np.sign(X @ np.asarray(w, float) + b), y)


def count_mistakes(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> int:
    """Number of rows the linear classifier with weights w and bias b gets wrong."""
    return int((np.sign(X @ np.asarray(w, float) + b) != y).sum())


def squared_error(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Per-row squared error (score - label)² of the linear scores against ±1 labels."""
    return (X @ np.asarray(w, float) + b - y) ** 2


# ---------- datasets (labels are always -1.0 or +1.0) ----------


def dragged_blobs(far: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two tall blobs plus 20 easy +1 points pushed `far` units away from the boundary.

    Returns (X, y, easy), where `easy` is a boolean mask marking the 20 easy points.
    """
    rng = np.random.default_rng(0)
    neg = rng.normal([-0.8, 0.0], [0.3, 1.2], (40, 2))
    pos = rng.normal([0.8, 0.0], [0.3, 1.2], (40, 2))
    direction = np.array([np.cos(-0.6), np.sin(-0.6)])
    easy_points = np.array([0.8, 0.0]) + far * direction + rng.normal(0, 0.3, (20, 2))
    X = np.vstack([neg, pos, easy_points])
    y = np.concatenate([-np.ones(40), np.ones(60)])
    easy = np.arange(100) >= 80
    return X, y, easy


def separable_blobs() -> tuple[np.ndarray, np.ndarray]:
    """Two blobs with a clear gap between them."""
    X, labels = make_blobs(n_samples=60, centers=[[-1.5, -0.8], [1.5, 0.8]], cluster_std=0.55, random_state=4)
    return X, 2.0 * labels - 1.0


def overlapping_blobs() -> tuple[np.ndarray, np.ndarray]:
    """Two blobs that overlap: no straight line gets every point right."""
    X, labels = make_blobs(n_samples=80, centers=[[-1.2, -0.6], [1.2, 0.6]], cluster_std=1.0, random_state=3)
    return X, 2.0 * labels - 1.0


def circles() -> tuple[np.ndarray, np.ndarray]:
    """A small disc of +1 points inside a ring of -1 points."""
    X, labels = make_circles(n_samples=120, factor=0.4, noise=0.08, random_state=0)
    return X, 2.0 * labels - 1.0


def moons(n: int = 300, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaved, noisy half-moons. A different seed draws fresh points from the same source."""
    X, labels = make_moons(n_samples=n, noise=0.25, random_state=seed)
    return X, 2.0 * labels - 1.0


def digits() -> tuple[np.ndarray, np.ndarray]:
    """1,797 handwritten digits as 8×8 images, flattened to 64 features scaled to 0..1, with labels 0..9."""
    data = load_digits()
    return data.data / 16.0, data.target


# ---------- the kernel trainer (Part 5) ----------


def fit_kernel_svm(K: np.ndarray, y: np.ndarray, C: float = 1.0, steps: int = 500) -> tuple[np.ndarray, float]:
    """Train a kernel SVM on the n×n kernel matrix K of the training points. Return (alpha, b).

    These are the gradient steps of `fit_svm`, taken on alpha. With w = sum_i alpha_i y_i x_i, the update
    `w = w - lr * (w - C * sum_{i inside the margin} y_i x_i)` becomes, entry by entry,
    `alpha_i = (1 - lr) * alpha_i + lr * C * [i is inside the margin]`. w itself is never built.

    The step size shrinks as 1 / (t + 1), which keeps the kinks of the hinge loss from making it bounce.
    A side effect: alpha_i ends up as C times the fraction of steps on which point i was inside the margin,
    so 0 <= alpha_i <= C.
    """
    n = len(y)
    alpha = np.zeros(n)
    b = 0.0
    for t in range(steps):
        lr = 1.0 / (t + 1)
        inside = y * (K @ (alpha * y) + b) < 1  # same test as in hinge_grad
        alpha = (1 - lr) * alpha + lr * C * inside
        b = b + lr * C * y[inside].sum() / n  # the b step from hinge_grad, scaled down by n
    return alpha, float(b)
