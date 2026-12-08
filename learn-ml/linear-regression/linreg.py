"""The functions from lesson.py, so housing.py stands alone.

(Reading this file gives away the answers to lesson.py.)
"""

from __future__ import annotations

import numpy as np


def add_bias(X: np.ndarray) -> np.ndarray:
    """Return X with a column of ones in front, so w[0] is the intercept."""
    return np.column_stack([np.ones(len(X)), X])


def predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Return one prediction per row of X."""
    return X @ w


def mse(y_hat: np.ndarray, y: np.ndarray) -> float:
    """Return the mean squared error."""
    return float(((y_hat - y) ** 2).mean())


def gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Return the gradient of the MSE with respect to w."""
    return 2 / len(y) * X.T @ (X @ w - y)


def fit_gd(X: np.ndarray, y: np.ndarray, lr: float, steps: int) -> tuple[np.ndarray, list[float]]:
    """Run gradient descent from w = 0. Return (final w, the loss before each step)."""
    w = np.zeros(X.shape[1])
    losses = []
    with np.errstate(all="ignore"):
        for _ in range(steps):
            losses.append(mse(predict(X, w), y))
            w = w - lr * gradient(X, y, w)
    return w, losses


def fit_normal(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the least-squares weights in one step."""
    return np.linalg.solve(X.T @ X, X.T @ y)
