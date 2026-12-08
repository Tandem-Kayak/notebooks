"""Data and experiment helpers for housing.py.

These set up each experiment so the notebook cells stay short. The functions
you write in the notebook are passed in as arguments.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import fetch_california_housing

MEANINGS = {
    "MedInc": "median income, in $10,000s",
    "HouseAge": "median house age, in years",
    "AveRooms": "rooms per household",
    "AveBedrms": "bedrooms per household",
    "Population": "people in the district",
    "AveOccup": "people per household",
    "Latitude": "degrees north",
    "Longitude": "degrees east (negative in California)",
}


@dataclass(frozen=True)
class Housing:
    """The California housing data: one row per census district (1990)."""

    X: np.ndarray  # n×8 features, in their original units
    y: np.ndarray  # median house value, in $100,000s
    names: list[str]
    Z: np.ndarray  # X with every column shifted to mean 0 and scaled to standard deviation 1


def load_housing() -> Housing:
    """Load the data. The first call downloads about 0.4 MB and caches it."""
    raw = fetch_california_housing()
    X = np.asarray(raw.data, float)
    return Housing(X=X, y=np.asarray(raw.target, float), names=list(raw.feature_names), Z=(X - X.mean(axis=0)) / X.std(axis=0))


def describe(h: Housing) -> str:
    """Markdown table: one row per feature with its meaning, mean and standard deviation."""
    rows = [
        f"| {j} | `{name}` | {MEANINGS[name]} | {h.X[:, j].mean():,.2f} | {h.X[:, j].std():,.2f} |"
        for j, name in enumerate(h.names)
    ]
    return "\n".join(["| column `j` | name | meaning | mean | standard deviation |", "|---|---|---|---|---|", *rows])


def add_twin(Z: np.ndarray, noise: float, seed: int = 0) -> np.ndarray:
    """Return Z with a ninth column: column 0 plus measurement noise, rescaled to mean 0 and std 1."""
    twin = Z[:, 0] + noise * np.random.default_rng(seed).normal(size=len(Z))
    return np.column_stack([Z, (twin - twin.mean()) / twin.std()])


def resampled_weights(
    A: np.ndarray,
    y: np.ndarray,
    fit: Callable[[np.ndarray, np.ndarray], np.ndarray],
    rows: int = 2000,
    repeats: int = 30,
    seed: int = 0,
) -> np.ndarray:
    """Fit on `repeats` random samples of `rows` rows. Return one weight vector per row of the result."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(repeats):
        idx = rng.choice(len(A), rows, replace=True)
        out.append(np.asarray(fit(A[idx], y[idx] - y[idx].mean()), float))
    return np.array(out)


@dataclass(frozen=True)
class PolyData:
    """One feature (income, scaled to −1…1) for 30 training districts and 5,000 test districts."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def poly_setup(h: Housing, n_train: int = 30, n_test: int = 5000, seed: int = 0) -> PolyData:
    """Pick the districts. Test districts are kept only if their income is inside the training range."""
    x, y = h.X[:, 0], h.y
    idx = np.random.default_rng(seed).permutation(len(x))
    train, test = idx[:n_train], idx[n_train : n_train + n_test]
    lo, hi = x[train].min(), x[train].max()
    test = test[(x[test] >= lo) & (x[test] <= hi)]

    def scale(v: np.ndarray) -> np.ndarray:
        return 2 * (v - lo) / (hi - lo) - 1

    return PolyData(scale(x[train]), y[train], scale(x[test]), y[test])


def poly_fit_errors(p: PolyData, degree: int) -> tuple[np.ndarray, float, float]:
    """Least-squares polynomial of the given degree. Return (coefficients, train MSE, test MSE)."""
    coef = np.linalg.lstsq(np.polynomial.polynomial.polyvander(p.x_train, degree), p.y_train, rcond=None)[0]
    return coef, _poly_mse(coef, p.x_train, p.y_train), _poly_mse(coef, p.x_test, p.y_test)


def poly_eval(coef: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate the polynomial with coefficients coef (lowest power first) at x."""
    return np.polynomial.polynomial.polyval(x, coef)


def _poly_mse(coef: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    return float(((poly_eval(coef, x) - y) ** 2).mean())
