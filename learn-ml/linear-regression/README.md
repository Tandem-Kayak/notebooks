# Exercise 1: linear regression

Code linear regression by hand, then run it on real data and fix the three ways it breaks. Each formula comes with a table that maps its symbols to numpy.

**Start:** open this folder in Claude Code and say "start the lesson". When that's done, say "start the housing notebook".
(By hand: `uvx marimo edit --sandbox --watch lesson.py`, then the same with `housing.py`.)

## `lesson.py`: from vectors to the normal equation

| Part | Picture (3Blue1Brown) | Notation | You write |
|---|---|---|---|
| 1. Vectors and span | Ch 1–2 | | (diagram only) |
| 2. Matrices are transformations | Ch 3–4 | Σ, subscripts, ℝ^(m×n) | `matvec` |
| 3. Dot products | Ch 9 | a·b, aᵀb, ‖a‖ | `dot` |
| 4. Linear regression is a matrix | Ch 8 | ŷ = Xw, L(w) | `predict`, `mse` |
| 5. Gradient descent | | ∂L/∂wⱼ, ∇L, η | `gradient`, `fit_gd` |
| 6. Projection | Ch 7, 9 | Xᵀ, the normal equation | `fit_normal` |

## `housing.py`: three walls on the California housing data

| Part | The wall | Math that fixes it | You write |
|---|---|---|---|
| 1 | Gradient descent blows up or crawls on raw features | Eigenvalues of XᵀX/n, the condition number, standardization | `condition_number`, `standardize` |
| 2 | Two near-identical features make the weights swing from sample to sample | The variance of an estimate, ridge | `fit_ridge` |
| 3 | A degree-12 polynomial fits 30 points better and predicts far worse | The noise model, likelihood, expected error on new data | `train_test_split`, `poly_features` |
| 4 | All together | | (uses your functions) |

**Files**
- `lesson.py`, `housing.py`: the notebooks
- `viz.py`: the diagrams
- `checks.py`: the checks under each exercise (reading it spoils some answers)
- `linreg.py`: the functions from `lesson.py`, so `housing.py` stands alone (reading it spoils `lesson.py`)
- `data.py`: loads the data and sets up the experiments
- `CLAUDE.md`: tutor rules so Claude gives hints instead of answers
