# Learn ML: the four exercises

Each exercise is a marimo notebook you work through by hand with Claude Code beside it. Every part starts with a model that fails in a way you can measure; the math is what fixes it. Every formula comes with a "Read it" table that maps its symbols to numpy.

**Get it**

```
git clone https://github.com/Tandem-Kayak/notebooks
cd notebooks/learn-ml/linear-regression
claude
```

Then say "start the lesson". Each exercise folder has tutor rules that make Claude give hints, not answers.

You write your answers into the notebooks themselves, so work on your own branch (`git switch -c my-name`). Pulling updates to the lessons then won't collide with your work on `main`.

| # | Folder | You build | Math it motivates |
|---|---|---|---|
| 1 | `linear-regression` | Linear regression by gradient descent and by the normal equation, then on California housing | Projection, eigenvalues and conditioning, variance of an estimate, the noise model |
| 2 | `svm` | A linear SVM from its loss, then a kernel SVM | Hyperplanes, norms, inner products, the kernel matrix, validation, precision and recall |
| 3 | `deep-network` | A 2-layer network in numpy with backprop, trained on handwritten digits | Likelihood and cross-entropy, the chain rule as matrix products, minibatch noise |
| 4 | `deep-fix` | Fixes for a 30-layer network that won't train (PyTorch) | Singular values, variance through layers, normalization, skip connections |

Do them in order: each one starts from the wall the previous one ended on.

You need [uv](https://docs.astral.sh/uv/). Nothing else is installed by hand; each notebook lists its own packages.

## Tests

`uv run tests/run.py` runs every notebook twice: untouched (no cell may error) and with the reference solutions in `tests/solutions.py` filled in (every check must turn green). Reading `tests/solutions.py` gives away the answers.
