# Exercise 2 · Support vector machines

Point least squares at a yes/no question, watch it fail, and build the fix by hand: the margin, the hinge loss, a linear SVM trained by gradient steps, then kernels for boundaries that aren't straight. Each part opens with something that breaks. Every formula comes with a table that reads it out as numpy.

**Start:** open this folder in Claude Code and say "start the lesson".
(By hand: `uvx marimo edit --sandbox --watch lesson.py`)

| Part | The wall | You write |
|---|---|---|
| 1. Least squares as a classifier | Moving easy points farther away makes the fit misclassify 21 of 100 | (diagram and quiz) |
| 2. What a boundary is | The boundary with zero mistakes has the larger squared error | `signed_distance` |
| 3. The margin and the hinge loss | Many boundaries score 100%; overlapping classes have no perfect one | `hinge_loss`, `hinge_grad`, `fit_svm` |
| 4. When no line works | A linear SVM gets 59% on circles | `lift` |
| 5. The kernel | The feature that fixed circles does nothing for moons | `rbf_kernel`, `kernel_decision` |
| 6. Choosing the kernel width | 100% on training points, 69% on fresh ones | `train_val_split` |
| 7. Real data: is it a 3? | Always answering "no" is 89.8% accurate; the kernel matrix for 60,000 rows is 28.8 GB | `precision_recall` |

It ends on three things an SVM can't do (scale, learn its features, give a probability), which is where Exercise 3 starts.

**Files**
- `lesson.py`: the notebook
- `viz.py`: the diagrams
- `checks.py`: the checks under each exercise and the quiz helper (reading it spoils some answers)
- `tools.py`: provided code: the datasets, `fit_normal` from Exercise 1, and the kernel trainer
- `CLAUDE.md`: tutor rules so Claude gives hints instead of answers

Data: 2D toy sets generated with scikit-learn, and its bundled 8×8 digits (1,797 images, no download).
