# Exercise 3 · A classic deep network

Turn scores into probabilities, find out why stacking matrices does nothing, then build a 2-layer network in numpy (backprop included) and train it on handwritten digits. Every part opens with something that fails, and every formula comes with a table that reads it out in numpy.

**Start:** open this folder in Claude Code and say "start the lesson".
(By hand: `uvx marimo edit --sandbox --watch lesson.py`)

| Part | The wall | You write |
|---|---|---|
| 1. From margins to probabilities | An SVM score is not a probability | `sigmoid`, `log_loss`, `logistic_grad` |
| 2. More layers, same line | Stacked linear layers still draw a straight line | `collapse` |
| 3. Bend the line | Something that is not a matrix has to sit between layers | `forward` |
| 4. Backprop | Nudge-and-measure costs two forward passes per weight | `backward` |
| 5. Where to start | From zero, or from equal weights, the hidden units stay copies | `init_params` |
| 6. Ten classes | Ten sigmoids don't add up to 1 | `softmax`, `cross_entropy` |
| 7. Minibatch SGD | A full-batch step reads every row to move once | `minibatches` |
| 8. The next wall | The same network with 8 hidden layers doesn't train | (nothing: Exercise 4 starts here) |

Optional videos: 3Blue1Brown's neural network series, Ch 1 *But what is a neural network?*, Ch 2 *Gradient descent, how neural networks learn*, Ch 4 *Backpropagation calculus*.

**Files**
- `lesson.py`: the notebook
- `viz.py`: the diagrams
- `checks.py`: the checks under each exercise (reading it spoils some answers)
- `provided.py`: data, and networks trained for you so the diagrams work before your code exists (reading it spoils some answers)
- `CLAUDE.md`: tutor rules so Claude gives hints instead of answers
