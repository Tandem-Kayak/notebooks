# Fix a deep network

Exercise 4. A 30-layer network learns nothing where a 3-layer one works. Measure why, layer by layer, then repair it with a starting scale for the weights, normalization, and skip connections. Uses PyTorch on the CPU and a small digits dataset that needs no download.

**Start:** open this folder in Claude Code and say "start the lesson".
(By hand: `uvx marimo edit --sandbox --watch lesson.py`. The first run downloads PyTorch, about 130 MB.)

| Part | The wall | You write |
|---|---|---|
| 1. The wall, and PyTorch in five lines | 30 layers stay at the guessing loss | (quiz) |
| 2. Diagnose | The loss curve doesn't say why | `frobenius` |
| 3. Products of matrices | The same factor at every layer becomes a power | `signal_norms` |
| 4. Variance through one layer | A hand-tuned weight scale only fits one width | `he_std` |
| 5. Normalization | Statistics drift once training starts | `normalize` |
| 6. Skip connections | Deeper fits the training data worse than shallower | `forward_skip` |

**Files**
- `lesson.py`: the notebook
- `net.py`: the network and training loop, which call the functions you write
- `viz.py`: the diagrams
- `checks.py`: the checks under each exercise (reading it spoils some answers)
- `CLAUDE.md`: tutor rules so Claude gives hints instead of answers
