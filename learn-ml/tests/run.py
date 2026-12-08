# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "plotly",
#     "scikit-learn",
#     "torch",
# ]
# ///
"""Run every notebook twice: untouched, and with the reference solutions filled in.

Usage, from the learn-ml folder:  uv run tests/run.py [folder ...]

Untouched, a notebook must run with no cell errors. Solved, every check must
show its green callout. Each run happens in its own process, because the
lessons each have their own `checks` and `viz` modules.
"""

from __future__ import annotations

import html
import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUB = "        raise NotImplementedError\n"


def fill(text: str, solutions: dict[str, str]) -> str:
    """Replace each TODO stub in a notebook's source with its reference body."""
    for name, body in solutions.items():
        pattern = re.compile(rf"(    def {name}\((?:.|\n)*?\n){re.escape(STUB)}")
        filled = "".join(f"        {line}\n" for line in body.split("\n"))
        text, count = pattern.subn(lambda m: m.group(1) + filled, text, count=1)
        if count != 1:
            raise SystemExit(f"no TODO stub found for {name}")
    if STUB in text:
        raise SystemExit("a TODO has no reference solution")
    return text


def run_one(notebook: Path) -> dict[str, int]:
    """Run a notebook in this process and count the check callouts in its outputs."""
    sys.path.insert(0, str(notebook.parent))
    spec = importlib.util.spec_from_file_location("notebook_under_test", notebook)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    outputs, _ = module.app.run()
    texts = (getattr(out, "text", "") for out in outputs)
    text = " ".join(html.unescape(t) for t in texts if isinstance(t, str))
    return {mark: text.count(mark) for mark in ("✅", "❌", "💥")}


def run_in_subprocess(notebook: Path) -> dict[str, int] | None:
    """Run run_one in a fresh process. Return its counts, or None if the notebook raised."""
    result = subprocess.run([sys.executable, __file__, "--one", str(notebook)], capture_output=True, text=True, cwd=notebook.parent)
    if result.returncode != 0:
        print(result.stderr[-2000:])
        return None
    ok, wrong, crashed = (int(v) for v in result.stdout.split()[-3:])
    return {"✅": ok, "❌": wrong, "💥": crashed}


def main() -> int:
    """Test the folders named on the command line, or all of them."""
    from solutions import SOLUTIONS

    folders = sys.argv[1:] or list(SOLUTIONS)
    failures = 0
    for folder in folders:
        for name, solutions in SOLUTIONS[folder].items():
            untouched = run_in_subprocess(ROOT / folder / name)
            with tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp) / folder
                shutil.copytree(ROOT / folder, copy, ignore=shutil.ignore_patterns("__pycache__", "__marimo__"))
                (copy / name).write_text(fill((copy / name).read_text(), solutions))
                solved = run_in_subprocess(copy / name)
            good = (
                untouched is not None
                and untouched["✅"] == 0
                and untouched["💥"] == 0
                and solved is not None
                and solved["✅"] >= len(solutions)
                and solved["❌"] == 0
                and solved["💥"] == 0
            )
            failures += not good
            print(f"{'PASS' if good else 'FAIL'}  {folder}/{name}: untouched {untouched}, solved {solved} ({len(solutions)} TODOs)")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        counts = run_one(Path(sys.argv[2]))
        print(counts["✅"], counts["❌"], counts["💥"])
    else:
        sys.path.insert(0, str(Path(__file__).parent))
        raise SystemExit(main())
