"""Runs generated programs against their tests, each in a fresh isolated Python process (`python -I`).

- A program passes when it exits without an error inside the timeout. Wrong answers fail through the tests' asserts.
- Programs run in parallel threads. Each thread only waits for its own process, so a hanging program costs one slot.
- `before_fence`: base models sometimes close correct code with a markdown fence and keep talking. The fence is a syntax
  error, so the raw score counts that as a wrong program. Code benchmarks report both scores.
"""

import subprocess
import sys
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORKERS = 24
FENCE = "```"


def passes(source: str, timeout: float) -> bool:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "program.py"
        path.write_text(source)
        try:
            return subprocess.run([sys.executable, "-I", str(path)], capture_output=True, timeout=timeout, cwd=folder).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def pass_each(sources: Sequence[str], timeout: float) -> list[bool]:
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(lambda source: passes(source, timeout), sources))


def before_fence(completion: str) -> str:
    return completion.split(FENCE)[0]
