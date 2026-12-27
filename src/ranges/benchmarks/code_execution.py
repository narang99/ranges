"""Runs programs that a model wrote, each in its own Python process and folder.

- A program passes when it exits without an error inside the timeout. Wrong answers fail through the tests' asserts.
- This is not a sandbox. Run the code benchmarks on a throwaway machine.
- Programs run in parallel threads, at most one per CPU core. A hanging program then holds its own core, so it cannot
  slow a correct program next to it into a timeout. Each thread only waits for its own process.
- `before_fence`: base models sometimes close correct code with a markdown fence and keep talking. The fence is a syntax
  error, so the raw score counts that as a wrong program. EvalPlus benchmarks report both scores.
"""

import os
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
        script = Path(folder) / "program.py"
        script.write_text(source)
        try:
            run = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, timeout=timeout, cwd=folder)
        except subprocess.TimeoutExpired:
            return False
    return run.returncode == 0


def pass_each(sources: Sequence[str], timeout: float) -> list[bool]:
    """`passes` for every source, in order."""
    with ThreadPoolExecutor(min(WORKERS, os.cpu_count() or 1)) as pool:
        return list(pool.map(lambda source: passes(source, timeout), sources))


def before_fence(completion: str) -> str:
    return completion.split(FENCE)[0]
