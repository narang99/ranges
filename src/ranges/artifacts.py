"""Run outputs at fixed paths relative to the repository root. Scripts run from the root.

- `runs/<run_id>/` is gitignored. It mirrors `<prefix>/<run_id>/` on S3.
- The prefix comes from `RANGES_S3_PREFIX`, read from the environment first and then from `ranges.env`.
"""

import json
import os
from pathlib import Path

REPO_ENV = Path("ranges.env")
RUNS = Path("runs")


def setting(name: str) -> str:
    if name in os.environ:
        return os.environ[name]
    if REPO_ENV.exists():
        for line in REPO_ENV.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name:
                return value.strip()
    raise KeyError(f"{name} is not set in the environment or in {REPO_ENV} (run scripts from the repository root)")


def s3_uri(run_id: str) -> str:
    return f"{setting('RANGES_S3_PREFIX').rstrip('/')}/{run_id}/"


def required(path: Path) -> Path:
    """`path`, or an error that says how to fetch the saved copy of its run."""
    if path.exists():
        return path
    message = f"{path} not found. Run scripts from the repository root."
    if path.parts[:1] == RUNS.parts and len(path.parts) > 2:
        run_id = path.parts[1]
        message += f" If the run was saved: aws s3 sync {s3_uri(run_id)} {RUNS / run_id}/"
    raise FileNotFoundError(message)


def qwen3_0_6b_poles() -> Path:
    """The one calibration to use for Qwen3-0.6B-Base: every layer, 24k tokens of WikiText-2 train.

    Holds `thresholds.safetensors` (p5, p50, p95) and `percentiles.safetensors` (0.5-point grid). It is produced by
    `experiments/open-start/poles.yaml`.
    """
    folder = RUNS / "qwen3-0.6b-poles"
    for name in ("thresholds.safetensors", "percentiles.safetensors"):
        required(folder / name)
    return folder


def write_json(path: Path, content: dict) -> None:
    """Replaces the file in one move, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(content, indent=1) + "\n")
    pending.replace(path)
    print(f"[saved] {path}", flush=True)
