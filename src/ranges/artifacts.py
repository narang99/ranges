"""Canonical results, at fixed paths relative to the repository root. Scripts run from the root.

- Each function returns the path of one artifact and raises if it is missing, naming the path it looked for, the
  config that produces it, and the S3 copy to pull it from.
- The S3 prefix comes from `RANGES_S3_PREFIX`, read from the environment first and then from `ranges.env` at the
  repository root. `runs/<run_id>/` locally mirrors `<prefix>/<run_id>/` on S3.
"""

import os
from pathlib import Path

REPO_ENV = Path("ranges.env")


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


def required(path: Path, run_id: str, produced_by: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts from the repository root. "
            f"It is produced by {produced_by}; to fetch the saved copy: aws s3 sync {s3_uri(run_id)} runs/{run_id}/"
        )
    return path


def qwen3_0_6b_poles() -> Path:
    """Qwen3-0.6B-Base, all 28 layers, WikiText-2 train (24k tokens): `thresholds.safetensors` (p5, p50, p95) and
    `percentiles.safetensors` (0.5-point grid). The one calibration to use for this model."""
    folder = Path("runs/qwen3-0.6b-poles")
    for name in ("thresholds.safetensors", "percentiles.safetensors"):
        required(folder / name, "qwen3-0.6b-poles", "experiments/qwen3-small-generation/poles.yaml")
    return folder
