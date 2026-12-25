"""Gates on straight lines between seeds' learned thresholds, to test whether the seeds sit in one connected basin. CPU.

    python experiments/qwen3-sentiment-direction/interpolate_seeds.py
    python experiments/qwen3-sentiment-direction/gate_kl.py --run <each written run>

- Seeds 1 to 3 of the open start reach the same held-out KL with different thresholds.
  If KL stays flat along the line between two seeds, they are connected (one flat region).
  A rise in the middle is a barrier (separate basins). Same idea as linear mode connectivity for weights.
- Point t on the line from seed a to seed b: lo = (1 - t) lo_a + t lo_b, and the same for hi.
  Every seed's band contains the median, so every point on the line does too.
- Also the mean of all three seeds.
- Writes `runs/<name>/thresholds.safetensors` in the format of a trained run, so `gate_kl.py --run` scores it.
"""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

PREFIX = "qwen3-0.6b-mlp-open-w4"
SEEDS = (1, 2, 3)
LINE = (1, 2)
LINE_POINTS = (0.25, 0.5, 0.75)
MIDPOINTS = ((1, 3), (2, 3))


def seed_thresholds(seed: int) -> dict[str, torch.Tensor]:
    return load_file(Path("runs") / f"{PREFIX}-seed{seed}" / "thresholds.safetensors")


def blend(records: list[dict], weights: list[float]) -> dict[str, torch.Tensor]:
    """Weighted mean of lo and hi; the other tensors (median, layers, start) are shared and copied."""
    first = records[0]
    for record in records:
        if not torch.equal(record["replacement"], first["replacement"]):
            raise ValueError("Seeds have different medians")
    out = dict(first)
    for key in ("lo", "hi"):
        out[key] = sum(w * r[key] for w, r in zip(weights, records, strict=True)).contiguous()
    return out


def save(name: str, tensors: dict[str, torch.Tensor]) -> None:
    folder = Path("runs") / name
    folder.mkdir(parents=True, exist_ok=True)
    save_file(tensors, folder / "thresholds.safetensors")
    print(name)


def main() -> None:
    records = {seed: seed_thresholds(seed) for seed in SEEDS}
    a, b = LINE
    for t in LINE_POINTS:
        save(f"{PREFIX}-line-s{a}s{b}-t{t}", blend([records[a], records[b]], [1 - t, t]))
    for a, b in MIDPOINTS:
        save(f"{PREFIX}-line-s{a}s{b}-t0.5", blend([records[a], records[b]], [0.5, 0.5]))
    save(f"{PREFIX}-mean-s123", blend(list(records.values()), [1 / 3] * 3))


if __name__ == "__main__":
    main()
