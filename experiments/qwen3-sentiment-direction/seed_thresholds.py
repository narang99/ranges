"""Do seeds of the open-start gate learn the same thresholds? CPU.

    python experiments/qwen3-sentiment-direction/seed_thresholds.py

- An open start puts both thresholds at the median, so there is no start band to measure moves from.
  Offsets are therefore (threshold - median) / (p95 - p5), with p5, p50, p95 from the poles file.
  That is the width the trainer uses for its moves, lr and gradient window.
- Statistics as `experiments/learned-thresholds/compare_seeds.py` (`ranges.seed_agreement`).
- Pearson over neurons is inflated here: the offset is the whole threshold position, which varies a lot across
  neurons, not a small move from a shared start. The SD and the unstable share are the main measures.
- Writes `seed_thresholds.json` next to this script.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from ranges.learned_bands import MIN_WIDTH
from ranges.seed_agreement import threshold_agreement

HERE = Path(__file__).resolve().parent
POLES = Path("runs/qwen3-0.6b-poles/thresholds.safetensors")
RUNS = [f"qwen3-0.6b-mlp-open-w4-seed{seed}" for seed in (1, 2, 3)]


def offsets_from_median(records: list[dict], poles: dict) -> torch.Tensor:
    """[seed, bound, layer, neuron] in units of each neuron's p5-p95 width."""
    for record in records:
        if not torch.equal(record["replacement"], poles["p50"]) or not torch.equal(record["layers"], poles["layers"]):
            raise ValueError("A run's medians or layers differ from the poles file")
    width = (poles["p95"] - poles["p5"]).clamp_min(MIN_WIDTH)
    median = poles["p50"]
    return torch.stack([torch.stack([(r["lo"] - median) / width, (r["hi"] - median) / width]) for r in records])


def main() -> None:
    poles = load_file(POLES)
    records = [load_file(Path("runs") / run / "thresholds.safetensors") for run in RUNS]
    stack = offsets_from_median(records, poles)
    result = {"runs": RUNS, **threshold_agreement(stack, poles["layers"].tolist())}
    mean_offset = stack.mean(dim=0)
    result["median_lo_offset"] = float(mean_offset[0].median())
    result["median_hi_offset"] = float(mean_offset[1].median())
    (HERE / "seed_thresholds.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "layers"}, indent=2))


if __name__ == "__main__":
    main()
