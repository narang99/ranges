"""Start bands other than p5/p95, read off the calibration percentile grids. CPU.

    python experiments/qwen3-sentiment-direction/start_bands.py
    python experiments/qwen3-sentiment-direction/start_bands.py --mlp-grid runs/qwen3-8b-poles --no-attention --out runs/qwen3-8b-start-bands

- The learned gate's kept share stays near its start (about 10% from p5/p95), so a wider kept start is a lever on KL.
- Writes `runs/qwen3-0.6b-start-bands/{mlp,attention}.safetensors` with `p1`, `p2.5`, `p10`, `p15`, `p20`, `p25`,
  `p50`, `p75`, `p80`, `p85`, `p90`, `p97.5`, `p99` as [layer, neuron] and `layers`, in the poles format, so
  `train_bands.py --low p10 --high p90 --thresholds ...` starts there. The median `p50` matches the poles runs'.
- MLP only: `random_lo` and `random_hi`, a mixed start. Each neuron's low threshold is drawn from p5/p10/p15/p20 and its
  high threshold from p80/p85/p90/p95, independently and uniformly (seed `RANDOM_SEED`).
  It tests whether the learned gate depends on the start band. Use `--low random_lo --high random_hi`.
"""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

LEVELS = [1, 2.5, 10, 15, 20, 25, 50, 75, 80, 85, 90, 97.5, 99]
GRIDS = {"mlp": "runs/qwen3-0.6b-poles", "attention": "runs/qwen3-0.6b-attention-poles"}
OUT = Path("runs/qwen3-0.6b-start-bands")
RANDOM_LOW = ["p5", "p10", "p15", "p20"]
RANDOM_HIGH = ["p80", "p85", "p90", "p95"]
RANDOM_SEED = 0


def random_start(tensors: dict[str, torch.Tensor], choices: list[str], generator: torch.Generator) -> torch.Tensor:
    """Per neuron, the value of one level drawn uniformly from `choices`."""
    stacked = torch.stack([tensors[level] for level in choices])
    pick = torch.randint(len(choices), stacked.shape[1:], generator=generator)
    return stacked.gather(0, pick.unsqueeze(0)).squeeze(0).contiguous()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlp-grid", default=GRIDS["mlp"], help="A poles.py run with a percentile grid.")
    parser.add_argument("--attention-grid", default=GRIDS["attention"])
    parser.add_argument("--no-attention", action="store_true", help="MLP start bands only.")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    grids = {"mlp": args.mlp_grid} if args.no_attention else {"mlp": args.mlp_grid, "attention": args.attention_grid}
    args.out.mkdir(parents=True, exist_ok=True)
    for writer, folder in grids.items():
        grid = load_file(f"{folder}/percentiles.safetensors")
        poles = load_file(f"{folder}/thresholds.safetensors")
        levels = grid["levels"].float()
        tensors = {}
        for level in LEVELS:
            index = int(torch.isclose(levels, torch.tensor(float(level))).nonzero()[0, 0])
            tensors[f"p{level:g}"] = grid["values"][index].float().contiguous()
        tensors["layers"] = grid["layers"]
        gap = float((tensors["p50"] - poles["p50"].float()).abs().max())
        assert gap < 1e-2, f"{writer}: grid p50 differs from the poles p50 by {gap}"
        tensors["p50"] = poles["p50"].float().contiguous()  # exactly the median every other run replaces with
        if writer == "mlp":
            tensors["p5"], tensors["p95"] = poles["p5"].float().contiguous(), poles["p95"].float().contiguous()
            generator = torch.Generator().manual_seed(RANDOM_SEED)
            tensors["random_lo"] = random_start(tensors, RANDOM_LOW, generator)
            tensors["random_hi"] = random_start(tensors, RANDOM_HIGH, generator)
        save_file(tensors, args.out / f"{writer}.safetensors", metadata={"writer": writer})
        print(f"[saved] {writer}: {sorted(tensors)}")


if __name__ == "__main__":
    main()
