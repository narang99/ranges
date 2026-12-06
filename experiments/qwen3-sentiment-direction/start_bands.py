"""Start bands other than p5/p95, read off the calibration percentile grids. CPU.

    python experiments/qwen3-sentiment-direction/start_bands.py

- The learned gate's kept share stays near its start (about 10% from p5/p95), so a wider kept start is a lever on KL.
- Writes `runs/qwen3-0.6b-start-bands/{mlp,attention}.safetensors` with `p1`, `p2.5`, `p10`, `p15`, `p20`, `p25`,
  `p50`, `p75`, `p80`, `p85`, `p90`, `p97.5`, `p99` as [layer, neuron] and `layers`, in the poles format, so
  `train_bands.py --low p10 --high p90 --thresholds ...` starts there. The median `p50` matches the poles runs'.
"""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

LEVELS = [1, 2.5, 10, 15, 20, 25, 50, 75, 80, 85, 90, 97.5, 99]
GRIDS = {"mlp": "runs/qwen3-0.6b-poles", "attention": "runs/qwen3-0.6b-attention-poles"}
OUT = Path("runs/qwen3-0.6b-start-bands")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for writer, folder in GRIDS.items():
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
        save_file(tensors, OUT / f"{writer}.safetensors", metadata={"writer": writer})
        print(f"[saved] {writer}: {sorted(tensors)}")


if __name__ == "__main__":
    main()
