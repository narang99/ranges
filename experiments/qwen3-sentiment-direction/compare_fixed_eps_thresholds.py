"""Distance between the fixed-window and shrinking-window open-start thresholds, in p5-p95 widths. CPU.

    python experiments/qwen3-sentiment-direction/compare_fixed_eps_thresholds.py . \\
        runs/qwen3-0.6b-mlp-open-w4-fixed-eps-seed0/thresholds.safetensors > experiments/qwen3-sentiment-direction/qwen3-0.6b-mlp-open-w4-fixed-eps-seed0/threshold_diff.json

- First argument: repo root holding runs/qwen3-0.6b-poles and runs/qwen3-0.6b-mlp-open-w4-seed0.
"""
import sys, json
import torch
from safetensors.torch import load_file
from ranges.learned_bands import MIN_WIDTH

root = sys.argv[1]
poles = load_file(f"{root}/runs/qwen3-0.6b-poles/thresholds.safetensors")
base = load_file(f"{root}/runs/qwen3-0.6b-mlp-open-w4-seed0/thresholds.safetensors")
new = load_file(sys.argv[2])
assert torch.equal(base["replacement"], new["replacement"]) and torch.equal(base["layers"], new["layers"])
width = (poles["p95"] - poles["p5"]).clamp_min(MIN_WIDTH)
med = poles["p50"]
out = {}
for bound in ("lo", "hi"):
    d = ((new[bound] - base[bound]) / width).abs()
    out[bound] = {"median_abs_diff": float(d.median()), "p90_abs_diff": float(d.quantile(0.9)) if d.numel() < 2**24 else None,
                  "share_over_0.1": float((d > 0.1).float().mean()),
                  "base_median_abs_offset": float(((base[bound] - med) / width).abs().median()),
                  "new_median_abs_offset": float(((new[bound] - med) / width).abs().median())}
band_b = (base["hi"] - base["lo"]) / width
band_n = (new["hi"] - new["lo"]) / width
out["band_width_median"] = {"base": float(band_b.median()), "new": float(band_n.median())}
out["per_layer_median_abs_diff"] = [float(torch.cat([((new[b] - base[b]) / width)[l].abs() for b in ("lo", "hi")]).median()) for l in range(28)]
print(json.dumps(out, indent=1))
