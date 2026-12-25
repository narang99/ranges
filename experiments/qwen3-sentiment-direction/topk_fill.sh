#!/bin/bash
# Top-300 with a trained output map: does filling dropped neurons with their median beat 0? GPU, from the repo root.
# 1. Two 80-step pilots (0 fill, median fill), with the settings of runs/pilot-topk300-lr0.003.
# 2. Only if median fill lowers the validation KL by at least 0.02: the full training, held-out KL and HumanEval.
set -euo pipefail
E=experiments/qwen3-sentiment-direction
pilot() { python scripts/train_topk_correction.py --config "$E/$1.yaml" --run-id "$2" --training.max-steps 80 --training.warmup-steps 15; }
pilot train_topk300 pilot-topk300-zero-fill
pilot train_topk300_median pilot-topk300-median-fill
python - <<'P'
import json, sys
zero, median = (json.load(open(f"runs/pilot-topk300-{fill}-fill/training.json"))["validation_kl"]["80"] for fill in ("zero", "median"))
print(f"[pilot] step 80 validation kl: zero {zero:.4f}, median {median:.4f}", flush=True)
sys.exit(0 if zero - median >= 0.02 else "[pilot] median fill is not at least 0.02 better: main run skipped")
P
python scripts/train_topk_correction.py --config $E/train_topk300_median.yaml
python scripts/ablation.py --config $E/heldout_wikitext_median_recon.yaml
python scripts/ablation.py --config $E/heldout_python_median_recon.yaml
python scripts/benchmarks.py --config $E/benchmarks_topk300_median_recon.yaml
echo "[all done]"
