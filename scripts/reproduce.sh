#!/usr/bin/env bash
# Every Qwen3-0.6B number and figure of the post, from nothing. Run from the repository root on one GPU (24 GB).
# REPRODUCE.md gives the time of each step and the file it writes. The 8B results are read from experiments/qwen3-8b.
# HumanEval, HumanEval+ and MBPP+ run code that the model wrote: use a throwaway machine.
set -euo pipefail

# 1. Calibration and text files
python scripts/poles.py --config experiments/open-start/poles.yaml
python scripts/prepare_text.py

# 2. The learned band, and the trained map to compare it with
python scripts/train_bands.py --config experiments/open-start/train.yaml
python scripts/train_output_map.py --config experiments/trained-map/train_map.yaml

# 3. Held-out KL, kept share and loss change
python scripts/heldout.py --config experiments/open-start/heldout.yaml
python scripts/heldout.py --config experiments/open-start/heldout_snapshots.yaml

# 4. Benchmarks
python scripts/benchmarks.py --config experiments/open-start/benchmarks.yaml
python scripts/benchmarks.py --config experiments/open-start/benchmarks_top_k.yaml
python scripts/attention_swap.py --config experiments/attention-swap/attention_swap.yaml

# 5. Tables and figures (CPU)
python scripts/post_tables.py
python scripts/post_figures.py
