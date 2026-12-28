# Reproducing the post

Every Qwen3-0.6B number and figure of the post "Learning when a neuron fires" comes from one script:

```
uv sync
uv run pytest                 # CPU, seconds, no downloads
bash scripts/reproduce.sh     # GPU, about 12 hours on one L4
```

- Run from the repository root. HumanEval, HumanEval+ and MBPP+ run code that the model wrote: use a throwaway machine.
- The Qwen3-8B numbers are not rerun. They were produced on the branch `qwen3-8b-gates` and are read from
  `experiments/qwen3-8b/results`. See [experiments/qwen3-8b](experiments/qwen3-8b/README.md).
- [post/README.md](post/README.md) says which file each number of the post comes from.

## The steps

Times are for one L4 (24 GB), measured with two jobs sharing it; alone they run faster. Two jobs fit in its memory; three do not. Large outputs go to `runs/`, which is gitignored. Small results are committed.

| Step | Command | Writes | Time |
| --- | --- | --- | ---: |
| Calibration | `scripts/poles.py --config experiments/open-start/poles.yaml` | `runs/qwen3-0.6b-poles/` | 2 min |
| Text files | `scripts/prepare_text.py` | `runs/text/` | 3 min |
| Learned band | `scripts/train_bands.py --config experiments/open-start/train.yaml` | `runs/qwen3-0.6b-mlp-open-w4-seed0/` | 85 min |
| Trained map | `scripts/train_output_map.py --config experiments/trained-map/train_map.yaml` | `runs/qwen3-0.6b-trained-map/` | 73 min |
| Held-out text | `scripts/heldout.py --config experiments/open-start/heldout.yaml` | `experiments/open-start/results/heldout/` | 5 min |
| Along training | `scripts/heldout.py --config experiments/open-start/heldout_snapshots.yaml` | `experiments/open-start/results/heldout-snapshots/` | 10 min |
| Benchmarks | `scripts/benchmarks.py --config experiments/open-start/benchmarks.yaml` | `experiments/open-start/results/benchmarks/` | 6 h, MATH-500 3.5 h of it |
| Top-k on HumanEval | `scripts/benchmarks.py --config experiments/open-start/benchmarks_top_k.yaml` | `experiments/open-start/results/benchmarks-top-k/` | 10 min |
| Attention swap | `scripts/attention_swap.py --config experiments/attention-swap/attention_swap.yaml` | `experiments/attention-swap/results/` | TIME_SWAP |
| Tables | `scripts/post_tables.py` | `post/numbers.md` | seconds |
| Figures | `scripts/post_figures.py` | `post/figures/` | seconds |

- The benchmark step is the longest. Split it with `--only`, for example
  `--only '["math500","mbpp_plus","cruxeval_output","humaneval_plus"]'`. Every part adds its benchmarks to the same
  `benchmarks.json`.
- Any setting can be overridden on the command line, e.g. `--seed 3` or `--training.epochs 5`.
- A T4 has no bfloat16. The configs use float32, which a T4 runs too, slower.

## How close a rerun gets

Measured by the 2026-12-28 rerun of every step, against the results before the refactor.

- **Intact model:** the same solved count on all five multiple-choice benchmarks.
- **Top 300 with zero fill:** the same IMDB KL to four decimals (1.1759).
- **Calibration:** a few thresholds differ in the last float bits (mean difference 1e-6). The gate is sensitive to values
  right at its edges, so this moves the fixed p5/p95 band by about 1% in KL and by up to 11 of 1,000 items.
- **The learned band:** training is not bit-exact. Held-out KL moves by about 0.003 (WikiText 0.299 to 0.303). Solved
  counts move by up to 25 of 1,000 items (ARC-Easy 635 to 610).
- **The WikiText sample:** the same config gave 23,916 positions in one environment and 24,023 in another. Streaming
  the dataset orders documents differently across `datasets` versions.
- Generation is sensitive to batch size and GPU type. Single answers flip between runs, so compare totals.
  The same gate at another batch size solved only 12 of 28 GSM8K problems it had solved before.
