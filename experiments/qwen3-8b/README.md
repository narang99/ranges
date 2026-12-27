# Qwen3-8B results (copied, not rerun here)

The post's Qwen3-8B numbers. They were produced on the branch `qwen3-8b-gates` (commit `7259d09`) on one 80 GB GPU,
with that branch's code. Rerunning them needs an 80 GB GPU for many hours, so this branch only reads them.

- [gate-run-notes.md](gate-run-notes.md): the recipe changes for 8B, the commands and the compute, as written on that branch.
- `results/benchmarks`, `results/benchmarks-code`, `results/benchmarks-math`: per-item scores of intact, p5/p95 and the
  learned band (arm `open two-threshold`).
- `results/heldout-{wikitext,python,math}`: KL, loss change and kept share, in that branch's `ablation.json` format.
- `results/attention-swap`: the learned band with the intact model's attention patterns (`*_gated_intact_patterns.json`),
  and the swap run's own plain learned-band GSM8K run (`gsm8k_gated.json`).

Differences from the 0.6B recipe, in short (details in the notes):
- training text and calibration on a mix of WikiText-2, FineWeb-Edu, Python and open-web-math;
- 15 epochs instead of 30, the same token passes;
- the Python held-out text is 8,000 tokens of the same file the 0.6B run uses for 24,000.
