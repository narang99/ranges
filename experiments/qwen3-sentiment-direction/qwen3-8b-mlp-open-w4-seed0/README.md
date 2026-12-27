# Qwen3-8B-Base: open-start band gates on every MLP layer

Status: **not run yet**. Code, configs and the runner are ready. No GPU has been allocated (see Compute).

## Model

- `Qwen/Qwen3-8B-Base`, revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`.
- 36 layers, 12,288 MLP neurons per layer, hidden size 4096.
- Frozen weights in float32, as in the 0.6B run (about 32 GB, fits an 80 GB GPU).
  `--model.matmul-precision high` (TF32 matmuls) is available if time forces it. It is off by default.

## Changes from the 0.6B recipe (`train_mlp_open_w4.yaml`)

All deliberate, asked for by the user.

- **Training text: a 200k-token mix** instead of 80k WikiText-2 + 20k IMDB.
  - Prose 50%: WikiText-2 train 60k, FineWeb-Edu 40k (`HuggingFaceFW/fineweb-edu` sample-10BT, revision `87f09149`).
  - Code 25%: Python 50k from `prepare_code.py` (CodeParrot clean, HumanEval-filtered).
  - Math 25%: open-web-math 50k (`open-web-math/open-web-math`, revision `fde8ef8d`).
  - IMDB dropped. No extra decontamination beyond `prepare_code.py`'s HumanEval filter.
- **Calibration on the mix**, not WikiText alone: 48k tokens in the same proportions.
  - WikiText-2 14.4k, FineWeb-Edu 9.6k, Python 12k, open-web-math 12k.
  - Training skips exactly these windows (`skip_tokens`), so calibration and training are disjoint.
  - The p5/p95 baseline arm, the start widths and the median fill all come from this calibration.
  - 0.6B used 24k WikiText-2 train tokens.
- **Schedule: 15 epochs instead of 30**, the same 3M token passes. Each schedule keeps its share of the run.
  - Sparsity weight ramp 0 to 4 and window 0.4 to 0.02: first 5 epochs (was 10 of 30).
  - early_batches 4: first 1.5 epochs (was 3 of 30). `early_epochs` now takes fractions, counted in batches.
  - Warmup 0.5 epoch (was 1 of 30), then cosine.
  - A snapshot every epoch (was every 2), so 15 snapshots as before.
- Unchanged: open start, lr 0.005 Adam, median fill, sparsity weight 4, batch 8, micro_batch 2, window 256.

## Held-out sets

- WikiText-2 validation, 24,000 tokens (24,023 positions in the 0.6B run), for comparison with 0.6B.
- Python: 8,000 tokens of CodeParrot valid (`prepare_code.py`; its repos never appear in training).
- Math: 8,000 tokens of open-web-math from a parquet file training never reads (`prepare_mix.py`).
- Arms: intact (reference), fixed p5/p95 band with median fill, learned gate.

## Commands

Everything runs from `qwen3_8b_pipeline.sh` (stages skip when their output exists):

```
bash experiments/qwen3-sentiment-direction/qwen3_8b_pipeline.sh text poles bands smoke   # data, calibration, smoke
bash experiments/qwen3-sentiment-direction/qwen3_8b_pipeline.sh train snapshots heldout edges benchmarks pack
```

- `text`: `prepare_code.py`, `prepare_mix.py`.
- `poles`: `scripts/poles.py --config poles_qwen3_8b.yaml`. `bands`: `start_bands.py --mlp-grid runs/qwen3-8b-poles --no-attention`.
- `train`: `scripts/train_bands.py --config train_mlp_open_w4_qwen3_8b.yaml`.
- `snapshots`: `snapshot_kl.py --mix`. `heldout`: `scripts/ablation.py` on `heldout_{wikitext,python,math}_qwen3_8b.yaml`.
- `edges`: `threshold_histograms.py` on the 8B grid. `benchmarks`: `scripts/benchmarks.py --config benchmarks_qwen3_8b.yaml`.
- On HF Jobs: `hf_job_qwen3_8b.sh` (header has the launch command). Outputs go to the dataset repo `narang99/ranges-runs` under `qwen3-8b/`.

## Compute

- Colab, first try at 2026-12-27 08:39:48 UTC.
  - H100: "Backend rejected accelerator", no entitlement on this account.
  - A100: "Service Unavailable" at 08:49:45 and 08:53:22. G4: "Service Unavailable" at about 08:58.
- HF Jobs (`a100-large`, $2.50/hour) was next. Its launch was blocked by the agent's permission check and needs the user's approval.

## Results

Pending.
