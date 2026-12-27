# Handoff: run the Qwen3-8B-Base all-MLP gate

Status on 2026-12-27: the HF Job (a100-large) was cancelled at epoch 5 of 15 when the HF credits ran out.
Text, calibration (`runs/qwen3-8b-poles`), start bands and `thresholds_epoch1-4` are saved in the private dataset
`narang99/ranges-runs` under `qwen3-8b/`. Training has no resume, so it restarts from step 0; the data stages are skipped.

## Needs
- A Linux machine with one 80 GB GPU (A100 80GB or H100). Peak memory was 37.3 GB in fp32, so a 48 GB card may also work.
- About 6.1 s per batch on an A100: 2,145 batches, about 3.6 hours of training, then held-out eval and benchmarks (a few hours more).
- `git`, `curl`, [`uv`](https://docs.astral.sh/uv/), write access to `/repo` and `/tmp` (the script clones into `/repo`).
- `HF_TOKEN` with access to Qwen3-8B-Base and write access to `narang99/ranges-runs`.

## Run
```bash
export HF_TOKEN=...            # write token
export COMMIT=$(git ls-remote https://github.com/narang99/ranges refs/heads/qwen3-8b-gates | cut -f1)
export STAGES="text poles bands smoke train snapshots heldout edges benchmarks pack" EXTRA_ARGS=""
curl -sfL "https://raw.githubusercontent.com/narang99/ranges/$COMMIT/experiments/qwen3-sentiment-direction/hf_job_qwen3_8b.sh" -o /tmp/job.sh
nohup bash /tmp/job.sh > /tmp/qwen3-8b.log 2>&1 &
tail -f /tmp/qwen3-8b.log
```
- The script restores `qwen3-8b/` from the dataset, skips finished stages, and uploads outputs every 15 minutes,
  after each stage and at exit. A dropped machine loses at most 15 minutes.
- Training is healthy if, by epoch 5, kept share is about 15% at training KL about 0.09 (the cancelled run).
- Results land in `experiments/qwen3-sentiment-direction/qwen3-8b-{heldout-*,benchmarks}` and this folder.
  `qwen3_8b_tables.py` builds the README tables from them.

Note: a Colab agent may try the same run at the same time. Both write to `qwen3-8b/`; the later upload wins.
