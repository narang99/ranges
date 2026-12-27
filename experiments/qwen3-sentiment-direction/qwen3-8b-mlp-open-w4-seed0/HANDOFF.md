# Handoff: run the Qwen3-8B-Base all-MLP gate

**Done on 2026-12-27.** The run finished on an H200. See `README.md`. The text below is kept for reruns.

Status on 2026-12-27: the HF Job (a100-large) was cancelled at epoch 5 of 15 when the HF credits ran out.
Text, calibration (`runs/qwen3-8b-poles`), start bands and `thresholds_epoch1-4` are saved in the private dataset
`narang99/ranges-runs` under `qwen3-8b/`. Training has no resume, so it restarts from step 0; the data stages are skipped.

## Needs
- A Linux machine with one 80 GB GPU (A100 80GB or H100). Peak memory was 37.3 GB in fp32, so a 48 GB card may also work.
- About 6.1 s per batch on an A100: 2,145 batches, about 3.6 hours of training, then held-out eval and benchmarks (a few hours more).
- `git` and [`uv`](https://docs.astral.sh/uv/).
- `HF_TOKEN` or `hf auth login`, with read access to `narang99/ranges-runs` (write access for `UPLOAD=1`).

## Run, from a checkout of this branch
```bash
mkdir -p runs
CUDA_VISIBLE_DEVICES=1 nohup bash experiments/qwen3-sentiment-direction/hf_job_qwen3_8b.sh > runs/qwen3-8b.log 2>&1 &
tail -f runs/qwen3-8b.log
```
- Without `COMMIT`, the script uses the checkout it is in. Scratch files go to `runs/job-qwen3-8b/`.
- It restores missing files of `qwen3-8b/` from the dataset and skips finished stages. It never overwrites local files.
- Uploads are off by default on your own machine. With `UPLOAD=1` it uploads every 15 minutes, after each stage and at exit.
- With `COMMIT` set (HF Jobs, Colab), it clones into `/repo` and uploads, as before.
- Training is healthy if, by epoch 5, kept share is about 15% at training KL about 0.09 (the cancelled run).
- Results land in `experiments/qwen3-sentiment-direction/qwen3-8b-{heldout-*,benchmarks}` and this folder.
  `qwen3_8b_tables.py` builds the README tables from them.

Note: a Colab agent may try the same run at the same time. With `UPLOAD=1`, both write to `qwen3-8b/` and the later upload wins.
