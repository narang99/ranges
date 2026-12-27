# Handoff: finish open-start seeds 1 and 2 (Qwen3-0.6B-Base)

**Done on 2026-12-27.** All three seeds finished on an H200. See `README.md`. The text below is kept for reruns.

Status on 2026-12-27: both HF Jobs were cancelled at epoch 12 of 30 when the HF credits ran out.
The interim analysis at epoch 12 is in `interim-epoch12/`. The final analysis needs both seeds trained to the end.

## Needs
- A Linux machine with one CUDA GPU (T4 is enough; an L4 takes about 50 minutes per seed).
- `git` and [`uv`](https://docs.astral.sh/uv/).
- `HF_TOKEN` or `hf auth login`, with read access to the private dataset `narang99/ranges-runs` (write access for `UPLOAD=1`).
  Inputs come from `qwen3-0.6b-seeds/inputs/` there.

## Run each seed, from a checkout of this branch
```bash
job=experiments/qwen3-sentiment-direction/seed-reproducibility/hf_job_seed.sh
SEED=1 CUDA_VISIBLE_DEVICES=0 bash $job
SEED=2 CUDA_VISIBLE_DEVICES=0 bash $job
```
- Without `COMMIT`, the script uses the checkout it is in. Logs go to `runs/job-seed$SEED/job.log`.
- Uploads are off by default on your own machine. Set `UPLOAD=1` to turn them on.
- With `COMMIT` set (HF Jobs, Colab), it clones into `/repo` and uploads, as before.
- The script trains 30 epochs, runs the held-out KL (`gate_kl.py`), and with `UPLOAD=1` uploads `runs/qwen3-0.6b-mlp-open-w4-seed$SEED`
  to `qwen3-0.6b-seeds/runs/` every 15 minutes and at exit.
- Expect held-out WikiText KL about 0.30 at 9.8% kept (seed 0: 0.305; old seeds 1 to 3: 0.300 to 0.302).

## Then, on any machine (CPU only)
Skip the first two commands if the seeds were trained in this checkout.
```bash
hf download narang99/ranges-runs --repo-type dataset --include "qwen3-0.6b-seeds/runs/*" --local-dir /tmp/seeds
cp -r /tmp/seeds/qwen3-0.6b-seeds/runs/qwen3-0.6b-mlp-open-w4-seed{1,2} runs/
uv run --with matplotlib python experiments/qwen3-sentiment-direction/seed-reproducibility/seed_reproducibility.py \
    --config experiments/qwen3-sentiment-direction/seed-reproducibility/seed_reproducibility.yaml
```
Seed 0 lives in `runs/qwen3-0.6b-mlp-open-w4-seed0` and the fixed-start pair in `runs/qwen3-0.6b-mlp-p10p90-w0.25-seed{0,1}`
(also needed locally). Then update `README.md` with the final tables.

Note: a Colab agent may be running the same seeds at the same time. With `UPLOAD=1`, both write to the same HF paths and the later upload wins.
