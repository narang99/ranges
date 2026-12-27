# Handoff: finish open-start seeds 1 and 2 (Qwen3-0.6B-Base)

Status on 2026-12-27: both HF Jobs were cancelled at epoch 12 of 30 when the HF credits ran out.
The interim analysis at epoch 12 is in `interim-epoch12/`. The final analysis needs both seeds trained to the end.

## Needs
- A Linux machine with one CUDA GPU (T4 is enough; an L4 takes about 50 minutes per seed).
- `git`, `curl`, [`uv`](https://docs.astral.sh/uv/), and write access to `/repo` and `/tmp` (the script clones into `/repo`).
- `HF_TOKEN` with write access to the private dataset `narang99/ranges-runs`. Inputs come from `qwen3-0.6b-seeds/inputs/` there.

## Run each seed (one per GPU, or one after the other)
```bash
export HF_TOKEN=...            # write token
export COMMIT=$(git ls-remote https://github.com/narang99/ranges refs/heads/seed-reproducibility | cut -f1)
curl -sfL "https://raw.githubusercontent.com/narang99/ranges/$COMMIT/experiments/qwen3-sentiment-direction/seed-reproducibility/hf_job_seed.sh" -o /tmp/job.sh
SEED=1 bash /tmp/job.sh 2>&1 | tee /tmp/seed1.log
SEED=2 bash /tmp/job.sh 2>&1 | tee /tmp/seed2.log   # second run: remove /repo first, or run on another machine
```
- The script trains 30 epochs, runs the held-out KL (`gate_kl.py`), and uploads `runs/qwen3-0.6b-mlp-open-w4-seed$SEED`
  to `qwen3-0.6b-seeds/runs/` every 15 minutes and at exit.
- Expect held-out WikiText KL about 0.30 at 9.8% kept (seed 0: 0.305; old seeds 1 to 3: 0.300 to 0.302).

## Then, on any machine (CPU only)
```bash
hf download narang99/ranges-runs --repo-type dataset --include "qwen3-0.6b-seeds/runs/*" --local-dir /tmp/seeds
cp -r /tmp/seeds/qwen3-0.6b-seeds/runs/qwen3-0.6b-mlp-open-w4-seed{1,2} runs/
uv run --with matplotlib python experiments/qwen3-sentiment-direction/seed-reproducibility/seed_reproducibility.py \
    --config experiments/qwen3-sentiment-direction/seed-reproducibility/seed_reproducibility.yaml
```
Seed 0 lives in `runs/qwen3-0.6b-mlp-open-w4-seed0` and the fixed-start pair in `runs/qwen3-0.6b-mlp-p10p90-w0.25-seed{0,1}`
(also needed locally). Then update `README.md` with the final tables.

Note: a Colab agent may be running the same seeds at the same time. Both write to the same HF paths; the later upload wins.
