#!/usr/bin/env bash
# One open-start seed of Qwen3-0.6B-Base inside a Hugging Face job: train, held-out KL, upload to narang99/ranges-runs.
# Started at a pushed commit by launch_hf_jobs.sh, with COMMIT and SEED set.
#
# - Inputs come from qwen3-0.6b-seeds/inputs/ in the dataset repo: the start bands (same file as seed 0) and the IMDB text.
# - Every UPLOAD_EVERY seconds and on exit, runs/qwen3-0.6b-mlp-open-w4-seed$SEED goes to qwen3-0.6b-seeds/ in the repo.
# - Fetch: hf download narang99/ranges-runs --repo-type dataset --include "qwen3-0.6b-seeds/*" --local-dir <dir>
set -uo pipefail
REPO=narang99/ranges-runs
PREFIX=qwen3-0.6b-seeds
UPLOAD_EVERY=${UPLOAD_EVERY:-900}
EXP=experiments/qwen3-sentiment-direction
RUN=qwen3-0.6b-mlp-open-w4-seed$SEED

upload() {
    mkdir -p /tmp/stage/runs && rm -rf /tmp/stage/runs/*
    [ -d "runs/$RUN" ] && cp -r "runs/$RUN" /tmp/stage/runs/
    cp /tmp/job.log "/tmp/stage/runs/$RUN.job.log" 2>/dev/null
    hf upload "$REPO" /tmp/stage "$PREFIX" --repo-type dataset --commit-message "$RUN $(date -u +%FT%TZ)" -q \
        > /dev/null 2>&1 && echo "[job] uploaded $(date -u +%T)" || echo "[job] upload failed $(date -u +%T)"
}

git clone -q https://github.com/narang99/ranges /repo && cd /repo && git checkout -q "$COMMIT" || exit 1
echo "[job] commit $(git rev-parse HEAD), seed $SEED"
uv tool install -q "huggingface_hub[cli]" && export PATH="$HOME/.local/bin:$PATH"
hf download "$REPO" --repo-type dataset --include "$PREFIX/inputs/*" --local-dir /tmp/restore -q > /dev/null 2>&1 || exit 1
cp -r /tmp/restore/$PREFIX/inputs/. /repo/ && ls -la runs/*
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
uv sync --frozen -q || exit 1
source .venv/bin/activate
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('[job] torch', torch.__version__)" || exit 1

trap upload EXIT
(while sleep "$UPLOAD_EVERY"; do upload; done) &
uploader=$!
PYTHONUNBUFFERED=1 python scripts/train_bands.py --config $EXP/seed-reproducibility/train_open_w4_seed$SEED.yaml 2>&1 \
    | tr '\r' '\n' | grep -v "Loading weights" | tee -a /tmp/job.log
status=${PIPESTATUS[0]}
if [ "$status" -eq 0 ]; then
    upload
    PYTHONUNBUFFERED=1 python $EXP/gate_kl.py --run "$RUN" 2>&1 | tr '\r' '\n' | grep -v "Loading weights" | tee -a /tmp/job.log
    status=${PIPESTATUS[0]}
fi
kill "$uploader" 2>/dev/null
echo "[job] EXIT $status" | tee -a /tmp/job.log
exit "$status"
