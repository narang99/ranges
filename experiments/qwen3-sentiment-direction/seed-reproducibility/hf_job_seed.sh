#!/usr/bin/env bash
# One open-start seed of Qwen3-0.6B-Base: train, held-out KL, optional upload to narang99/ranges-runs.
#
#   SEED=1 CUDA_VISIBLE_DEVICES=0 bash hf_job_seed.sh     # own machine, from any checkout
#   launch_hf_jobs.sh                                     # HF Jobs, sets COMMIT and SEED
#
# - Inputs come from qwen3-0.6b-seeds/inputs/ in the dataset repo: the start bands (same file as seed 0) and the IMDB text.
# - With UPLOAD=1, every UPLOAD_EVERY seconds and on exit, runs/qwen3-0.6b-mlp-open-w4-seed$SEED goes to qwen3-0.6b-seeds/ in the repo.
# - Fetch: hf download narang99/ranges-runs --repo-type dataset --include "qwen3-0.6b-seeds/*" --local-dir <dir>
set -uo pipefail
REPO=narang99/ranges-runs
PREFIX=qwen3-0.6b-seeds
UPLOAD_EVERY=${UPLOAD_EVERY:-900}
EXP=experiments/qwen3-sentiment-direction
RUN=qwen3-0.6b-mlp-open-w4-seed${SEED:?set SEED to 1 or 2}

# Where to run:
# - COMMIT set (HF Jobs, Colab): clone that commit into REPO_DIR (/repo), scratch files in /tmp, uploads on.
# - COMMIT unset (own machine): use the checkout this script is in, scratch files in runs/job-seed$SEED, uploads off.
#   Uploads are opt-in there because the files stay on disk and another machine may write to the same Hub paths.
if [ -n "${COMMIT:-}" ]; then
    REPO_DIR=${REPO_DIR:-/repo}
    WORK=${WORK:-/tmp}
    UPLOAD=${UPLOAD:-1}
    git clone -q https://github.com/narang99/ranges "$REPO_DIR" && cd "$REPO_DIR" && git checkout -q "$COMMIT" || exit 1
else
    cd "$(dirname "${BASH_SOURCE[0]}")" && cd "$(git rev-parse --show-toplevel)" || exit 1
    WORK=${WORK:-$PWD/runs/job-seed$SEED}
    UPLOAD=${UPLOAD:-0}
fi
mkdir -p "$WORK"

upload() {
    [ "$UPLOAD" = 1 ] || return 0
    rm -rf "$WORK/stage" && mkdir -p "$WORK/stage/runs"
    [ -d "runs/$RUN" ] && cp -r "runs/$RUN" "$WORK/stage/runs/"
    cp "$WORK/job.log" "$WORK/stage/runs/$RUN.job.log" 2>/dev/null
    hf upload "$REPO" "$WORK/stage" "$PREFIX" --repo-type dataset --commit-message "$RUN $(date -u +%FT%TZ)" -q \
        > /dev/null 2>&1 && echo "[job] uploaded $(date -u +%T)" || echo "[job] upload failed $(date -u +%T)"
}

# Never overwrites: files already in the checkout (tracked notes, newer local outputs) win over the Hub copy.
restore_missing_files() {
    tar -C "$1" -cf - . | tar -xf - --skip-old-files
}

echo "[job] commit $(git rev-parse HEAD), seed $SEED"
export PATH="$HOME/.local/bin:$PATH"
command -v hf > /dev/null || uv tool install -q "huggingface_hub[cli]" || exit 1
hf download "$REPO" --repo-type dataset --include "$PREFIX/inputs/*" --local-dir "$WORK/restore" -q > /dev/null \
    || { echo "[job] download of inputs failed"; exit 1; }
restore_missing_files "$WORK/restore/$PREFIX/inputs" || exit 1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
uv sync --frozen -q || exit 1
source .venv/bin/activate
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('[job] torch', torch.__version__)" || exit 1

uploader=
finish() {
    [ -n "$uploader" ] && kill "$uploader" 2>/dev/null
    upload
}
trap finish EXIT
if [ "$UPLOAD" = 1 ]; then
    (trap - EXIT; while sleep "$UPLOAD_EVERY"; do upload; done) &
    uploader=$!
fi
PYTHONUNBUFFERED=1 python scripts/train_bands.py --config $EXP/seed-reproducibility/train_open_w4_seed$SEED.yaml 2>&1 \
    | tr '\r' '\n' | grep -v "Loading weights" | tee -a "$WORK/job.log"
status=${PIPESTATUS[0]}
if [ "$status" -eq 0 ]; then
    upload
    PYTHONUNBUFFERED=1 python $EXP/gate_kl.py --run "$RUN" 2>&1 | tr '\r' '\n' | grep -v "Loading weights" | tee -a "$WORK/job.log"
    status=${PIPESTATUS[0]}
fi
echo "[job] EXIT $status" | tee -a "$WORK/job.log"
exit "$status"
