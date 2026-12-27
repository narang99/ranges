#!/usr/bin/env bash
# Runs qwen3_8b_pipeline.sh inside a Hugging Face job and keeps its outputs in the dataset repo narang99/ranges-runs.
# Started from the repo root at a pushed commit:
#
#   hf jobs run -d --flavor a100-large --timeout 30h --secrets HF_TOKEN -e COMMIT=$(git rev-parse HEAD) \
#       -e STAGES="text poles bands smoke train snapshots heldout edges benchmarks pack" -e EXTRA_ARGS="" \
#       ghcr.io/astral-sh/uv:python3.12-bookworm bash -c 'curl -sfL \
#       "https://raw.githubusercontent.com/narang99/ranges/$COMMIT/experiments/qwen3-sentiment-direction/hf_job_qwen3_8b.sh" \
#       -o /tmp/job.sh && bash /tmp/job.sh'
#
# - First it downloads qwen3-8b/ from the repo into /repo, so finished stages (text, poles, a trained gate) are skipped.
# - Every UPLOAD_EVERY seconds, after each stage and on exit, it uploads the outputs to qwen3-8b/ in the repo.
#   A dropped job therefore loses at most UPLOAD_EVERY seconds of snapshots.
# - Fetch: hf download narang99/ranges-runs --repo-type dataset --include "qwen3-8b/*" --local-dir <dir>
set -uo pipefail
REPO=narang99/ranges-runs
PREFIX=qwen3-8b
UPLOAD_EVERY=${UPLOAD_EVERY:-900}
EXP=experiments/qwen3-sentiment-direction
PATHS="runs/qwen3-8b-mix-text runs/qwen3-0.6b-code-text runs/qwen3-8b-poles runs/qwen3-8b-start-bands
runs/qwen3-8b-mlp-open-w4-seed0 runs/qwen3-8b-mlp-open-w4-smoke $EXP/qwen3-8b-heldout-wikitext $EXP/qwen3-8b-heldout-python
$EXP/qwen3-8b-heldout-math $EXP/qwen3-8b-benchmarks $EXP/qwen3-8b-mlp-open-w4-seed0 /tmp/pipeline.log"

upload() {
    mkdir -p /tmp/stage && rm -rf /tmp/stage/*
    for p in $PATHS; do
        [ -e "$p" ] || continue
        if [ "$p" = /tmp/pipeline.log ]; then cp "$p" /tmp/stage/; else mkdir -p "/tmp/stage/$(dirname "$p")" && cp -r "$p" "/tmp/stage/$p"; fi
    done
    hf upload "$REPO" /tmp/stage "$PREFIX" --repo-type dataset --commit-message "qwen3-8b outputs $(date -u +%FT%TZ)" -q \
        > /dev/null 2>&1 && echo "[job] uploaded $(du -sh /tmp/stage | cut -f1) $(date -u +%T)" || echo "[job] upload failed $(date -u +%T)"
}

git clone -q https://github.com/narang99/ranges /repo && cd /repo && git checkout -q "$COMMIT" || exit 1
echo "[job] commit $(git rev-parse HEAD)"
uv tool install -q "huggingface_hub[cli]" && export PATH="$HOME/.local/bin:$PATH"
if hf download "$REPO" --repo-type dataset --include "$PREFIX/*" --local-dir /tmp/restore -q > /dev/null 2>&1 && [ -d /tmp/restore/$PREFIX ]; then
    rm -f /tmp/restore/$PREFIX/pipeline.log
    cp -r /tmp/restore/$PREFIX/. /repo/ && echo "[job] restored: $(cd /tmp/restore/$PREFIX && find . -type f | wc -l) files"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
uv sync --frozen -q || exit 1
source .venv/bin/activate
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('[job] torch', torch.__version__)" || exit 1

trap upload EXIT
(while sleep "$UPLOAD_EVERY"; do upload; done) &
uploader=$!
status=0
for stage in $STAGES; do
    EXTRA_ARGS="${EXTRA_ARGS:-}" bash $EXP/qwen3_8b_pipeline.sh "$stage" 2>&1 | tee -a /tmp/pipeline.log
    status=${PIPESTATUS[0]}
    upload
    [ "$status" -eq 0 ] || { echo "[job] stage $stage failed with $status"; break; }
done
kill "$uploader" 2>/dev/null
echo "[job] EXIT $status"
exit "$status"
