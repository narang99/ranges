#!/usr/bin/env bash
# Runs qwen3_8b_pipeline.sh, restoring finished stages from the dataset repo narang99/ranges-runs.
#
# Own machine, from any checkout (all stages unless STAGES is set):
#
#   CUDA_VISIBLE_DEVICES=0 bash hf_job_qwen3_8b.sh
#
# Hugging Face job, from the repo root at a pushed commit:
#
#   hf jobs run -d --flavor a100-large --timeout 30h --secrets HF_TOKEN -e COMMIT=$(git rev-parse HEAD) \
#       -e STAGES="text poles bands smoke train snapshots heldout edges benchmarks pack" -e EXTRA_ARGS="" \
#       ghcr.io/astral-sh/uv:python3.12-bookworm bash -c 'curl -sfL \
#       "https://raw.githubusercontent.com/narang99/ranges/$COMMIT/experiments/qwen3-sentiment-direction/hf_job_qwen3_8b.sh" \
#       -o /tmp/job.sh && bash /tmp/job.sh'
#
# - First it downloads qwen3-8b/ from the repo into the checkout, so finished stages (text, poles, a trained gate) are skipped.
# - With UPLOAD=1, every UPLOAD_EVERY seconds, after each stage and on exit, it uploads the outputs to qwen3-8b/ in the repo.
#   A dropped job therefore loses at most UPLOAD_EVERY seconds of snapshots.
# - Fetch: hf download narang99/ranges-runs --repo-type dataset --include "qwen3-8b/*" --local-dir <dir>
set -uo pipefail
REPO=narang99/ranges-runs
PREFIX=qwen3-8b
UPLOAD_EVERY=${UPLOAD_EVERY:-900}
EXP=experiments/qwen3-sentiment-direction
STAGES=${STAGES:-text poles bands smoke train snapshots heldout edges benchmarks pack}

# Where to run:
# - COMMIT set (HF Jobs, Colab): clone that commit into REPO_DIR (/repo), scratch files in /tmp, uploads on.
# - COMMIT unset (own machine): use the checkout this script is in, scratch files in runs/job-qwen3-8b, uploads off.
#   Uploads are opt-in there because the files stay on disk and another machine may write to the same Hub paths.
if [ -n "${COMMIT:-}" ]; then
    REPO_DIR=${REPO_DIR:-/repo}
    WORK=${WORK:-/tmp}
    UPLOAD=${UPLOAD:-1}
    git clone -q https://github.com/narang99/ranges "$REPO_DIR" && cd "$REPO_DIR" && git checkout -q "$COMMIT" || exit 1
else
    cd "$(dirname "${BASH_SOURCE[0]}")" && cd "$(git rev-parse --show-toplevel)" || exit 1
    WORK=${WORK:-$PWD/runs/job-qwen3-8b}
    UPLOAD=${UPLOAD:-0}
fi
mkdir -p "$WORK"
export RESULTS_TGZ=$WORK/qwen3-8b-results.tgz

PATHS="runs/qwen3-8b-mix-text runs/qwen3-0.6b-code-text runs/qwen3-8b-poles runs/qwen3-8b-start-bands
runs/qwen3-8b-mlp-open-w4-seed0 runs/qwen3-8b-mlp-open-w4-smoke $EXP/qwen3-8b-heldout-wikitext $EXP/qwen3-8b-heldout-python
$EXP/qwen3-8b-heldout-math $EXP/qwen3-8b-benchmarks $EXP/qwen3-8b-mlp-open-w4-seed0"

upload() {
    [ "$UPLOAD" = 1 ] || return 0
    rm -rf "$WORK/stage" && mkdir -p "$WORK/stage"
    cp "$WORK/pipeline.log" "$WORK/stage/" 2>/dev/null
    for p in $PATHS; do
        [ -e "$p" ] || continue
        mkdir -p "$WORK/stage/$(dirname "$p")" && cp -r "$p" "$WORK/stage/$p"
    done
    hf upload "$REPO" "$WORK/stage" "$PREFIX" --repo-type dataset --commit-message "qwen3-8b outputs $(date -u +%FT%TZ)" -q \
        > /dev/null 2>&1 && echo "[job] uploaded $(du -sh "$WORK/stage" | cut -f1) $(date -u +%T)" || echo "[job] upload failed $(date -u +%T)"
}

# Never overwrites: files already in the checkout (tracked notes, newer local outputs) win over the Hub copy.
restore_missing_files() {
    tar -C "$1" -cf - . | tar -xf - --skip-old-files
}

echo "[job] commit $(git rev-parse HEAD)"
export PATH="$HOME/.local/bin:$PATH"
command -v hf > /dev/null || uv tool install -q "huggingface_hub[cli]" || exit 1
if hf download "$REPO" --repo-type dataset --include "$PREFIX/*" --local-dir "$WORK/restore" -q > /dev/null && [ -d "$WORK/restore/$PREFIX" ]; then
    rm -f "$WORK/restore/$PREFIX/pipeline.log"
    restore_missing_files "$WORK/restore/$PREFIX" || exit 1
    echo "[job] restored from $(find "$WORK/restore/$PREFIX" -type f | wc -l) files on the Hub"
else
    echo "[job] nothing restored, every stage runs from scratch"
fi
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
status=0
for stage in $STAGES; do
    EXTRA_ARGS="${EXTRA_ARGS:-}" bash $EXP/qwen3_8b_pipeline.sh "$stage" 2>&1 | tee -a "$WORK/pipeline.log"
    status=${PIPESTATUS[0]}
    upload
    [ "$status" -eq 0 ] || { echo "[job] stage $stage failed with $status"; break; }
done
echo "[job] EXIT $status"
exit "$status"
