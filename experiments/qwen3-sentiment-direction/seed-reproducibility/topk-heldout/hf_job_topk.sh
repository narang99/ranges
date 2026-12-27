#!/usr/bin/env bash
# The top-300 held-out eval as one HF Job, at a pushed commit (COMMIT). Colab had no GPU on 2026-12-27.
#
#   hf jobs run -d --flavor t4-small --timeout 1h --secrets HF_TOKEN -e COMMIT=$(git rev-parse HEAD) \
#       ghcr.io/astral-sh/uv:python3.12-bookworm bash -c 'curl -sfL "https://raw.githubusercontent.com/narang99/ranges/$COMMIT/experiments/qwen3-sentiment-direction/seed-reproducibility/topk-heldout/hf_job_topk.sh" -o /tmp/job.sh && bash /tmp/job.sh'
#
# Inputs from qwen3-0.6b-seeds/topk-inputs/ in narang99/ranges-runs; ablation.json and the log go to qwen3-0.6b-seeds/topk-heldout/.
set -uo pipefail
REPO=narang99/ranges-runs
OUT=experiments/qwen3-sentiment-direction/seed-reproducibility/topk-heldout
git clone -q https://github.com/narang99/ranges /repo && cd /repo && git checkout -q "$COMMIT" || exit 1
uv tool install -q "huggingface_hub[cli]" && export PATH="$HOME/.local/bin:$PATH"
hf download "$REPO" --repo-type dataset --include "qwen3-0.6b-seeds/topk-inputs/*" --local-dir /tmp/restore -q > /dev/null 2>&1 || exit 1
cp -r /tmp/restore/qwen3-0.6b-seeds/topk-inputs/. /repo/ && ls -la runs/*
uv sync --frozen -q || exit 1
source .venv/bin/activate
PYTHONUNBUFFERED=1 python scripts/ablation.py --config $OUT/heldout_wikitext_topk.yaml 2>&1 | tr '\r' '\n' | grep -v "Loading weights" | tee /tmp/topk.log
status=${PIPESTATUS[0]}
cp /tmp/topk.log $OUT/ 2>/dev/null
hf upload "$REPO" $OUT qwen3-0.6b-seeds/topk-heldout --repo-type dataset --commit-message "topk heldout" -q && echo "[job] uploaded"
echo "[job] EXIT $status"
exit "$status"
