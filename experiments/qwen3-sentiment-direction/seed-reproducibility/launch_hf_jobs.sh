#!/usr/bin/env bash
# Launch open-start seeds 1 and 2 as two HF Jobs (L4, $0.80/hour, 4 h cap) at the pushed HEAD.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=$(git rev-parse HEAD)
URL="https://raw.githubusercontent.com/narang99/ranges/$COMMIT/experiments/qwen3-sentiment-direction/seed-reproducibility/hf_job_seed.sh"
for SEED in ${SEEDS:-1 2}; do
    hf jobs run -d \
        --flavor l4x1 \
        --timeout 4h \
        --secrets HF_TOKEN \
        -e COMMIT="$COMMIT" \
        -e SEED="$SEED" \
        ghcr.io/astral-sh/uv:python3.12-bookworm \
        bash -c "curl -sfL '$URL' -o /tmp/job.sh && bash /tmp/job.sh"
done
