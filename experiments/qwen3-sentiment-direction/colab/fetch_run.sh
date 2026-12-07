#!/bin/bash
# fetch_run.sh RUN: download a finished sweep run from the VM and sync it to S3
cd "$(git rev-parse --show-toplevel)"
run=$1; mkdir -p runs/$run
for f in thresholds.safetensors attention_thresholds.safetensors training.json heldout.json; do
  colab download -s ranges-w025 /content/ranges/runs/$run/$f runs/$run/$f 2>&1 | grep -q Downloaded && echo "got $f"
done
aws s3 sync runs/$run "$RANGES_S3_PREFIX/$run/" --only-show-errors && echo "synced $run"
