#!/usr/bin/env bash
# Qwen3-8B-Base open-start gate, end to end on one GPU machine (Colab or HF Jobs). Run from the repo root.
#   bash experiments/qwen3-sentiment-direction/qwen3_8b_pipeline.sh [stage ...]
# Stages: text poles bands smoke train snapshots heldout edges benchmarks pack. No arguments: every stage but smoke.
# A stage whose output already exists is skipped, so a restarted machine picks up where it stopped.
# EXTRA_ARGS (optional): CLI overrides added to every config-driven step, e.g. "--model.matmul-precision high".
set -euo pipefail
EXP=experiments/qwen3-sentiment-direction
REV=49e3418fbbbca6ecbdf9608b4d22e5a407081db4
RUN=runs/qwen3-8b-mlp-open-w4-seed0
OUT=$EXP/qwen3-8b-mlp-open-w4-seed0
RESULTS_TGZ=${RESULTS_TGZ:-/tmp/qwen3-8b-results.tgz}
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(text poles bands train snapshots heldout edges benchmarks pack)

stage() { echo "[stage] $1 $(date -u +%FT%TZ)"; }

for s in "${stages[@]}"; do
  case $s in
    text)
      stage text
      [ -f runs/qwen3-0.6b-code-text/python_valid.jsonl ] || python $EXP/prepare_code.py
      [ -f runs/qwen3-8b-mix-text/math_valid.jsonl ] || python $EXP/prepare_mix.py
      wc -l runs/qwen3-0.6b-code-text/*.jsonl runs/qwen3-8b-mix-text/*.jsonl ;;
    poles)
      stage poles
      [ -f runs/qwen3-8b-poles/percentiles.safetensors ] || python scripts/poles.py --config $EXP/poles_qwen3_8b.yaml ${EXTRA_ARGS:-} ;;
    bands)
      stage bands
      python $EXP/start_bands.py --mlp-grid runs/qwen3-8b-poles --no-attention --out runs/qwen3-8b-start-bands ;;
    smoke)
      stage smoke
      python scripts/train_bands.py --config $EXP/train_mlp_open_w4_qwen3_8b_smoke.yaml ${EXTRA_ARGS:-} ;;
    train)
      stage train
      if [ ! -f $RUN/thresholds.safetensors ]; then
        mkdir -p $RUN
        python scripts/train_bands.py --config $EXP/train_mlp_open_w4_qwen3_8b.yaml ${EXTRA_ARGS:-} 2>&1 | tee $RUN/run.log
      fi ;;
    snapshots)
      stage snapshots
      [ -f $RUN/snapshot_heldout.json ] || python $EXP/snapshot_kl.py --run qwen3-8b-mlp-open-w4-seed0 \
        --model Qwen/Qwen3-8B-Base --revision $REV --mix 2>&1 | tee -a $RUN/run.log ;;
    heldout)
      stage heldout
      for domain in wikitext python math; do
        [ -f $EXP/qwen3-8b-heldout-$domain/ablation.json ] || python scripts/ablation.py --config $EXP/heldout_${domain}_qwen3_8b.yaml ${EXTRA_ARGS:-}
      done ;;
    edges)
      stage edges
      python $EXP/threshold_histograms.py --gate $RUN/thresholds.safetensors --grid runs/qwen3-8b-poles/percentiles.safetensors \
        --poles runs/qwen3-8b-poles/thresholds.safetensors --out $OUT ;;
    benchmarks)
      stage benchmarks
      # The lock lets a second GPU run this stage early: the later caller waits, then skips. gsm8k is the last benchmark.
      mkdir -p runs
      (
        flock 9
        [ -f $EXP/qwen3-8b-benchmarks/gsm8k_items.json ] || python scripts/benchmarks.py --config $EXP/benchmarks_qwen3_8b.yaml ${EXTRA_ARGS:-}
      ) 9> runs/qwen3-8b-benchmarks.lock ;;
    pack)
      stage pack
      mkdir -p $OUT
      cp $RUN/training.json $RUN/run.log $OUT/ 2>/dev/null || true
      [ -f $RUN/snapshot_heldout.json ] && cp $RUN/snapshot_heldout.json $OUT/
      cp runs/qwen3-8b-poles/meta.json $OUT/poles_meta.json
      tar czf "$RESULTS_TGZ" $OUT $EXP/qwen3-8b-heldout-* $EXP/qwen3-8b-benchmarks \
        $RUN/thresholds*.safetensors runs/qwen3-8b-poles runs/qwen3-8b-start-bands 2>/dev/null || true
      ls -la "$RESULTS_TGZ" ;;
    *) echo "unknown stage $s"; exit 2 ;;
  esac
done
echo "[pipeline] done $(date -u +%FT%TZ)"
