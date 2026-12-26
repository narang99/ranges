# Open start without the shrinking gradient window

Question: does the open-start recipe (`train_mlp_open_w4.yaml`) need its gradient window shrinking from 0.4 to 0.02
p5-p95 widths over 10 epochs? This arm keeps the window at 0.02 from step 0. Nothing else changes (seed 0, same text).

Commands (Colab T4, commit d1cdab6, training 106 min):
```
python scripts/train_bands.py --config experiments/qwen3-sentiment-direction/train_mlp_open_w4_fixed_eps.yaml
python experiments/qwen3-sentiment-direction/gate_kl.py --run qwen3-0.6b-mlp-open-w4-fixed-eps-seed0
python experiments/qwen3-sentiment-direction/snapshot_kl.py --run qwen3-0.6b-mlp-open-w4-fixed-eps-seed0
python scripts/ablation.py --config experiments/qwen3-sentiment-direction/heldout_wikitext_fixed_eps.yaml
```

Held-out WikiText-2 validation, 24k tokens, same eval run (`../qwen3-0.6b-heldout-wikitext-fixed-eps/ablation.json`):

| arm | kept | KL | loss change |
| --- | ---: | ---: | ---: |
| shrinking window (baseline) | 9.79% | 0.305 | +0.243 |
| fixed window 0.02 | 11.01% | 0.274 | +0.220 |

Findings:
- The fixed window settles at a higher kept share. It is flat at 11.0% from epoch 24 on, so this is not just slower.
- On the KL against kept share curve it sits at or slightly below the baseline's path.
  - Baseline snapshot at epoch 14: kept 11.0%, KL 0.281. Fixed window at the end: kept 11.0%, KL 0.274.
- Seeds 1-3 of the baseline gave 9.83% kept, KL 0.300-0.302, so the 1.2 point gap in kept share is far beyond seed noise.
- Thresholds: median |difference| 0.082 p5-p95 widths (lo and hi alike), similar to the seed-to-seed SD of 0.073.
  The fixed-window bands are narrower: median band width 1.10 widths against 1.20.
- One seed only.
