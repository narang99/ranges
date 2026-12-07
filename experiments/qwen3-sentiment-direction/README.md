# Sentiment direction in the intact and gated Qwen3-0.6B-Base

**Latest:** the KL hill-climb sweep, its learnings and the planned next runs are in [SWEEP_NOTES.md](SWEEP_NOTES.md) (numbers in [sweep.md](sweep.md)).


Question: does a gate learned on general text keep the model's own sentiment representation, or does the gated model
carry sentiment along a different direction?

- Gate: two-tail thresholds learned jointly for both writers of every layer.
  - MLP writer: the input of `mlp.down_proj` (3072 units per layer).
  - Attention writer: the input of `self_attn.o_proj` (2048 channels per layer).
  - Values strictly inside (lo, hi) are replaced by the calibration median.
- Objective: KL(intact || gated) + 2 x the kept share of cells over both writers.
- Direction: the difference in means of the residual stream between positive and negative SST-2 sentences.
- Data never seen by the gate: SST-2 for the direction; WikiText-2 validation and IMDB test for held-out KL.

## Commands

Run from the repository root on one CUDA GPU (a T4 here).

```bash
exp=experiments/qwen3-sentiment-direction
python $exp/prepare_text.py                                     # balanced IMDB JSONL in runs/
python scripts/poles.py --config $exp/attention_poles.yaml      # attention p5/p50/p95 + percentile grid
python scripts/train_bands.py --config $exp/train_joint.yaml    # joint MLP + attention gate
python $exp/heldout_kl.py                                       # heldout_kl.md
python $exp/direction.py                                        # direction.md
```

- MLP poles: `runs/qwen3-0.6b-poles` (reused). Attention poles: `runs/qwen3-0.6b-attention-poles`.
- Gate: `runs/qwen3-0.6b-joint-seed0/{thresholds,attention_thresholds}.safetensors`. All on S3 under the same names.
- Model `Qwen/Qwen3-0.6B-Base`, float32. WikiText-2 revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
  IMDB (`stanfordnlp/imdb`) and SST-2 (`stanfordnlp/sst2`) at their Hub heads on 2026-12-06. Seed 0 throughout.

## Results

Files: `heldout_kl.md`, `direction.md` (all layers in `direction.json`), `training.json`.

- **Training.** 1,185 steps, 58 minutes on a T4.
  - Start (p5/p95 on both writers): KL 2.91 averaged over the first epoch.
  - Last epoch: KL 0.86, 10.5% of cells kept.
- **Held-out KL per position.** The gate is lossy.

  | arm | WikiText-2 validation | IMDB test | replaced: MLP / attention |
  | --- | ---: | ---: | --- |
  | p5/p95 both | 4.84 | 4.62 | 0.90 / 0.84 |
  | learned, MLP only | 0.52 | 0.48 | 0.88 / - |
  | learned, attention only | 0.60 | 0.61 | - / 0.87 |
  | learned, both | 0.94 | 0.99 | 0.90 / 0.89 |

- **Behaviour: logit(` positive`) - logit(` negative`) at `Sentiment:`.** Test AUROC:
  - intact 0.969; learned MLP only 0.919; learned attention only 0.742; learned both 0.682; p5/p95 both 0.577.
- **Direction at the sentence's last token.** The gated direction stays close to the intact one.
  - Learned both: cosine to intact 0.81-0.85 over layers 6-24. The intact split-half ceiling is 0.68-0.91 there.
  - Layer 15: AUROC 0.814 (intact 0.963), d' 1.24 (intact 2.95). On the intact direction: AUROC 0.852.
  - MLP only and attention only: cosine 0.85-0.93.
- **Direction at `Sentiment:`.** In late layers the gated direction moves away from the intact one.
  - Learned both: cosine 0.27-0.40 over layers 18-27. Intact split-half ceiling 0.99; learned both's own is 0.72-0.83.
  - Learned MLP only: 0.57-0.76. Learned attention only: 0.24-0.28. Attention gating drives the rotation.
  - Layer 27, learned both: AUROC 0.694 (intact 0.971), |d| 0.17 of intact. On the intact direction: AUROC 0.690.
  - So the remaining signal is weak; the gated model has not built a strong new direction.
- **Where the intact direction comes from: tails, not the band.** Exact split of the class gap along the intact
  direction (embedding ~0, rebuilt = gap).

  | position | layer | gap | band share of gap: attention / MLP | band share of \|a - m\| movement: attention / MLP |
  | --- | ---: | ---: | --- | --- |
  | sentence end | 15 | 6.72 | 0.28 / -0.06 | 0.63 / 0.63 |
  | sentence end | 27 | 50.08 | 0.13 / 0.16 | 0.59 / 0.56 |
  | `Sentiment:` | 15 | 2.91 | 0.24 / -0.02 | 0.52 / 0.59 |
  | `Sentiment:` | 21 | 33.86 | 0.05 / 0.02 | 0.49 / 0.50 |
  | `Sentiment:` | 27 | 88.69 | 0.05 / 0.04 | 0.51 / 0.44 |

  - The band holds about half of all movement from the median, but supplies 7-29% of the sentiment gap.
  - At `Sentiment:` from layer 18 on, band parts supply 7-12%; MLP tails alone supply 56-78%.
  - Fits the hypothesis that in-band variation mostly nets out along the signal direction.
  - It is not zero. Attention band parts give 13-28% of the gap at the sentence end, and the gate removes them.

## Caveats

- One seed, one sparsity weight. KL 0.94 per position is a heavy cut, so these are readings of a lossy gate.
- The gate kept about 10% of cells. A lower sparsity weight would give a gentler gate to compare.
- The band/tail split uses the intact model's values. In the gated model the band term is 0 and the tails drift.
