# Experiment log

Every experiment of this repository: what was done, what came out, what was learned, and where it lives.

## Where things are

- **On main:** what the post needs, nothing else.
  - [open-start](experiments/open-start/README.md): the learned band, its held-out KL and benchmarks.
  - [trained-map](experiments/trained-map/README.md): the top-k plus trained map arm of [Topk](#topk).
  - [attention-swap](experiments/attention-swap/README.md): the test of [Attention swap](#attention-swap), on whole benchmarks.
  - [qwen3-8b](experiments/qwen3-8b/README.md): results copied from the branch `qwen3-8b-gates`.
- **Everything else:** the remote branch `archive`, with one tag `exp/<name>` per experiment.
  - Its code, configs and outputs are complete there, and run with the library as it was at that tag.
  - Get the tags: `git fetch origin --tags`.
  - Read one file: `git show exp/topk:src/ranges/topk.py`.
  - Work in it: `git worktree add ../ranges-topk exp/topk`.
- **Unreviewed work of 2026-12-26 to 12-28** (transcoders, chat models, neuron graphs, ablation tests): the local branch
  `parked/experiments-2026-12-28`. Not pushed, since it carries the raw research log.
- **Large outputs:** `runs/<run_id>/`, gitignored. The last table says which were saved.

## Words used here

- **Gate:** a value strictly inside a neuron's band (`lo`, `hi`) is replaced by the neuron's calibration median.
- **Kept share:** the fraction of (token, neuron) cells the gate leaves alone.
- **KL:** KL(intact || gated) per next-token position, in nats, on held-out WikiText-2 unless said otherwise.
- **Baseline:** the open-start gate, 9.8% kept.
  - Its KL of 0.304 is from the WikiText sample of 2026-12-24 (24,023 positions). The [experiment README](experiments/open-start/README.md)
    uses another sample, where the baseline has 0.299.
- **Intervals after ±** are paired 95% intervals over benchmark items. They leave out rerun noise, which is not small.
  - The same gate at another batch size solved only 12 of 28 GSM8K problems it had solved before.
- Unless said otherwise: Qwen3-0.6B-Base, float32, MLP writer, all 28 layers, one seed.
  - HumanEval is the first 92 problems. GSM8K is 256 items, strict score.

## What we know

1. Learned thresholds beat a fixed percentile band at the same kept share, by a lot (KL 0.304 against 1.204).
2. Starting with every value kept works best. Training from a closed gate barely moves the thresholds.
3. More kept values buy lower KL and better answers. **Compare two gates only at the same kept share.**
4. Lower KL did not bring better code or maths answers. Neither did losses that bring the insides closer to intact.
5. The aggregate result reproduces across seeds. The thresholds of single neurons do not.
6. Forcing the intact model's attention patterns into the gated model rescues most lost maths answers. Training for
   closer patterns does not. This is unexplained.

## Summary

| Experiment | Outcome | Where |
| --- | --- | --- |
| [Open start, two thresholds](#open-start) | **The recipe.** KL 0.304 at 9.8% kept | main, `exp/open-start` |
| [Benchmarks of the open-start gates](#open-start-benchmarks) | Multiple choice survives, long generation does not | main, `exp/open-start-benchmarks` |
| [Open-start seeds](#open-start-seeds) | Same KL, different thresholds | `exp/open-start-seeds` |
| [Open start with ten intervals](#open-start-intervals) | Little gain at the same kept share | `exp/open-start-intervals` |
| [Residual stream loss](#residual-fvu) | Insides closer to intact, answers not better | `exp/residual-fvu` |
| [Attention pattern loss](#attention-loss) | Patterns closer to intact, answers not better | `exp/attention-loss` |
| [Rollout training](#rollouts) | No gain | `exp/rollouts` |
| [Code in the training text](#code-mix) | Lower KL on code, same HumanEval | `exp/code-mix` |
| [Top-k neurons per token](#topk) | The gate beats it on HumanEval at the same share | `exp/topk` |
| [Attention pattern swap](#attention-swap) | Intact patterns rescue 58 of 104 lost maths problems | `exp/attention-swap` |
| [Attention patterns on failed problems](#attention-patterns) | No difference between lost and kept problems | `exp/attention-patterns` |
| [Drift on the gate's own text](#rollout-drift) | No sign of errors building up. Stopped early | `exp/rollout-drift` |
| [Losses trained from a closed gate](#closed-start-losses) | **Invalid test**, thresholds barely moved | `exp/attention-loss-closed-start`, `exp/rollouts-closed-start` |
| [Start-band sweep](#start-band-sweep) | The start band sets the kept share | `exp/start-band-sweep` |
| [Wide gradient window](#wide-window) | First run whose thresholds really moved | `exp/wide-window` |
| [Sentiment direction](#sentiment-direction) | The signal sits in the tails. The gate was too lossy | `exp/sentiment-direction` |
| [Gate overfit on one problem](#overfit-one-problem) | The model can do without the replaced tail values | `exp/overfit-one-problem` |
| [Neuron atlas](#neuron-atlas) | No clear meaning for four neurons | `exp/neuron-atlas` |
| [Fixed band on HumanEval](#fixed-band-humaneval) | 42 solved problems fall to 9 | `exp/fixed-band-humaneval` |
| [Ten intervals, 8B](#multi-interval-8b) | Disjoint ranges exist, are few, and sit near the tails | `exp/multi-interval-8b` |
| [Refusal prompts, 8B](#refusal-8b) | Fits are specific to their text | `exp/refusal-corpus-8b`, `exp/refusal-corpus-split-8b` |
| [Attention writer, 8B](#attention-writer-8b) | The method also works on attention | `exp/attention-writer-8b` |
| [Learned thresholds, 8B](#learned-thresholds-8b) | Halves the KL of p5/p95 with fewer kept values | `exp/learned-thresholds-8b` |

## The recipe

### Open start

2026-12-09. `exp/open-start`, and on main in `experiments/open-start/`.

- **Did:** kept every value at step 0. The sparsity weight rises from 0 to 4 over 10 of 30 epochs.
- **Result:** KL 0.304 at 9.8% kept. The fixed p5/p95 band has 1.204 at 11.3%.
- **Learned:**
  - One run traces the whole path of KL against kept share through its snapshots.
  - Epochs 20 to 30 change the kept share by under 1 point.
  - The placement per neuron is what matters, since p5/p95 keeps a similar share.

### Open-start benchmarks

2026-12-24. `exp/open-start-benchmarks`, results also on main. In the archive: `qwen3-0.6b-open-*benchmarks/`.

| | Kept | HumanEval | GSM8K | MMLU | ARC-Easy | WinoGrande |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | 100% | 45.7 | 51.6 | 49.3 | 64.7 | 60.1 |
| p5/p95 | 11.3% | 10.9 | 0.0 | 35.0 | 57.0 | 49.7 |
| Baseline | 9.8% | 26.1 | 14.5 | 41.0 | 63.5 | 56.4 |
| Baseline, epoch 12 | 11.6% | 21.7 | 18.0 | | | |
| Baseline, epoch 8 | 14.3% | 27.2 | 21.1 | | | |
| Baseline, epoch 6 | 17.2% | 29.3 | 28.1 | | | |

- **Learned:**
  - Failures are fluent answers that lose a detail of the question. Endless repetition is a minority.
  - Over half of the lost maths answers already go wrong at the first calculation.
  - GSM8K follows the kept share. A gain that comes with more kept values does not count.

### Open-start seeds

2026-12-09. `exp/open-start-seeds`: `SWEEP_NOTES.md`, `seeds_open_w4.md`, `seed_thresholds.json`.

- **Did:** seeds 1 to 3, the same at a constant learning rate, and gates on straight lines between seeds.
- **Result:**
  - KL 0.301, 0.302 and 0.300, all at 9.83% kept.
  - 50% of neurons have a threshold that varies by more than 0.1 widths between seeds.
  - Gates half-way between two seeds score 0.298 to 0.304.
  - A constant learning rate ends worse: KL 0.36 at 8.0% kept.
- **Learned:** the seeds sit in one flat, connected region. Do not read meaning into one neuron's thresholds from one seed.

## Attempts to improve the gate

### Open-start intervals

2026-12-09. `exp/open-start-intervals`: `train_mlp_open_w4_pairs10.yaml`, `sweep.md`.

- **Did:** gave each neuron ten bounded keep ranges besides the two tails.
- **Result:** KL 0.265 at 11.2% kept. The two-threshold run passes 11.0% at 0.281. At 14% the order flips (0.226 against 0.212).
- **Learned:** intervals mostly buy kept share. Over 90% of what they keep lies in the outer 20% on either side. Benchmarks show no
  clear winner.
- The main code refuses to load these gates, because it would misread them as plain bands.

### Residual FVU

2026-12-25. `exp/residual-fvu`: `train_mlp_open_w4_residual5.yaml`, `src/ranges/residual_fvu.py`, `analysis-2026-12-25/`.

- **Did:** added the unexplained variance (FVU) of the residual stream after layers 4, 8, 12, 16 and 22 to the loss.
- **Result**, at 13.2% kept on prose, against the baseline interpolated to the same share:
  - residual FVU 16% lower, attention pattern KL 21% lower, output KL 7% lower;
  - HumanEval 23.9 and GSM8K 22.7. The baseline interpolates to about 26 and 20.
- **Learned:** the insides move closer to intact, also at layers without a penalty. The answers are not measurably better.
- **Not run:** the same loss at all 28 layers.

### Attention loss

2026-12-25. `exp/attention-loss`: `train_mlp_open_w4_attention10.yaml`, `analysis-2026-12-25/attention_kl_by_epoch.json`.

- **Did:** added the KL of every head's attention pattern to the loss, at weight 10.
- **Result:** 15.8% kept, HumanEval 27.2, GSM8K 24.2. Against the baseline at 14.3% kept: +0.0 ± 6.1 and +3.1 ± 5.2.
- **Learned:** attention pattern KL falls by about 27% at the same kept share and output KL. The benchmarks do not follow. The gain
  over the final baseline (+9.8 on GSM8K) came mostly from keeping more values.

### Rollouts

2026-12-25. `exp/rollouts`: `train_rollout_open_k32.yaml`, `src/ranges/rollouts.py`.

- **Did:** the gated model writes 32 tokens after a real prompt. The KL is read at those tokens only.
- **Result:** 11.7% kept, HumanEval 25.0, GSM8K 16.4. Against the baseline at 11.6%: +3.3 ± 3.6 and -1.6 ± 5.3.
- **Learned:** no gain from training on the gate's own text.

### Code mix

2026-12-24. `exp/code-mix`: `prepare_code.py`, `train_mlp_open_w4_codemix.yaml`, `qwen3-0.6b-codemix-benchmarks/`.

- **Did:** replaced half of the training text with Python.
- **Result:** KL on held-out Python falls from 0.283 to 0.204. HumanEval stays: 27.2 against 26.1 (+1.1 ± 5.7).
- **Learned:** missing code in the training text is not the main reason for the HumanEval drop.

### Closed-start losses

2026-12-24. `exp/attention-loss-closed-start` and `exp/rollouts-closed-start`.

- **Did:** continued the trained baseline for 300 steps with the attention loss (weights 0, 3, 30) or with rollouts.
- **Result:** the median threshold moved by 1.6% to 5.7% of a width. All benchmark changes are within noise.
- **Learned:** **these runs test nothing.** Few values lie near a trained threshold, so it gets almost no gradient. Every later run
  starts open.

## Comparison with another method

### Topk

2026-12-24. `exp/topk`: `src/ranges/topk.py`, `scripts/train_topk_correction.py`, `train_topk300*.yaml`.

- **Did:** kept the 300 neurons with the largest absolute value at each token, after arXiv 2610.24521. Also trained the paper's output
  map per layer, without its skip connection.

| 9.8% kept | WikiText KL | Python KL | HumanEval | MMLU |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.304 | 0.283 | 26.1 | 41.0 |
| Top-300, zero fill | 1.258 | 0.687 | 1.1 | 30.6 |
| Top-300, median fill | 0.634 | 0.546 | 14.1 | 32.9 |
| Top-300, zero fill, trained map | 0.256 | 0.381 | 17.4 | 37.2 |

- **Learned:**
  - Filling with the median is much better than filling with zero.
  - Baseline minus trained map: HumanEval +8.7 ± 7.2, MMLU +3.8 ± 3.1.
  - Lower prose KL went with worse code. KL on Python ranks the methods correctly.
  - This is not a win over the paper: training was much shorter and the skip connection was left out.
- **Open:** a trained map with median fill (`topk_fill.sh`) was running on Colab when this log was written.
- The untrained top-k arms are on main. The trained map is only at the tag.

## Diagnosing the lost answers

### Attention swap

2026-12-24. `exp/attention-swap`: `attention_swap.py`, `qwen3-0.6b-attention-swap/`.

- **Did:** at every step, forced one model's attention weights into the other. Only problems the intact model solves.

| Solved | GSM8K (132) | HumanEval (42) |
| --- | ---: | ---: |
| Gated | 21 | 21 |
| Gated, intact patterns | 83 | 29 |
| Intact, gated patterns | 33 | 23 |

- **Learned:** much of the damage passes through where the heads look. It is an upper bound: the patterns come from an intact model
  that runs alongside.

### Attention patterns

2026-12-24. `exp/attention-patterns`: `attention_patterns.py`, `qwen3-0.6b-attention-patterns.json`.

- **Did:** compared attention pattern KL between problems the gate loses and problems it keeps.
- **Result:** maths answers 0.215 and 0.217. For code, the gap is 0.000 ± 0.009 after length control. No single head stands out.
- **Learned:** the mean pattern error does not predict which problems fail.

### Rollout drift

2026-12-25. `exp/rollout-drift`: `rollout_kl.py`.

- **Did:** compared KL on text the gated model wrote with KL on text the intact model wrote.
- **Result:** no difference up to 256 greedy tokens (-0.004 ± 0.007 at tokens 129 to 256). Prose only. Stopped before code.
- **Learned:** no sign that the gate's own mistakes build up on prose.

## How the recipe was found

### Start-band sweep

2026-12-07. `exp/start-band-sweep`: `SWEEP_NOTES.md`, `sweep.md`, `start_bands.py`.

- **Did:** trained from p5/p95, p10/p90, p15/p85 and p25/p75, with several weights, learning rates and seeds. Also with ten intervals, and
  with MLP and attention gated together.
- **Result**, fixed band then learned:
  - p5/p95: 1.206 (11.3% kept) then 0.333 (13.2%);
  - p10/p90: 0.381 (21.5%) then 0.161 (22.5%);
  - p25/p75: 0.042 (50.7%) then 0.031 (45.2%);
  - both writers from p10/p90: 1.311 (20.9%) then 0.404 (21.6%).
- **Learned:** learning helps at every start, but the start band sets the kept share. Thresholds move 1 to 3 percentile points only,
  because the gradient is weak and noisy. float16 is good enough for screening.

### Wide window

2026-12-09. `exp/wide-window`: `train_mlp_p20p80_w4_wide.yaml`, `sweep.md`.

- **Did:** a wide gradient window that shrinks, learning-rate warmup, averaged early batches and weight 4, from p20/p80.
- **Result:** KL 0.232 at 13.7% kept, down from 41% at the start.
- **Learned:** the start band no longer decides the result. Layers 0 to 3 cause about a third of the damage of a fixed p5/p95 band.

## Reading single neurons and circuits

### Sentiment direction

2026-12-06. `exp/sentiment-direction`: `README.md`, `direction.md`, `heldout_kl.md`.

- **Did:** gated MLP and attention together, then compared the sentiment direction of the intact and the gated model.
- **Result:** the gate was lossy (KL 0.94). At `Sentiment:` the late direction has cosine 0.27 to 0.40 with the intact one.
- **Learned:** in the intact model, values inside the band make up about half of all movement but supply only 7% to 29% of the
  sentiment gap. This is the best support so far that the signal is in the tails. It was not repeated on a better gate.

### Overfit one problem

2026-12-06. `exp/overfit-one-problem`: `experiments/qwen3-small-generation/overfit/`, start at `LOG.md` and `READING.md`.

- **Did:** trained a gate on the text of HumanEval/2 only, then studied one token of the answer in depth.
- **Result:**
  - KL on that text falls from 0.476 to 0.031, and the problem is solved again.
  - In the intact model, setting every replaced outlier to its median leaves the answer unchanged (probability 0.757 to 0.752).
  - Adding the replaced tail values back into the gated model hurts it (KL 0.024 to 0.142).
- **Learned:** low KL shows that the model can do without the replaced values, not that it was not using them.
- **Weak:** the last result suggests that the bands only work together. A review called that test close to circular, and its random
  control was not matched for distance from the median. This is one token of one problem.
- Two attention heads, 25.11 and 26.3, carry the answer. Both write less under the gate. Why was parked.

### Neuron atlas

2026-12-06. `exp/neuron-atlas`: `experiments/qwen3-small-generation/atlas/`.

- **Did:** collected what four layer-27 neurons fire on. A small model explained and grouped the tokens without seeing the values.
- **Result:** detection scored 0.575 and 0.55, where chance is 0.5. Many extreme tokens are word fragments.
- **Learned:** no clear meaning per neuron. The first token of each window has a fixed value and must be left out.

### Fixed band HumanEval

2026-12-06. `exp/fixed-band-humaneval`: `experiments/qwen3-small-generation/README.md`.

- **Did:** applied the fixed p5/p95 band to every MLP layer.
- **Result:** HumanEval falls from 42 to 9 solved of 92. KL is spread over nearly every token.
- **Learned:** a fixed band on every layer breaks code. This is why the thresholds are learned on all layers.

## Qwen3-8B

These gate layers 28 to 35 unless said otherwise, start at p5/p95 and use bfloat16. The hardware changes the KL, so compare within one
experiment only.

### Multi-interval 8B

2026-12-06. `exp/multi-interval-8b`: `experiments/multi-interval-thresholds/README.md`, `docs/multi-interval-handoff.md`.

- **Did:** two tails plus ten bounded keep ranges per neuron, three seeds.
- **Result:** KL 0.046 against 0.062 for two thresholds, at slightly fewer kept values.
- **Learned:** about 4% of neurons keep a real extra range, 1% keep two or more. Ranges wider than 1 percentile point reproduce across
  seeds (85% to 89%). Nearly all sit just inside the tails.
- **Unfinished:** cosine decay, one seed only.

### Refusal 8B

Before 2026-12-06. `exp/refusal-corpus-8b` and `exp/refusal-corpus-split-8b`: `report.md` in each folder.

- **Did:** fit gates on harmful and harmless prompts together, then on each alone (all 36 layers).
- **Result:**
  - On harmful prompts, the prompt fit has KL 0.081 and the WikiText fit 0.124. On WikiText the order flips: 0.098 and 0.058.
  - On harmful prompts, the harmful-only fit has 0.589 and the harmless-only fit 0.638.
- **Learned:** a gate is specific to its text. One seed per side, so the difference was never compared with seed noise.

### Attention writer 8B

Before 2026-12-06. `exp/attention-writer-8b`: `experiments/attention-writer/report.md`.

- **Did:** the same method on the input of the attention output projection.
- **Result:** KL 0.027 at 6.2% kept. p5/p95 has 0.029 at 11.5%.
- **Learned:** attention channels can be gated the same way. On the 0.6B model with every layer gated, attention is the harder part.

### Learned thresholds 8B

Before 2026-12-06. `exp/learned-thresholds-8b`: `experiments/learned-thresholds/report.md`, `stability.md`.

- **Did:** the first learned thresholds, with a seed study.
- **Result:** KL 0.057 at 8.0% kept, against 0.123 at 10.0% for p5/p95. Benchmarks barely move.
- **Learned:** a small learning rate for 30 epochs gives thresholds that agree across seeds (Pearson 0.97). They also move little.

## Tried without a tag

- **Smallest set of heads behind one answer** (2026-12-25). The deciding token was almost tied, so random heads flipped it too. The code
  was deleted.

## Saved run outputs

| Run | Experiment | S3 |
| --- | --- | --- |
| `qwen3-0.6b-poles` | calibration for every 0.6B run | yes |
| `qwen3-0.6b-mlp-open-w4-seed0` | open start, with snapshots | yes |
| `qwen3-0.6b-mlp-open-w4-pairs10-seed0` | ten intervals | yes |
| `qwen3-0.6b-mlp-p*`, `-w0.*`, `-fixed-*`, `-from4-*`, `qwen3-0.6b-joint-*` | sweep, wide window, sentiment | yes |
| `qwen3-0.6b-two-tail-overfit-humaneval2` | overfit one problem | yes |
| `qwen3-0.6b-mlp-open-w4-codemix-seed0`, `-attention10-seed0`, `-residual5-seed0` | code mix, attention loss, residual FVU | no, one laptop |
| `qwen3-0.6b-attention-loss-*`, `qwen3-0.6b-rollout-*` | losses and rollouts | no, one laptop |
| `qwen3-0.6b-topk300-recon`, `qwen3-0.6b-topk300-median-recon` | top-k trained map | no, one laptop |
| `qwen3-0.6b-mlp-open-w4-seed1` to `seed3`, `-const-seed*` | seeds | no, one H200 machine |

## Adding an experiment

1. Work on a branch, in `experiments/<name>/`, with its README, configs and small outputs.
2. Tag the commit that made the results `exp/<name>` and push the branch and the tag. Do this for failures too.
3. Add an entry here: what was done, the result with its kept share, what was learned, and where it is.
4. Merge to main only what later work builds on.
