# Sweep notes and next steps (handoff, 2026-12-07)

The goal: hill-climb held-out KL of a learned two-tail gate on Qwen3-0.6B-Base, all 28 layers.
We want runs whose thresholds really move away from the start band.
Then a sparse path: fewer kept writers at low KL.
Full numbers are in `sweep.md`. Each row's `runs/<run>/` folder is on S3 under `s3://narang99-private/ranges/runs/`.

## Learnings

- **Learning beats the fixed start band at every start.** Held-out WikiText KL (kept share), fixed then learned:
  - p5/p95: 1.206 (11.3%) to 0.333 (13.2%)
  - p10/p90: 0.381 (21.5%) to 0.161 (22.5%)
  - p15/p85: 0.178 (31.3%) to 0.092 (30.8%)
  - p25/p75: 0.042 (50.7%) to 0.031 (45.2%)
  - Learned p15/p85 matches fixed p20/p80 (0.088 at 41%) with 10 points fewer kept.
- **The start band sets the kept share.** Training moves it by 1 to 2 points.
  - Penalty weight 0.1 and 0.25 give the same result (0.327 vs 0.333 from p5/p95).
- **Thresholds barely move.** Median move is 1.3 to 3 percentile points (about 4% to 9% of the start width).
  - Adam's budget (lr x steps) allows about 30 times more. So it is not step-limited.
  - Cause: the straight-through window is 0.05 start widths. Few cells fall in it per batch, and their push flips sign.
  - The move is still signal: two seeds give per-threshold moves that correlate at 0.72 to 0.74.
  - lr 0.01 moves thresholds 2.3 times further in the same direction (KL 0.127 at 25.1% kept).
  - All starts drift toward about p15/p85: p5/p95 and p10/p90 narrow, p15/p85 stays, p25/p75 widens.
  - So the start dependence looks like a slow walk in one basin, not separate local minima. Not yet proven.
- **Marginal KL per unit of kept share is about 0.8 to 0.9.** So a penalty weight near 1 holds kept share in place.
  Weights of 2 to 4 should shrink it. Untested.
- **Seeds reproduce.** p10/p90: 0.161 (seed 0) and 0.163 (seed 1), both at 22.5% kept.
- **Pairs (10 bounded keep ranges) mostly buy kept share.**
  - From p5/p95: 0.081 at 32.6%. The single-band curve gives about 0.080 there.
  - From p10/p90: 0.056 at 36.2%. A bit below the single-band curve.
- **Attention is the hard part.** MLP plus attention from p10/p90: fixed 1.311, learned 0.404 (21.6% kept).
  MLP alone learned: 0.161.
- **fp16 training is fine for screening.** p10/p90 in fp16 on an L4: 0.170 at 22.3% kept, in 10 minutes.
  fp32 on a T4: 0.161 at 22.5%, in 55 minutes. Held-out eval stays in fp32.
- **Fixed random start band** (each neuron's lo drawn from p5/p10/p15/p20, hi from p80/p85/p90/p95, seed 0):
  0.360 at 26.3% kept. The learned run from it was cut off before it finished.

## Open start (2026-12-09)

Every MLP value is kept at step 0. Penalty weight ramps 0 to 4 over 10 epochs, 30 epochs, lr 0.005, fp32 on a T4.
Snapshots every 2 epochs (`snapshot_heldout.json`) trace a KL vs kept-share path in one run.

- **Open start gives the lowest kept share so far, and the best KL at matched kept share.**
  - Two thresholds (`qwen3-0.6b-mlp-open-w4-seed0`): 0.305 at 9.8% kept.
  - Its snapshots: 0.212 at 14.3% (epoch 8) vs p20/p80 wide w4 0.232 at 13.7%; 0.246 at 12.6% (epoch 10) vs p5/p95
    learned 0.333 at 13.2%. Snapshots are mid-ramp points, not converged runs.
- **10 intervals add little over two thresholds.**
  - `qwen3-0.6b-mlp-open-w4-pairs10-seed0`: 0.266 at 11.2% kept. Two thresholds pass 11.0% at 0.281.
  - At about 14% kept the order flips: two thresholds 0.212, intervals 0.226.
  - Intervals cost 154 vs 111 minutes and a 15 MB vs 1.7 MB thresholds file.
- **Both runs converged.** Epochs 20 to 30 move kept share by under 1 point and KL by under 0.02.
- **Train to held-out gap is about 0.08 in both**, as in earlier runs. IMDB KL matches WikiText.
- **Learned thresholds sit beyond p5/p95 for the median neuron, but vary a lot across neurons.**
  - Threshold distance from the median, in units of the neuron's p5-p95 width: about ±0.6 in middle layers, ±0.84
    in layer 27. Layer 10 lo: p10 -0.82, p90 -0.39.
  - Fixed p5/p95 keeps a similar share (11.3%) at KL 1.206, so the per-neuron placement is what matters.
- **Next:** two-threshold open runs at final weight 1 and 0.5, to check the snapshot path with converged runs.

## Open start: seed test (2026-12-09)

Three more two-threshold open runs, seeds 1 to 3, config `train_mlp_open_w4.yaml` unchanged.
With an open start every threshold starts at its median, so the seed only changes the batch order.
GPU nondeterminism is the other difference. A same-seed repeat to measure it was not run.

- **The open start reproduces across batch orders.** Held-out results, seeds 1, 2 and 3:
  - WikiText KL 0.301, 0.302, 0.300 (sd 0.001). Kept share 9.83% in all three (sd 0.01 points).
  - IMDB KL 0.308, 0.309, 0.305 (sd 0.002).
  - Seed 0 (T4, poles built on Colab) gave 0.305 at 9.8%.
- **The snapshot paths overlap.** WikiText KL and kept share, range over the three seeds:

  | epoch | KL | kept share |
  | ---: | --- | --- |
  | 2 | 0.028 | 45.8-46.0% |
  | 4 | 0.108-0.109 | 23.2% |
  | 8 | 0.202-0.206 | 14.4% |
  | 10 | 0.237-0.241 | 12.7% |
  | 14 | 0.272-0.275 | 11.0-11.1% |
  | 20 | 0.292-0.296 | 10.1% |
  | 30 | 0.300-0.302 | 9.8% |

  - Seed 0's snapshots were about 0.006 to 0.009 higher at matched epochs: 0.212 at 14.3% (epoch 8), 0.246 at
    12.6% (epoch 10). This may come from the hardware or the rebuilt poles; it is larger than the seed spread.
- **This shows the aggregate result is stable, not that the thresholds are the same.** Per-threshold agreement
  between seeds, swap tests and interpolation are parked.
- Setup: one H200, the three runs at the same time, 46 minutes each. Inputs rebuilt locally:
  `scripts/poles.py --config experiments/qwen3-small-generation/poles.yaml` in place of the start-bands file (same
  p5, p50, p95), and `prepare_text.py`. The runs are local only, not on S3.

  ```
  for s in 1 2 3; do
    python scripts/train_bands.py --config experiments/qwen3-sentiment-direction/train_mlp_open_w4.yaml \
      --thresholds runs/qwen3-0.6b-poles/thresholds.safetensors --seed $s --run-id qwen3-0.6b-mlp-open-w4-seed$s
    python experiments/qwen3-sentiment-direction/gate_kl.py --run qwen3-0.6b-mlp-open-w4-seed$s
    python experiments/qwen3-sentiment-direction/snapshot_kl.py --run qwen3-0.6b-mlp-open-w4-seed$s
  done
  python experiments/qwen3-sentiment-direction/sweep_table.py qwen3-0.6b-mlp-open-w4-seed{1,2,3} --out seeds_open_w4.md
  ```

## Open start: do seeds learn the same thresholds? (2026-12-09)

No. Seeds reach the same KL with different thresholds, and they sit in one connected flat region.

Offsets are (threshold - median) / (p95 - p5), the unit the trainer moves thresholds in
(`seed_thresholds.py`, statistics from `ranges.seed_agreement` as in `learned-thresholds/compare_seeds.py`).

- **Thresholds differ between seeds.** Seeds 1 to 3 (cosine):
  - A typical threshold sits 0.60 widths from the median. Its SD across seeds has median 0.073 (about 12%).
  - 50.4% of neurons have a threshold with SD above 0.1 widths.
  - Pearson between seeds 0.68. It rises with depth: 0.40 in layer 0, above 0.8 from layer 16, 0.91 in layer 27.
    The SD is 0.067 to 0.076 in every layer, so late layers differ more between neurons, not less between seeds.
  - Per layer: `seed_thresholds.json`.
- **The seeds split during the sparsity ramp, and cosine decay freezes them.**

  | epoch | 2 | 6 | 10 | 14 | 20 | 30 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | seed SD, cosine | 0.003 | 0.044 | 0.069 | 0.077 | 0.075 | 0.0725 |
  | seed SD, constant lr | 0.003 | 0.046 | 0.079 | 0.097 | 0.108 | 0.120 |
  | unstable, constant lr | 0% | 12% | 57% | 73% | 79% | 84% |

  - Cosine: thresholds move 0.014 widths per 2 epochs at epoch 20 and 0.0002 at epoch 30. Learning stops with the lr.
  - Constant lr 0.005 (`--training.schedule constant`, same seeds): the spread keeps growing and thresholds still move
    0.039 per 2 epochs at epoch 30. More lr does not pull seeds together. They drift apart.
  - Constant-lr held-out: WikiText KL 0.362, 0.367, 0.362 at 8.0% kept (IMDB 0.380 to 0.385). The penalty kept
    shrinking the kept share. Its KL is above what the cosine path suggests at 8% (about 0.32 at 0.85 KL per unit of
    kept share), so the extra noise costs KL.
  - Adam steps by about lr whatever the gradient size, so thresholds with little KL signal move as far as the others.
- **No barrier between seeds: one connected flat region.** Held-out KL of gates on straight lines between seeds
  (`interpolate_seeds.py`, then `gate_kl.py --run`):

  | gate | WikiText KL | kept share |
  | --- | ---: | ---: |
  | seed 1 / 2 / 3 | 0.301 / 0.302 / 0.300 | 9.83% |
  | seed 1 to 2, t = 0.25 / 0.5 / 0.75 | 0.304 / 0.304 / 0.301 | 9.62% / 9.55% / 9.62% |
  | midpoint 1-3 / 2-3 | 0.298 / 0.303 | 9.54% / 9.53% |
  | mean of 3 seeds | 0.301 | 9.44% |

  - KL stays within 0.003 of the seeds, while blends keep 0.2 to 0.4 points fewer values. So at matched kept share a
    blend is slightly better than any seed.
  - Kept share falls because the share of values beyond a threshold curves in the tail, so averaging thresholds keeps
    fewer values than averaging kept shares. This is a reading, not a test.
- **Open:** are the unstable thresholds the ones KL barely depends on? Weight the seed SD by each threshold's KL
  sensitivity. Only lines between three seeds were tested, so runs from other starts may still sit elsewhere.

  ```
  python experiments/qwen3-sentiment-direction/seed_thresholds.py
  for s in 1 2 3; do
    python scripts/train_bands.py --config experiments/qwen3-sentiment-direction/train_mlp_open_w4.yaml \
      --thresholds runs/qwen3-0.6b-poles/thresholds.safetensors --training.schedule constant --seed $s \
      --run-id qwen3-0.6b-mlp-open-w4-const-seed$s
    python experiments/qwen3-sentiment-direction/gate_kl.py --run qwen3-0.6b-mlp-open-w4-const-seed$s
  done
  python experiments/qwen3-sentiment-direction/interpolate_seeds.py
  for r in line-s1s2-t0.25 line-s1s2-t0.5 line-s1s2-t0.75 line-s1s3-t0.5 line-s2s3-t0.5 mean-s123; do
    python experiments/qwen3-sentiment-direction/gate_kl.py --run qwen3-0.6b-mlp-open-w4-$r
  done
  ```

## Code added

- `src/ranges/learned_bands.py`, `config.py`: `warmup_epochs`, `eps_start` with `eps_anneal_epochs`
  (gradient window shrinks geometrically to `eps`), `early_batches` with `early_epochs` (average batches into one
  Adam step). Defaults reproduce the old trainer. Tests in `tests/test_train_schedule.py`.
- `gate_kl.py --thresholds --low --high`: held-out KL of a fixed band.
- `start_bands.py`: p5 to p95 levels plus `random_lo`, `random_hi`.
- `colab/`: the helper scripts that drove the VMs (setup, queue, status, fetch to S3).

## Planned next (in order)

1. **Random start, learned** (fp16, L4). Weight 0.25, lr 0.003 cosine x15. Compare with fixed random (0.360, 26.3%).
   - Does each neuron end near its own start, or do neurons converge?
   ```
   python scripts/train_bands.py --config experiments/qwen3-sentiment-direction/train_mlp_w0.25.yaml \
     --training.micro-batch 8 --model.dtype float16 --thresholds runs/qwen3-0.6b-start-bands/mlp.safetensors \
     --low random_lo --high random_hi --run-id qwen3-0.6b-mlp-random-w0.25-fp16-seed0
   ```
2. **Wide window plus high penalty** (fp16, L4). Start p20/p80, weight 4, lr 0.01, 1 epoch warmup,
   window 1.0 start widths shrinking to 0.05 over 5 epochs, 4 batches per step for 3 epochs.
   - Success: kept share well below 41% at KL near 0.09.
   - If kept share stays near 41%, the window or lr is still too small.
   ```
   ... --low p20 --high p80 --training.sparsity-weight 4 --training.lr 0.01 --training.warmup-epochs 1 \
     --training.eps-start 1.0 --training.eps-anneal-epochs 5 --training.early-batches 4 --training.early-epochs 3 \
     --run-id qwen3-0.6b-mlp-p20p80-w4-wide-fp16-seed0
   ```
3. **Convergence test:** the wide-window recipe from p5/p95 and from p25/p75.
   One basin if both reach the same kept share and KL. Separate minima if not.
4. **Later:** p10/p90 at 30 epochs (does the slow drift continue?).
5. **Then the main question:** with thresholds that actually move, look for the sparse path (fewer kept writers).
   - Risk to verify: different examples may use different parts of a neuron's range.
     Then the full range is spread over examples and concepts, and no sparse per-neuron band exists.
   - Sentiment direction checks are on hold while we have low-KL gates.
6. **Parked 2026-12-13.**
   - Open start on attention writers alone, and on MLP plus attention together.
   - Threshold drift after convergence: take a converged open-start seed, train 10 more epochs, and list which
     neurons' thresholds move. Those moves separate drift from signal.
   - Write up the open-start seed runs (averaging thresholds across seeds gave similar KL and loss) and the
     per-layer kept share of the open-start gate. Neither is in the repo yet.

## Running it

- Colab via the `colab` CLI. One session per GPU type worked: a T4 and an L4 at the same time.
- Setup: `colab/setup.py`. Upload `runs/qwen3-0.6b-poles/thresholds.safetensors` and
  `runs/qwen3-0.6b-start-bands/mlp.safetensors` (both on S3).
  Build the IMDB text on the VM with `prepare_text.py` (it is not stored locally).
- After a run: `gate_kl.py --run RUN`, then `colab/fetch_run.sh RUN` (download plus S3 sync), then `sweep_table.py`.
