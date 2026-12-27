# Layer 17, one head at a time

Layer 17 was the most damaging single layer (79 of 132 solved; see `../README.md`).
Is that damage in a few heads, or spread over many?

- Arm `L17Hh`: the intact model runs. Only head h of layer 17 takes the gated model's softmax weights on the same tokens.
  Everything else stays intact, values included.
- `L17`: all 16 heads of layer 17, the check arm. `intact`: no patch.
- Same 132 problems, prompts, greedy decoding, strict scoring and teacher pass as the layer run.
  Decoding batch 9 (two batches of 9 arms). Teacher batch 4.

## Commands

```
CONFIG=experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/config.yaml
python experiments/qwen3-sentiment-direction/attention-layer-noising/run.py --config $CONFIG --mode generate
python experiments/qwen3-sentiment-direction/attention-layer-noising/run.py --config $CONFIG --mode teacher
python experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/patterns.py --config $CONFIG
# viewer exports: collapsed examples (111 problems) and lossless per-problem files (49 problems)
python experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/full_patterns.py --config $CONFIG --reply intact
python experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/full_patterns.py --config $CONFIG --reply l17
python experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/full_patterns.py --config $CONFIG --full-keys --names <49 names> --reply intact   # and --reply l17
# tables, results.json, heatmaps (no model)
python experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/analyze_heads.py
```

- Colab T4, fp32, same software as the layer run. Raw outputs in `runs/attention-layer-noising/l17-heads/` (gitignored).

## Check

- [M] `L17` solves 79 of 132 here and 79 in the layer run. The outcome is the same on 130 problems; 1 flips each way.
  The arms sharing its decoding batch differ between the two runs.

## Per-head results

Solved out of 132. "Lost also by L17": problems the head loses that the all-heads arm also loses.
Logp change: per-token answer log-probability minus intact (intact −0.127), 95% bootstrap interval over problems.

| Arm | Solved | Lost / gained | Lost also by L17 | McNemar p | Answer logp change [95%] |
|---|---:|---:|---:|---:|---:|
| intact | 132 | 0 / 0 |  | 1 | 0 |
| L17 (all heads) | 79 | 53 / 0 | 53 | <1e-4 | −0.0190 [−0.0220, −0.0162] |
| L17H0 | 122 | 10 / 0 | 6 | 0.002 | −0.0014 [−0.0023, −0.0006] |
| L17H1 | 113 | 19 / 0 | 19 | <1e-4 | −0.0031 [−0.0041, −0.0022] |
| L17H2 | 115 | 17 / 0 | 13 | <1e-4 | −0.0028 [−0.0035, −0.0021] |
| L17H3 | 117 | 15 / 0 | 12 | 0.0001 | −0.0005 [−0.0013, +0.0003] |
| L17H4 | 130 | 2 / 0 | 1 | 0.5 | +0.0011 [+0.0008, +0.0014] |
| L17H5 | 128 | 4 / 0 | 4 | 0.125 | −0.0007 [−0.0010, −0.0005] |
| L17H6 | 125 | 7 / 0 | 5 | 0.016 | +0.0006 [+0.0003, +0.0009] |
| L17H7 | 124 | 8 / 0 | 7 | 0.008 | −0.0004 [−0.0007, −0.0000] |
| L17H8 | 114 | 18 / 0 | 16 | <1e-4 | −0.0025 [−0.0032, −0.0019] |
| L17H9 | 117 | 15 / 0 | 13 | 0.0001 | −0.0018 [−0.0023, −0.0014] |
| L17H10 | 128 | 4 / 0 | 4 | 0.125 | −0.0006 [−0.0010, −0.0003] |
| L17H11 | 122 | 10 / 0 | 10 | 0.002 | −0.0009 [−0.0013, −0.0005] |
| L17H12 | 119 | 13 / 0 | 12 | 0.0002 | −0.0024 [−0.0030, −0.0018] |
| L17H13 | 122 | 10 / 0 | 7 | 0.002 | +0.0002 [−0.0002, +0.0005] |
| L17H14 | 126 | 6 / 0 | 6 | 0.031 | −0.0014 [−0.0017, −0.0011] |
| L17H15 | 125 | 7 / 0 | 6 | 0.016 | −0.0007 [−0.0010, −0.0005] |

- [M] No head gains a problem. 13 of 16 heads lose significantly on their own (p < 0.05). H4, H5 and H10 do not (2 to 4 lost).
- [M] The largest single-head losses: H1 19, H8 18, H2 17, H3 15, H9 15, H12 13.
- [M] Single-head losses sum to 165, against 53 for all heads together. Together the heads break only 52 distinct problems.
  - 36 of the 53 all-heads losses are also lost by at least one single head. 17 are lost only when heads are patched together.
  - 16 problems are lost by some single head but solved by the all-heads arm.
- [M] Logp: the single-head changes sum to −0.0173, 91% of the all-heads −0.0190.
  The largest are H1 −0.0031, H2 −0.0028, H8 −0.0025, H12 −0.0024, H9 −0.0018.
- [I] The damage is spread over about six heads (H1, H8, H2, H3, H9, H12), not concentrated in one.
  Their failures overlap heavily: the same hard problems fall to several heads.
  In teacher-forced logp the heads add up almost linearly. In generation a single head is often enough to tip a near-tied problem.

## How the patterns differ

`patterns.py`: each model's own layer-17 pattern on prompt + intact reply (one pass, as in the teacher run), all 132 problems.
Means over answer-token queries. JS is the Jensen-Shannon divergence between the two models' patterns (nats).

| Head | JS | Entropy intact → gated | Sink | On the 5 examples | On the question | On the answer so far |
|---:|---:|---|---|---|---|---|
| 0 | 0.062 | 2.78 → 3.16 | 0.47 → 0.43 | 0.06 → 0.11 | 0.19 → 0.16 | 0.27 → 0.29 |
| 1 | 0.095 | 2.84 → 3.18 | 0.28 → 0.23 | 0.04 → 0.07 | 0.28 → 0.25 | 0.40 → 0.45 |
| 2 | 0.110 | 3.25 → 3.60 | 0.15 → 0.11 | 0.05 → 0.10 | 0.27 → 0.26 | 0.53 → 0.53 |
| 3 | 0.060 | 3.56 → 4.03 | 0.28 → 0.22 | 0.08 → 0.14 | 0.20 → 0.18 | 0.44 → 0.46 |
| 4 | 0.025 | 1.19 → 1.29 | 0.68 → 0.66 | 0.01 → 0.01 | 0.01 → 0.01 | 0.30 → 0.32 |
| 5 | 0.034 | 1.47 → 1.49 | 0.60 → 0.62 | 0.02 → 0.02 | 0.05 → 0.03 | 0.34 → 0.34 |
| 6 | 0.017 | 2.05 → 2.01 | 0.12 → 0.10 | 0.01 → 0.01 | 0.03 → 0.03 | 0.83 → 0.86 |
| 7 | 0.053 | 4.16 → 4.39 | 0.26 → 0.28 | 0.34 → 0.37 | 0.07 → 0.05 | 0.33 → 0.30 |
| 8 | 0.112 | 2.84 → 3.23 | 0.34 → 0.29 | 0.06 → 0.11 | 0.38 → 0.37 | 0.23 → 0.23 |
| 9 | 0.084 | 2.63 → 2.71 | 0.26 → 0.24 | 0.02 → 0.02 | 0.16 → 0.15 | 0.56 → 0.59 |
| 10 | 0.098 | 2.90 → 3.14 | 0.27 → 0.21 | 0.04 → 0.05 | 0.25 → 0.25 | 0.45 → 0.49 |
| 11 | 0.085 | 2.31 → 2.59 | 0.45 → 0.37 | 0.02 → 0.04 | 0.20 → 0.21 | 0.33 → 0.38 |
| 12 | 0.099 | 3.54 → 3.90 | 0.08 → 0.07 | 0.05 → 0.09 | 0.36 → 0.34 | 0.51 → 0.50 |
| 13 | 0.059 | 3.68 → 4.15 | 0.07 → 0.07 | 0.07 → 0.14 | 0.22 → 0.19 | 0.65 → 0.60 |
| 14 | 0.061 | 2.59 → 2.82 | 0.26 → 0.22 | 0.03 → 0.04 | 0.13 → 0.11 | 0.57 → 0.63 |
| 15 | 0.041 | 3.24 → 3.19 | 0.17 → 0.19 | 0.06 → 0.06 | 0.14 → 0.11 | 0.64 → 0.64 |

Full table, including previous-token, digit and distance measures: `results.json` (`patterns`).

- [M] In most heads the gated pattern is more spread out: entropy rises by 0.2 to 0.5 nats in 11 of 16 heads.
  In the most damaging heads the sink loses 0.04 to 0.05, and the worked examples get about twice the weight (e.g. H2 0.05 → 0.10, H13 0.07 → 0.14).
- [M] Across the 16 heads, rank correlation with problems lost: JS 0.67, the rise in weight on the examples 0.69,
  the rise in entropy 0.56. Sixteen heads only, so these are rough.
- [M] Heads that barely change are the sink-heavy ones (H4 0.68 sink, H5 0.60) and the previous-token head H6
  (0.31 on the previous token, 0.83 on the answer so far). They also lose the least.

### Sample prompts

Picked by rule (shortest question in each group). Heads shown: the three that lose the most (H1, H8, H2) and the one that loses the least (H4).
Panels are queries × keys over the question tokens only; weight on the examples and the first token is not drawn.

- `gsm-212`, lost by all-heads L17: ![](heatmap_lost_by_all_heads_gsm-212.png)
- `gsm-222`, lost by some single head but not by L17: ![](heatmap_lost_by_single_heads_only_gsm-222.png)
- `gsm-061`, never lost by any arm: ![](heatmap_never_lost_gsm-061.png)

What the heads do on `gsm-212` ("Liam is 16 years old now. Two years ago, Liam's age was twice the age of Vince. How old is Vince now?"):

- H1, intact: the number tokens ("1", "6") and later clauses look back sharply at the subject "Liam".
  Gated: that lookup weakens and spreads; "1" looks at "is" instead.
- H8, intact: mostly outside the question (sink); one sharp lookup from "is" in "How old is Vince" back to "Vince" in the earlier clause.
  Gated: keeps that lookup but adds diffuse weight on the early tokens "Liam", "is".
- H2, intact: sharp structural lookups: "," after "ago" → "Liam", "twice" → "was", the final "Vince" → "now".
  Gated: blurrier; the "Liam" and "now" lookups mostly disappear.
- H4, intact: local weight on the last few tokens, plus the sink. Gated: nearly the same.
- [I] In the damaging heads the gated model keeps roughly where to look but loses the sharp single-token lookups
  (subject, quantity, time word), and spreads weight onto the worked examples. These are readings of three heatmaps; they need a count.

### Caveat: the gated pattern depends on the pass

See "The gated model amplifies float rounding" in `../README.md`.
On the 41 short problems the L17 arm got wrong, the gated question-row pattern from generation (prompt alone, then cached decoding) was compared with this one-pass pattern.
- [M] Mean L1 distance per question row: 0.109 between the two gated computations, against 0.290 between one-pass gated and intact.
  By head, procedure 0.045 (H7) to 0.172 (H12); intact vs gated 0.143 (H7) to 0.473 (H12).
- [I] A single heatmap's gated panel carries a large procedure-dependent part. The per-head averages over 132 problems
  rank heads the same way under both, but they were not recomputed under the generation procedure.

## Viewer exports (runs only, not committed)

- `full_patterns_intact_reply.npz`: 111 problems with ≤72 question tokens, prompt + intact reply in one pass.
  Examples collapsed to one column each.
- `full_patterns_l17_reply.npz`: 41 of those, the L17 arm's wrong reply, computed like generation.
- `full_keys/<name>.<intact|l17>.npz`: 49 problems, every key column, float16, rows checked to sum to 1.

## Do the L17 arm's arithmetic slips reproduce?

`arithmetic_slips.py`, outputs in `arithmetic_slips.json`. Nine `<<...=...>>` calculations the L17 arm got wrong.
Three models decoded together (intact, gated, L17 arm), greedy, 12 tokens. The first number written is scored.
Formats: `bare` "2+2*8=", `calculator` "<<2+2*8=", `in_context` the 5-shot prompt, question and the L17 arm's own reply up to that "=".

| Calculation (L17 wrote) | Format | Intact | Gated | L17 arm |
|---|---|---|---|---|
| 2+2*8 (20, true 18) | bare / calculator / in context | 16 ✗ / 20 ✗ / 18 ✓ | 16 ✗ / "18+2*8=…" (scored ✓, rambles) / 18 ✓ | 16 ✗ / 20 ✗ / 20 ✗ |
| 4*125-2 (500, 498) | bare / calculator / in context | 1000 ✗ / 500 ✗ / 498 ✓ | 250 ✗ / 250 ✗ / 50 ✗ | 1000 ✗ / 500 ✗ / 500 ✗ |
| 7-55 (25, −48) | bare / calculator / in context | 100 ✗ / 1e11 ✗ / 48 ✗ | 1e10 ✗ / 1e11 ✗ / 6 ✗ | 10 ✗ / 1e11 ✗ / 25 ✗ |
| 2*(9+360) (756, 738) | bare / calculator / in context | 1080 ✗ / 720 ✗ / 756 ✗ | 1080 ✗ / 2940 ✗ / 720 ✗ | 1080 ✗ / 696 ✗ / 756 ✗ |
| 165/7 (23, 23.57) | bare / calculator / in context | 165 ✗ / 23.57 ✓ / 23 ✗ | 165 ✗ / 20.56 ✗ / 23 ✗ | 105 ✗ / 23.57 ✓ / 23 ✗ |
| 7/13*(60-24-10) (10, 14) | bare / calculator / in context | 120 ✗ / 240 ✗ / 10 ✗ | 2400 ✗ / 1.2e11 ✗ / "7/13*26=14" (scored ✗, ends right) | 120 ✗ / 360 ✗ / 10 ✗ |
| 10*6.50+6*6 (91, 101) | bare / calculator / in context | 10 ✗ / 71 ✗ / 91 ✗ | 120 ✗ / 102 ✗ / 10 ✗ | 10 ✗ / 78.5 ✗ / 91 ✗ |
| 6000-950-300 (5150, 4750) | bare / calculator / in context | 6000 ✗ / 6000 ✗ / 5150 ✗ | 6000 ✗ / 10000 ✗ / 4750 ✓ | 6000 ✗ / 6000 ✗ / 5150 ✗ |
| 80-32-24-24 (12, 0) | bare / calculator / in context | 120 ✗ / 80 ✗ / 12 ✗ | 160 ✗ / 1e11 ✗ / 12 ✗ | 16 ✗ / 16 ✗ / 12 ✗ |

Cells show the first number written; exact outputs are in the json. Scoring by first number misreads two gated outputs, marked in the table.
- [M] In context, the L17 arm writes its original wrong number in 9 of 9 cases. It is deterministic.
- [M] Given the same context (the L17 arm's reply up to the "="), the intact model writes the same wrong number in 7 of 9.
  It gets only 2+2*8 (18) and 4*125-2 (498) right.
  The gated model repeats the slip in 2 of 9 (165/7, 80-32-24-24) and gets 2 right (2+2*8, 6000-950-300).
- [M] Out of context the 0.6B base model is a poor calculator. Bare: 0 of 27 right. Calculator style: 3 of 27 right.
  In calculator style the intact model itself writes 20 for 2+2*8 and 500 for 4*125-2, the L17 arm's slips.
- [I] Most slips are not made at the "=" by layer 17. The earlier text the L17 arm wrote already leads the intact model
  to the same number. For 2+2*8 and 4*125-2 the L17 patterns tip the intact model into an error it also makes out of context.
