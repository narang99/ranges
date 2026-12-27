# Attention-layer noising on GSM8K

Which layers' attention patterns break the intact model's maths answers when they come from the gated model?

- Intact model: Qwen3-0.6B-Base (revision `da87bfb6`), fp32.
- Gated model: the same weights with the open-start band gate `qwen3-0.6b-mlp-open-w4-seed0` on all 28 layers.
  It keeps 9.8% of MLP values and fills the rest with the median.
- Noising arm `Lk`: the intact model runs, and in layer k all 16 heads take the gated model's softmax weights.
  This happens at every prompt and generated token. Values still come from the intact model.
  The gated model reads the same text as the arm at every step, so its patterns belong to that text.
- References: `intact` (no patch), `all` (all 28 layers patched, as in 12-24.6), `gated` (the gated model answers).
- Problems: the 132 GSM8K problems the intact model solved in `qwen3-0.6b-open-benchmarks`.
  Same 5-shot prompts (256 test items, seed 0), greedy decoding, 256 new tokens, strict `#### N` answer.
  An answer counts as right when it matches the intact model's saved answer.

## Commands

```
CONFIG=experiments/qwen3-sentiment-direction/attention-layer-noising/config.yaml
RUN="python experiments/qwen3-sentiment-direction/attention-layer-noising/run.py --config $CONFIG"
# noise check: four arms at decoding batch 4
$RUN --mode generate --tag noise-chunk4 --arms intact all L2 L14 --chunk-size 4
# main: 31 arms at decoding batch 8, then teacher forcing at batch 4
$RUN --mode generate
$RUN --mode teacher
# noise check of the teacher pass: four arms at batch 1
$RUN --mode teacher --tag noise-chunk4 --arms intact all L2 L14 --teacher-chunk-size 1
# tables, results.json and the plot (no model needed; reads runs/attention-layer-noising/)
python experiments/qwen3-sentiment-direction/attention-layer-noising/analyze.py
```

- Ran on a Colab T4 (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), torch 2.14.1+cu130, transformers 5.24.1.
- The gate file is gitignored. It was uploaded to the VM (sha1 `a30eb022a37361614af991e70de8ff3ecc02e4cc`).
- Raw outputs: `runs/attention-layer-noising/<tag>/{generate,teacher}.jsonl` (gitignored).
  Each line holds one (problem, arm), with the reply or the answer log-probability.

## How batching is kept out of the result

The earlier head search failed partly because one swap read differently in a batch and alone (12-25.8).
The 12-24.6 baseline also changed from 28 to 21 of 132 with a different batch size.

- One problem at a time. A batch holds several arms of the same problem, so every row has the same length.
  There is no padding.
- Every prompt pass runs at batch size 1. The intact model reads the prompt once per arm, and the cache is copied into a row.
  Only decoding steps are batched.
- Attention is the eager maths with heads grouped by key head (`src/ranges/attention_patching.py`).
  It matches the library's eager attention to float rounding (tested).
- Noise check: the same four arms (`intact`, `all`, `L2`, `L14`) at decoding batch 4 instead of 8.
  L2 and L14 were picked before any result.

## Noise check

- Decoding batch 4 against batch 8, same arms. Solved out of 132 and per-problem agreement:
  - `intact` 132 and 132, same outcome on 132 problems.
  - `L2` 121 and 121, same on 132.
  - `L14` 93 and 93, same on 132.
  - `all` 22 and 22, same on 128 (2 flip each way).
- Teacher forcing at batch 1 against batch 4: the largest per-token answer log-probability difference is 1.4e-6 nats.
- [I] With batch-1 prompts and no padding, single-layer outcomes do not depend on the batch.
  The all-layer arm sits on near-ties for a few problems.
- The earlier all-layer swap (12-24.6, left-padded batch 4) solved 33. Here it solves 22, and only 16 problems are solved
  in both. The 33 was partly a padding effect.

## Results

Solved out of the 132, with the paired change against `intact` (points ± 1.96 SEM) and an exact McNemar p.
Answer logp is the per-token log-probability of the intact model's correct answer, averaged over problems.
The last column is (logp_L − logp_intact) / (logp_all − logp_intact), with a 95% bootstrap interval over problems.

| Arm | Solved | Change (pts) | Lost / gained | McNemar p | Answer logp | Share of all-layer logp drop |
|---|---:|---:|---:|---:|---:|---:|
| intact | 132 | +0.0 ± 0.0 | 0 / 0 | 1 | -0.127 |  |
| gated | 22 | -83.3 ± 6.4 | 110 / 0 | 0 | -0.3018 |  |
| all | 22 | -83.3 ± 6.4 | 110 / 0 | 0 | -0.2623 |  |
| L0 | 132 | +0.0 ± 0.0 | 0 / 0 | 1 | -0.127 | 0.00 [-0.00, 0.00] |
| L1 | 128 | -3.0 ± 2.9 | 4 / 0 | 0.125 | -0.1277 | 0.01 [0.00, 0.01] |
| L2 | 121 | -8.3 ± 4.7 | 11 / 0 | 0.001 | -0.1287 | 0.01 [0.01, 0.01] |
| L3 | 119 | -9.8 ± 5.1 | 13 / 0 | 0.0002 | -0.1283 | 0.01 [0.00, 0.01] |
| L4 | 116 | -12.1 ± 5.6 | 16 / 0 | 0 | -0.1246 | -0.02 [-0.03, -0.01] |
| L5 | 115 | -12.9 ± 5.7 | 17 / 0 | 0 | -0.1288 | 0.01 [0.01, 0.02] |
| L6 | 112 | -15.2 ± 6.1 | 20 / 0 | 0 | -0.133 | 0.04 [0.04, 0.05] |
| L7 | 111 | -15.9 ± 6.3 | 21 / 0 | 0 | -0.1298 | 0.02 [0.00, 0.04] |
| L8 | 109 | -17.4 ± 6.5 | 23 / 0 | 0 | -0.1358 | 0.07 [0.06, 0.07] |
| L9 | 112 | -15.2 ± 6.1 | 20 / 0 | 0 | -0.1266 | -0.00 [-0.02, 0.01] |
| L10 | 114 | -13.6 ± 5.9 | 18 / 0 | 0 | -0.1404 | 0.10 [0.09, 0.11] |
| L11 | 106 | -19.7 ± 6.8 | 26 / 0 | 0 | -0.1321 | 0.04 [0.03, 0.05] |
| L12 | 103 | -22.0 ± 7.1 | 29 / 0 | 0 | -0.135 | 0.06 [0.05, 0.07] |
| L13 | 111 | -15.9 ± 6.3 | 21 / 0 | 0 | -0.1295 | 0.02 [0.01, 0.03] |
| L14 | 93 | -29.5 ± 7.8 | 39 / 0 | 0 | -0.141 | 0.10 [0.09, 0.12] |
| L15 | 105 | -20.5 ± 6.9 | 27 / 0 | 0 | -0.1406 | 0.10 [0.09, 0.11] |
| L16 | 102 | -22.7 ± 7.2 | 30 / 0 | 0 | -0.1385 | 0.09 [0.07, 0.10] |
| L17 | 79 | -40.2 ± 8.4 | 53 / 0 | 0 | -0.146 | 0.14 [0.12, 0.16] |
| L18 | 101 | -23.5 ± 7.3 | 31 / 0 | 0 | -0.1362 | 0.07 [0.05, 0.08] |
| L19 | 101 | -23.5 ± 7.3 | 31 / 0 | 0 | -0.13 | 0.02 [0.01, 0.04] |
| L20 | 107 | -18.9 ± 6.7 | 25 / 0 | 0 | -0.1327 | 0.04 [0.03, 0.06] |
| L21 | 104 | -21.2 ± 7.0 | 28 / 0 | 0 | -0.1352 | 0.06 [0.05, 0.07] |
| L22 | 111 | -15.9 ± 6.3 | 21 / 0 | 0 | -0.1264 | -0.00 [-0.01, 0.00] |
| L23 | 124 | -6.1 ± 4.1 | 8 / 0 | 0.0078 | -0.127 | 0.00 [-0.00, 0.00] |
| L24 | 120 | -9.1 ± 4.9 | 12 / 0 | 0.0005 | -0.1274 | 0.00 [-0.00, 0.01] |
| L25 | 118 | -10.6 ± 5.3 | 14 / 0 | 0.0001 | -0.1291 | 0.02 [0.01, 0.02] |
| L26 | 117 | -11.4 ± 5.4 | 15 / 0 | 0.0001 | -0.1284 | 0.01 [0.01, 0.02] |
| L27 | 126 | -4.5 ± 3.6 | 6 / 0 | 0.0312 | -0.1273 | 0.00 [-0.00, 0.01] |

![solved by layer](solved_by_layer.png)

- [M] Every single-layer arm only loses problems. No layer gains one.
- [M] From L2 to L27 every layer loses significantly (p ≤ 0.031). L0 changes nothing; L1 loses 4 (p = 0.125).
- [M] L17 alone loses 53 of the 110 problems the all-layer arm loses. Next: L14 39, L18 and L19 31, L16 30, L12 29.
- [M] Damage peaks in layers 11 to 21. The first two layers and L23 and L27 matter least.
- [M] Answer logp: the single-layer shares add up to 1.01 of the all-layer drop. The largest are L17 0.14,
  L14 0.10, L15 0.10, L10 0.10 and L16 0.09.
  [I] On teacher-forced text the layers act roughly additively. No layer is a bottleneck in logp.
  But in generation, one layer (L17) already loses half the problems.
- [M] Overlap of the problems each layer breaks (intact right, arm wrong):
  - Any single layer breaks 91 problems. 81 of them are also broken by the all-layer arm, which breaks 110.
  - Union of the most damaging layers: top 1 (L17) 53, top 3 71, top 5 81, top 10 86.
  - Problems broken by exactly 1 layer: 18. By 2 to 5 layers: 32. By 10 or more: 26.
  - Jaccard of broken sets, top layers: L17-L14 0.46, L17-L19 0.40, L19-L16 0.42, L18-L16 0.17.
    L14 breaks 10 problems that L17 does not.
  - [I] A few middle layers account for most single-layer losses, and they mostly hit the same hard problems.
    No single layer reproduces the all-layer collapse: 29 of its 110 losses happen only when all layers are patched.
- [M] The gated model and the all-layer arm both solve 22, but only 8 problems are the same.

Full numbers, broken problems per layer, and the noise check: `results.json`.

## The gated model amplifies float rounding

Found while exporting layer-17 patterns for a viewer (`l17-heads/full_patterns.py`).
The gated model gave different question-token patterns for the same prompt when the text after it differed.

- Check (`gsm-007`, Colab T4, fp32): the same 1,308-token prompt, read in three passes of different total length.
  The passes were prompt + intact reply (1,350 tokens), prompt + L17-arm reply (1,343), and the prompt alone (1,308).
- [M] Intact model: the layer-17 pattern on the question rows differs by at most 5.8e-6 between the passes.
  cuBLAS picks different kernels for different lengths, so rounding differs. float16 storage hides it.
- [M] Gated model: the same rounding moves layer-0 MLP activations by 2e-5. Gate decisions on the prompt that flip
  between the 1,350-token pass and the shorter passes:

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flipped cells | 1 | 17 | 95 | 427 | 1,303 | 3,356 | 6,895 | 11,290 | 16,191 | 28,961 | 62,040 | 90,854 | 110,600 |

- [M] Raw MLP activations on the prompt differ by up to 3.5e-2 at layer 1, 5.8e-2 at layer 2 and 0.17 at layer 3.
  The gated layer-17 pattern on the question rows differs by up to 0.24.
- [I] The cause is the band gate's hard thresholds. A value that sits on a threshold switches between kept and
  median-filled under a 1e-5 change, and the switches compound with depth (about 3% of prompt cells by layer 16).
  So the gated model's state on a prefix is fixed only up to float rounding, which depends on the pass length.
- What this means for the results above:
  - Each run uses one fixed procedure. Generation always reads the prompt alone at batch 1, then decodes with the cache.
    Teacher forcing reads prompt + intact reply in one pass, shared by all arms of a problem.
    So arms are compared on identical donor computations, and reruns repeat exactly.
  - The noise checks measure how much the procedure's details matter.
    Single-layer arms and intact: identical outcomes. All-layer arm: 4 of 132 flip. Teacher logp: within 1.4e-6.
  - The gated pattern of a problem is "the gated pattern under this procedure". Problem-level outcomes of the gated
    model and the all-layer arm are the most exposed.
  - `question_patterns.npz`, `pattern_stats.json` and `full_patterns_intact_reply.npz` all use the one-pass text.
    They agree with each other. `full_patterns_l17_reply.npz` follows generation, so its question rows can differ.
- Not yet tested: how often this changes answers of the gated model itself, or whether float64 removes it.

## Follow-up

- Layer 17, one head at a time: `l17-heads/README.md`.
