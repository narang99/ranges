# Raw research log: band gates (ranges)

How to read this file
- Times are IST, 2026. "Session xxxx" is the first four characters of the transcript id.
- [M] = measurement. [I] = interpretation. [P] = plan or proposal.
- KL is KL(intact || gated), nats per position, unless said otherwise. "Kept" is the share of gated cells left untouched.
- "Held-out" = WikiText-2 validation (about 24k tokens) unless said otherwise. IMDB = IMDB test text.
- Paths are relative to /Users/hariomnarang/Desktop/personal/ranges unless absolute.
- Built on 2026-12-25 from the transcripts by a subagent, then checked against the result files.
- Sources: transcripts (12-06, 12-07, 12-08, 12-09, 12-13, 12-24, 12-25), repo READMEs, git log, and the worktree `.claude/worktrees/mask-learn-on-every`.
- The gate: a value inside a neuron's learned band (lo, hi) is replaced by that neuron's calibration median. Values outside are kept. "Pairs" or "intervals" add extra bounded keep ranges inside the band.

---

## Before 12-06 (known only from the repo; first commit f204806 is dated 12-06 00:23)

The dates of these runs are not found. They were committed together in f204806. The transcripts start at 12-06 00:49.

### B1. Learned two-tail thresholds, Qwen3-8B, MLP writer
- Question: can thresholds learned per neuron beat a fixed p5/p95 band?
- Setup: Qwen/Qwen3-8B (post-trained, not Base), layers 28-35, input to `mlp.down_proj`, 98,304 neurons. Loss = KL + 2 x active share. Start p5/p95. Calibration 24,000 WikiText-2 train tokens, training next 100,000 tokens. H200, bf16.
- [M] Held-out, 23,916 positions: fixed p5/p95 kept 9.99%, KL 0.1227, loss change +0.0460. Learned (lr 0.01, 1 epoch, 81 steps, seed 0) kept 8.01%, KL 0.0569, loss change +0.0134.
- [M] Benchmarks (500 items each, GSM8K 128): intact / p5-p95 / learned: MMLU 69.4 / 69.8 / 69.8. ARC-easy acc 81.4 / 81.4 / 81.8. ARC-challenge acc 55.4 / 54.4 / 54.2. HellaSwag acc_norm 75.2 / 75.6 / 74.8. WinoGrande 69.4 / 69.4 / 69.6. GSM8K 88.3 / 91.4 / 89.8.
- [I] Benchmarks barely move when only the last 8 layers are gated.
- Evidence: `experiments/learned-thresholds/report.md`, `README.md`.

### B2. Seed stability of B1
- Setup: lr 0.01 for 1 epoch against lr 0.0003 for 30 epochs, constant schedule. Batch-order seeds 0, 1, 2.
- [M] lr 0.01: offset Pearson 0.396, median offset SD 0.0571 widths, 28,241 neurons unstable (28.728%). lr 0.0003: Pearson 0.965, SD 0.0065, 1 unstable neuron (0.001%).
- [M] Held-out KL lr 0.01: 0.05685, 0.05579, 0.05747 at about 8.0% kept. lr 0.0003: 0.05834, 0.05848, 0.05841 at about 7.8% kept.
- [M] Where thresholds land (30 epochs, seed 0): median hi p96.04, median lo p3.96. For attention: p97.40 and p2.59.
- Evidence: `experiments/learned-thresholds/stability.md`, root `README.md`.

### B3. Same method on the attention writer, Qwen3-8B
- Setup: input to `self_attn.o_proj`, layers 28-35, 32,768 channels. Same data and objective.
- [M] Held-out: p5/p95 kept 11.49%, KL 0.0290. Learned (0.0003 x 30, seed 0) kept 6.23%, KL 0.0269 (three seeds 0.02693, 0.02708, 0.02712). Offset Pearson 0.990 against 0.761 for lr 0.01.
- [M] Next-token loss drops slightly: -0.0115 for learned, -0.0060 for p5/p95.
- [M] GSM8K 88.3 intact, 90.6 both gates.
- Evidence: `experiments/attention-writer/report.md`, `stability.md`.

### B4. Fit on refusal prompts (harmful + harmless), Qwen3-8B layers 28-35
- Setup: 256 chat prompts, 6,277 tokens per epoch, 960 Adam steps, lr 0.0003, seed 0.
- [M] Harmful prompts, 32 held out, KL: fixed 0.2856, WikiText fit 0.1238, prompt fit 0.0810. Harmless: 0.3709, 0.1904, 0.1121.
- [M] On WikiText: fixed 0.1227, WikiText fit 0.0583, prompt fit 0.0977. So the prompt fit is worse on WikiText than the WikiText fit.
- Evidence: `experiments/refusal-corpus/report.md`, `metrics.json`.

### B5. Harmful-only against harmless-only fits, Qwen3-8B, all 36 layers
- Question: do ranges differ between two datasets?
- Setup: 128 prompts per category, 30 epochs, lr 0.0003, seed 0.
- [M] Harmful prompts: fixed p5/p95 KL 1.7731 (kept 14.65%). Harmful fit 0.5885. Harmless fit 0.6379. Harmless prompts: fixed 2.0635, harmful fit 0.7210, harmless fit 0.6182.
- [M] WikiText: fixed 1.0532, harmful fit 0.8970, harmless fit 0.8676.
- [M] Slices kept by one fit and replaced by the other are listed for the top channels (example: L32 N4110 lower slice fires on 74.34% of harmful, 59.37% of harmless, 28.59% of WikiText tokens).
- One seed per category, so the difference was never compared with seed noise. The user was not reminded of this experiment until 12-13.
- Evidence: `experiments/refusal-corpus-split/report.md`, `slices.md`.

---

## 12-06

### 12-06.1 Review of the multi-interval handoff (PR 1), session 1f34, 00:49 to 01:06
- User goal, verbatim (00:57): "if i had a neuron with >p75 open, then maybe it has two ranges. we also want to test on narrow sets to see if a small disjoint range opens up other than the top range. the final goal is to actually pinpoint disjoint ranges if they exist when the threhsolds are learned on different datasets (imagine bio and code)"
- Decisions: start tails at p5/p95 and never from an older model (user). Ten pairs, one random centre in each of ten slices of the band. Pairs stored as centre and half-width, clamped at 0, so a closed pair can reopen. Separate `init_seed`.
- [I] Known design problem: a pair inside an already open tail changes nothing, so it gets no gradient.
- Evidence: `docs/multi-interval-handoff.md`, commits 075abc2, 8fb5d9e.

### 12-06.2 Ten-interval gate on Qwen3-8B, layers 28-35, 01:06 to 11:47
- Question: do neurons use disjoint activation ranges, and do they reproduce across seeds?
- Setup: Colab L4 (A100 refused), bf16, batch 8 as 2 x 4, 81 steps per epoch, 30 epochs, Adam constant lr 0.0003, weight 2, window 0.05, init_seed 0. Seeds 0, 1, 2. Runs `qwen3-pairs-seed{0,1,2}-init0`, `qwen3-stable-seed0` (two-tail rerun on the L4). About 1.8 hours per pairs run, 19.3 GB peak.
- Failure: the first L4 was reclaimed after about 2.9 hours. A finished seed 0 was lost with it. Later runs were packed and downloaded as each finished.
- Failure: the first held-out eval failed because of a broken two-seed config. Fixed at 11:09.
- [M] Held-out: p5/p95 kept 9.91%, KL 0.1281. Two-tail seed 0 kept 7.81%, KL 0.0615. Pairs seeds 0, 1, 2: KL 0.0464, 0.0461, 0.0458 at 7.58%, 7.59%, 7.57%. Loss change +0.0196 (two-tail) and +0.0190 to +0.0206 (pairs).
- [M] Training text (last epoch): two-tail 0.0460 at 7.57%, pairs 0.0292 and 0.0293 at 7.36% and 7.38%. That was reported first as "about 37%" lower. The held-out gain is about 25%.
- [M] The same two-tail recipe gave 0.0583 on an H200 and 0.0615 on the L4. Compare gates on the same hardware only.
- [M] Seeds: full keep mask Jaccard 0.94. Cells kept only by pairs: mean Jaccard 0.65 on about 6,000 neurons (6%).
- [M] Ranges found again in seed 1, by width in percentile points: 0.1-0.5: 42%. 0.5-1: 81%. 1-2: 88%. 2-5: 89%. 5 or more: 85%.
- [M] About 4,160 neurons (4.2%) keep a range at least 1 point wide. About 1,000 (1.0%) keep two or more. About 85% of pairs close.
- [M] Ranges sit just inside the tails. By centre: p5-10: 3,739. p10-20: 1,046. p20-40: 265. p40-60: 3. p60-80: 296. p80-90: 1,165. p90-95: 3,720.
- [M] About 275 neurons, mostly layer 35, reproducibly keep a range reaching into p20-40 or p60-80. Example: L35 N8724, two-tail keeps above p65, both seeds keep p58-92 and above p95.
- [M] p75 readout: 81 neurons had two-tail hi below p75, 53 in layer 35. Pairs seeds raised hi for 52-53 of the 53. Each seed kept a range above the two-tail hi for 21.
- Corrected the same day: percentiles were first interpolated from p5, p50, p95 only. That put islands at p15-40 and made 0.05 widths equal "3 to 4 points". The exact 0.5-point grid (calibration rerun 11:43, bit identical) puts those islands at p6-10, and 0.05 widths at a median of 0.95 points. Example neurons L29 N5007, L31 N8365 and L30 N9446 were first shown with the wrong percentiles.
- Evidence: `experiments/multi-interval-thresholds/README.md`, `results/`, `plots/`, `runs/colab/unpacked/runs/`, `runs/analysis/`. Commits 3f2659c, 4448a1c, c1ebafa.

### 12-06.3 Cosine decay for the ten-interval gate, 11:22 to 14:42. UNFINISHED
- Question: does learning-rate decay make narrow ranges reproduce? The user: "lets try this. the decay thing."
- [M] Seed 0 only, training text, last epoch: KL 0.0285, kept 8.33%, pairs closed 81.3%. Constant rate: 0.0292, 7.36%, 85.0%.
- Failure: the VM vanished at about 14:31 in the middle of seed 1. Seed 1 and the held-out eval were lost. The VM still billed 2.73 units an hour although `colab sessions` listed nothing. It was stopped by hand.
- The user said "wait" at 14:41 and never asked for the rerun. The seed question stays open.
- [I] The run was not a fair test. It decayed from the same 3e-4 peak, so its mean rate was half the constant run.
- Evidence: `experiments/multi-interval-thresholds/train_cosine.yaml`, `results/`.

### 12-06.4 Literature searches (related work, model diffing), 14:28 to 14:45
- [I] By search agents: no work found that learns two tails plus interior intervals per neuron against output KL. Closest: NeuronLens, JumpReLU SAEs, CATS / CHESS / TEAL / SCAP, Optimal Ablation, Edge Pruning.
- [P] Suggested baselines, none of them run: magnitude thresholds at matched kept share, SCAP centring, learned replacement constants, NeuronLens bands, whole-neuron masks, symmetric gate.
- The transcript of the Neel Nanda video the user sent was not obtained, so nothing about it is verified.
- Evidence: `docs/literature.md`, commit 1835cdf.

### 12-06.5 Decision: move to Qwen3-0.6B, all layers, 14:54 to 15:13
- User (14:54): "the first thing we need to do is try a smaller model. the iteration speed is quite shit right now". User (15:03): "use qwen 0.6b . use L4, do all layers (just last layer is not useful)".
- Claude had suggested 1.7B for results to interpret and 0.6B for plumbing.
- Settings confirmed: median ablation, RMSNorm not frozen. User (14:55): "good we dont want it frozen. in m =y original tests frozen works worse". The data for that earlier test is not found in the repo.
- User decision (14:59): "dont start doing stuff lright now btw. we are just discussing."
- Toy models of superposition were discussed as ground truth and set aside. The user expected them to be "more continuous than standard transformers".

### 12-06.6 HumanEval on the Mac, Qwen3-0.6B-Base intact, 15:14 to 15:31
- [M] 92 of 164 problems run (stopped on the user's request): 41 pass, 51 fail (about 45%). Greedy, bf16, MPS.
- [I] Failures: about 40 wrong logic, 5 runaways at the 512-token cap, some stubs, some helpers cut off by the stop strings.
- Evidence: `runs/humaneval/qwen3-0.6b-base.jsonl`, `experiments/qwen3-small-generation/humaneval_first92.jsonl`.

### 12-06.7 Code review, session 05a6, 15:23 to 15:26
- The user asked what could be trimmed. Claude proposed cutting the benchmarks package.
- User decision (15:25): "we need the benchmarks actually. its an iomportant part of testing ablations."
- No code was changed.

### 12-06.8 Calibration ("poles") for Qwen3-0.6B-Base, 15:37 to 15:49
- [M] All 28 layers x 3,072 neurons = 86,016. p5, p50, p95 and a 201-level percentile grid from the first 24k WikiText-2 train tokens. About 69 MB.
- Decisions: always reuse this file. Hard-code the path and raise if missing (user). Store runs on S3 (user).
- Evidence: `runs/qwen3-0.6b-poles/`, `src/ranges/artifacts.py`, `ranges.env`, commit 01f6e37.

### 12-06.9 p5/p95 on every MLP layer breaks HumanEval, 15:48 to 15:51
- Setup: Qwen3-0.6B-Base, fp32, T4, 92 problems, MLP writer, all 28 layers, fixed p5/p95.
- [M] Pass: intact 42 of 92 (45.7%), p5/p95 9 of 92 (9.8%). Lost 33, gained 0.
- [M] Teacher-forced KL per token: all 14,872 tokens 0.489 (loss 0.937 to 1.427). Completion only, 4,418 tokens: 0.345 (loss 0.222 to 0.603).
- [I] KL is spread over nearly every token. Failures are one-token logic flips, plausible wrong algorithms and repetition.
- Failure: per-token KL ran out of memory at batch 8. Rerun at batch 2.
- Evidence: `experiments/qwen3-small-generation/README.md`, `qwen3-0.6b-humaneval/`, commit 65bac09.

### 12-06.10 General two-tail training on 0.6B, 15:52 to 15:58. STOPPED
- First launch failed: the calibration upload had no destination folder. Relaunched.
- [M] KL went 1.229 to 1.173 in 10 steps at lr 0.0003, kept 11%. Estimated 45 to 65 minutes.
- User stopped it (15:58): "wait then. stop the training. dont stop the vm" and asked "can we overfit the thresholds on this example itself?"
- README rows for this arm still say "pending".

### 12-06.11 Overfit the gate on one problem, HumanEval/2, 15:58 to 16:06
- Question (user): "can we overfit the thresholds on this example itself? lets see how they look."
- Setup: run `qwen3-0.6b-two-tail-overfit-humaneval2`. Text = prompt plus intact completion, 87 tokens. 1,000 steps, 217 s, start p5/p95, MLP writer, all 28 layers.
- [M] On the training text: KL 0.476 to 0.031, kept 14.4% to 11.0%.
- [M] Intact replies `return number - int(number)` and passes. p5/p95 replies `return 1 - (1 - 1 / 100) ** 100` and fails. The overfit gate gives the intact reply and passes.
- [M] The p5/p95 reply was different in the batched benchmark run (a `** 10 ** 10` loop). Claude's reading then: batching and padding change the output. On 12-13 Claude said the cause was not known.
- [M] Thresholds: median lo p4.4 (p10 to p90 of neurons: p2.8 to p5.8), median hi p95.6 (p94.2 to p97.2). A few hundred neurons moved far inward.
- Later table (12-13): KL on reply tokens 0.612 (p5/p95) and 0.024 (learned). Summed reply loss 3.425 intact, 4.903 p5/p95, 3.169 learned.
- Evidence: `experiments/qwen3-small-generation/overfit/` (`training.json`, `check_HumanEval-2.json`, thresholds png), commit 202fb35.

### 12-06.12 Activation differences at the divergence token, 16:09 to 16:20 and 16:50
- Setup: three models read the same text. Positions 81 (` return`, predicts ` number`) and 82 (` number`).
- [M] At ` return`, mean absolute difference in percentile points: intact vs p5/p95 21.3 (70% of neurons move 10+ points), intact vs learned 21.9 (72%), learned vs p5/p95 3.9 (8%).
- [I] The intact panels mostly show the median replacement itself. Only learned vs p5/p95 is sparse and readable.
- [M] Layer-27 neurons at ` return` (intact / p5-p95 / learned): 1663 p90.9 / p1.2 / p99.1. 915 p99.5 / p2.5 / p99.4. 937 p1.1 / p0.6 / replaced. 680 p99.1 / p50 / p0.5. 1312 p99.5 / p50 / p1.1.
- Never studied: 680, 1312, 887, which land in the opposite tail under the learned gate that still answers right.
- Evidence: `overfit/top_neurons_L27_return.md`, `top_neurons_L27_number.md`, `neuron_diffs_*.png`, commits 78631de, 7f3c6a2, 330eedf.

### 12-06.13 Neuron atlases for layer 27 (1940, 1663, 915, 937), 16:20 to 17:12
- Setup: intact model, 100,030 WikiText-2 tokens plus 92 HumanEval prompts with completions (14,964 tokens). Full activations (706 MB) in `runs/qwen3-0.6b-atlas-l27` and on S3.
- [M] 1940: 14.2% of code tokens above its learned hi against 4.0% of prose. Extreme spikes are first fragments of split words.
- [M] Haiku explain-then-detect for 1940, 40 tokens per tail: 0.575 high, 0.55 low, chance 0.5. Not distinguishable from chance.
- User (16:43): "no this is not enough. lets jhust do a simpler test." So Haiku grouped 200 random tokens per tail, blind to values.
- [M] 1663: 11.2% of code below lo against 4.3% of prose. The lowest 12 values are type annotations in `def` lines. Over 208 ` return` tokens in code: median +0.90, 51% above hi, 15% below lo.
- [M] 915: when ` return` is followed by a parameter name (20 cases) median p92.3, 50% above hi. Otherwise (188) p61.8, 9%.
- [M] 937: code is 9.5% of its low tail rate against 1.9% for prose. Low spikes are list-building code.
- Confounder found and fixed: position 0 of each WikiText window reads a fixed value for 1663. It filled 24 of 200 samples.
- Caveat: one judge per tail and no baseline grouping of middle tokens. Both tails also hold many word fragments.
- Session d17d (16:37 to 16:39) did a read-only literature review on atlases. It noted that 40 items give a standard error of about 0.08.
- Evidence: `experiments/qwen3-small-generation/atlas/`, commits 07f287f, 6971f86, 1fcf7a2, 20f6b0a, e91ee66.

### 12-06.14 Before-gate capture, 17:02 to 17:04
- [M] 937 at ` return`: intact -1.477 (p1.1). p5/p95 -1.727 (p0.6), kept. Learned +0.041 (p83.7) before the gate, then replaced.
- [M] 915 and 1663 are touched by neither gate at ` return`. Their flips under p5/p95 come from upstream.
- Evidence: `overfit/neurons_HumanEval-2.safetensors`, commit d2b8b7f.

### 12-06.15 Direct logit attribution (DLA), 19:49 to 20:04
- Question (user, 20:01): "we want to know whether a neuron which is ablated is actually part of the circuit being used by the intact model, this is the first step."
- [M] ` number` minus space at ` return`, intact +4.147, rebuilt exactly. 915 -0.125, 937 +0.006, 1663 +0.001. Neuron 27.974 alone -4.17 (raw ` number` logit: -4.09).
- [M] Layer-27 MLP total -1.63. Everything before it +5.77 intact, -1.13 in p5/p95.
- [M] ` number` logit split: intact +24.64 (attention +17.52, MLP +7.10). p5/p95 +22.81 (+11.37, +11.43). Learned +24.65 (+14.98, +9.66).
- [M] In the intact model, 76,941 neurons the learned gate would replace write +11.00. Setting them to the median removes only +0.85. The 9,075 kept neurons write -3.89.
- [I] The flipped layer-27 neurons look like symptoms, not causes.
- Corrected later the same day (12-06.22): the "large constant" sits in a few neurons with huge medians, and 0.85 is about what random signs give (0.76).
- Evidence: `overfit/dla_HumanEval-2.md`, `logit_attribution_HumanEval-2.*`, commits 6e65f04, ef51589.

### 12-06.16 Random group ablations in the intact model, 20:11 to 20:15
- Setup: 500 groups per set and size, set to the median at ` return` only.
- [M] Median change in the ` number` logit, replaced / kept: 1 neuron 0.0005 / 0.0041. 10: 0.0042 / 0.0236. 100: 0.016 / 0.119. No flips.
- [M] Kept neurons sit about 5 times further from their median (0.46 against 0.09).
- Corrected later: per unit of distance the gap is about 1.7 to 2 times, not 6 to 8.
- Failure: first version ran out of memory on full logits. Fixed in b52b9e8.
- Evidence: `overfit/ablate_random_HumanEval-2.safetensors`, commit f526558.

### 12-06.17 Set every replaced outlier to the median in the intact model, 20:24 to 20:29
- Question (user): "just ablate all the replaced neurons in their outliers claude. thats the strongest test"
- [M] 10,926 neurons beyond p10 or p90 at ` return`. p(` number`) 0.757 intact, 0.781 ablated at one token, 0.752 ablated at every token (868,997 values, 82 tokens). ` number` stays top.
- User (20:32): "this is a test we can do later on held out set when we dont opverfit though." It was never run on held-out problems.
- Evidence: `overfit/ablate_outliers_HumanEval-2.md`, commit efe8ab2.

### 12-06.18 Attention-pattern KL, 20:32 to 20:47
- [M] Mean over heads and tokens: p5/p95 0.127, learned 0.085. At ` return`: 0.143 and 0.103. Worst cell 11.9 and 2.19.
- [M] Sink heads: 247 of 448, all on token 0. Non-sink heads drift more: learned 0.106 against 0.068 for sinks. p5/p95: 0.154 against 0.105.
- [M] Baseline, four one-word prompt edits in the intact model: 0.014 over queries after the edit.
- [I] The learned gate moves attention about 6 times more than a harmless edit. The reviewer called this null weak (four edits, a different kind of change).
- Evidence: `overfit/attention_kl_*`, `head_sinks_*`, `perturb_attention_kl_*`, commits 805717e, 853b20d, ffe8552.

### 12-06.19 Per-head DLA, 20:50 to 20:52
- [M] All heads, ` number` minus space: intact +7.39, learned +5.14, p5/p95 +0.67.
- [M] Head 25.11: +6.18, +4.76, +3.70. Head 26.3: +5.32, +4.36, +3.40.
- [M] Per-head correlation with intact 0.993 learned, 0.986 p5/p95. Without the two big heads: 0.945 and 0.866 (reviewer).
- Corrected: Claude had said sink heads are harmless. Both key heads are classed as sinks.
- Parked by the user at 20:58: why these heads write less.
- Evidence: `overfit/head_dla_HumanEval-2*`, commit 0faf9a6.

### 12-06.20 Why neuron 937 moved, 20:58 to 21:13
- [M] Gate input +1.464 to +0.323. `up` -1.242 to +0.221. Either change alone removes most of the value.
- [M] Exact split through RMSNorm: MLPs in layers 20-26 give -1.01 of -1.14 (gate) and +1.12 of +1.46 (up). Norm row at most 0.05.
- [M] Neuron level: 5,581 neurons needed for half of the total size. Replaced neurons are 77% of those, base rate 88%.
- [M] By gate decision (gate input / up input): replaced in both -0.93 / +0.61. Kept in both (pure drift) -0.45 / +0.41. Pushed into the band -0.07 / +0.29. Pushed out +0.23 / -0.11.
- Corrected at 21:12: the first split called nearly all of it "the gate's own replacement". The better split gives about two thirds replacement, one third drift.
- [I] Claude said the user's subtraction method is standard, not new.
- Evidence: `overfit/neuron_input_change.md`, commits 8be2c9e, 9c426ad.

### 12-06.21 Is it the model's circuit or a new one? The S tests, 21:18 to 21:44
- The user raised pruning against compensation (21:18). User (21:21): "self-repair might actually be one competetor for us."
- S = cells the learned gate replaces although they lie beyond p5 or p95. 182,554 cells over 87 tokens, 2,136 at ` return`.
- [M] Mean completion KL / KL at ` return` / p(` number`):
  - intact with S set to median: 0.014 / 0.018 / 0.750
  - learned: 0.024 / 0.039 / 0.825
  - learned with S added back, own drifted values: 0.142 / 0.477 / 0.326
  - learned with S at intact values: 0.090 / 0.117 / 0.564
  - learned with a random undo of the same share: 0.024 to 0.036
  - p5/p95: 0.612 / 1.137 / 0.163
- [I] S is optional in the intact model but harmful in the learned one. Bands are a joint solution.
- [M] Direction test: S's direct push costs at most 0.015 KL per token. The share rebuilt by other groups swings from -0.91 to +1.39. Inconclusive.
- Weakened later: the reviewer called the S result close to circular, and the random control was not matched for distance (S cells sit about 4 times further out).
- Not tested: K, the cells learned keeps but p5/p95 replaces (about 400 per token).
- Evidence: `overfit/gate_specific_HumanEval-2.md`, `gate_specific_restore_HumanEval-2.md`, `s_compensation_HumanEval-2.md`, commits 334760d, d8ef874, b2ef137.

### 12-06.22 Independent review of the readings, 22:02 to 22:11
- A subagent recomputed every number. All reproduced. Several readings were too strong.
- [M] Neuron 27.222 has median +315.75 and 27.0 has -264.25. The top 10 cells give 5.5 of the +10.1 median part.
- [M] Gated MLPs end up favouring ` number` more than intact: -3.25 to -0.73.
- [I] Nothing so far separates the user's cancellation idea from "the gate removes small independent noise".
- [P] Proposed and never run: resampling in-band values (median, independent, joint), a permutation-null cancellation test, the K tests.

### 12-06.23 Which writers drive kept neurons, 22:19 to 22:32
- Question (user, 22:21): "simply find the contribs of mlp neurons for a given neuron in the intact model (make sure it is out of band)."
- [M] 40 random kept targets, layers 14 and 27, two tokens. Replaced writers are 89-91% of neurons but 53-68% of absolute deviation. Replaced writers have the bigger net push in only 1 to 8 of 20 targets per group.
- [M] 937 at ` return`: replaced writers to median gives -0.19 (p31). Kept writers to median gives +0.05 (p85).
- [M] Replaced deviation sits in the shoulders: p10-25 +0.52, p75-90 +0.31. Gate net +0.97 is 2.4 times the random-sign scale. Up net is 1.0 times.
- [M] MLP neuron 25.11 (value -30.4 at p11, median +7.4) gives +0.24 alone.
- [I] Percentile bands do not see raw size.
- Evidence: `overfit/LOG.md`, `mlp_writer_share_HumanEval-2.md`, `writer_spread_HumanEval-2_L27_937_return.md`, commits 0df7878, 5f28f1c.

### 12-06.24 Joint MLP + attention gate and the sentiment direction, 22:35 to 23:56
- Request (user, 22:35): "learn thresholds for BOTH attention writers and MLP writers. see the KL difference, find the sentiment direction on the intact and learned model."
- Setup: run `qwen3-0.6b-joint-seed0`. 80k WikiText plus 20k IMDB tokens, 1,185 steps, 58 minutes, T4, lr 0.003, weight 2, start p5/p95, seed 0. Restarted once at the higher rate. Direction from 2,000 SST-2 train sentences, tested on 872.
- [M] Training KL 2.91 in epoch 0, 0.86 in the last epoch, kept about 10.5%.
- [M] Held-out WikiText / IMDB: p5/p95 both 4.84 / 4.62. MLP only 0.52 / 0.48. Attention only 0.60 / 0.61. Both 0.94 / 0.99.
- [M] Behaviour AUROC: intact 0.969, MLP only 0.919, attention only 0.742, both 0.682, p5/p95 0.577.
- [M] Direction at sentence end: cosine to intact 0.81 to 0.85 over layers 6-24 (intact split-half 0.68 to 0.91). At `Sentiment:`, layers 18-27: 0.27 to 0.40 (split-half 0.99), length 0.17 to 0.24 of intact.
- [M] In the intact model the band holds about half of all movement but supplies 7 to 29% of the sentiment gap. MLP tails alone supply 56 to 78% at `Sentiment:` from layer 18.
- [I] Best support so far for "the signal is in the tails". The gate is lossy, so the rotation may be general damage. Never rerun on a better gate.
- Bug fixed: the prefix check dropped most SST-2 sentences (b31bd20).
- Evidence: `experiments/qwen3-sentiment-direction/README.md`, `direction.md`, `heldout_kl.md`, commit fbe08b8.

---

## 12-07

### 12-07.1 Decision: the KL is too high to compare fairly, 00:14 to 00:21
- User (00:18): "we do need lesser KL, otherwise its not a fair comparison. try with a lower sparsity."
- User goal (00:19): hill climb KL, try penalties, schedules, intervals, seeds. "work autonomously".
- Claude noted that the 8B runs gated 8 of 36 layers and one writer, so they are not comparable.

### 12-07.2 Start-band sweep, MLP writer, all 28 layers, 00:39 to 10:47
- Setup: Qwen3-0.6B-Base, 100k tokens, 15 epochs (1,185 steps), lr 0.003 cosine, weight 0.25, window 0.05, seed 0, fp32 T4, about 55 minutes each. Held-out WikiText KL (kept).
- [M] Fixed then learned:
  - p5/p95: 1.206 (11.3%) then 0.333 (13.2%). Weight 0.1: 0.327 (13.6%).
  - p10/p90: 0.381 (21.5%) then 0.161 (22.5%). Seed 1: 0.163 (22.5%).
  - p15/p85: 0.178 (31.3%) then 0.092 (30.8%).
  - p20/p80 fixed only: 0.088 (41.0%).
  - p25/p75: 0.042 (50.7%) then 0.031 (45.2%).
  - p10/p90 at lr 0.01: 0.127 (25.1%).
- [M] Ten intervals: from p5/p95 0.081 (32.6%). From p10/p90 0.056 (36.2%).
- [M] MLP plus attention from p10/p90: fixed 1.311 (20.9%), learned 0.404 (21.6%).
- [M] Random start band, unlearned: 0.360 (26.3%).
- [M] fp16 on an L4: 0.170 (22.3%) in 10 minutes. fp32 on a T4: 0.161 (22.5%) in 55 minutes. Accepted for screening.
- [I] Learning helps at every start. The start band sets the kept share. Intervals mostly buy kept share.
- Evidence: `experiments/qwen3-sentiment-direction/sweep.md`, commits 2aafffe, 4795c02, 0a08b5c, fb50538, 1948961, 61f00d7.

### 12-07.3 Do the thresholds move? 09:53 to 09:57
- User (09:53): "only the starting point matters. this feels like its the concave objective going into local minimas."
- [M] Median move 1.3 to 3 percentile points. In widths 0.056, about 3% of what Adam's steps allow. Moves correlate at 0.72 to 0.74 across two seeds.
- [M] Mean move of lo by start: p5/p95 +1.5, p10/p90 +1.1, p15/p85 +0.2, p25/p75 -2.4 points.
- Corrected within minutes: Claude first said training was "travel-limited". The numbers showed the step budget was not the limit. The gradient was weak and noisy.
- [I] One basin, slow walk. Marked "not yet proven".

### 12-07.4 New training options, 10:13 to 10:20
- Added warmup, a wide gradient window that shrinks, and averaging of several batches early on. 35 tests pass. Commit 9f62d41.
- User (10:16): "we NEED lower number of writers no matter what. we want to find the sparse path the code takes."
- User worry, same message: different examples may use different ranges, so a neuron's full range is spread over concepts.

### 12-07.5 Runs cut off, 10:46
- The user stopped both VMs to change machines. Two runs died unfinished: random start learned (never rerun) and wide window from p20/p80 (rerun 12-08).
- Dropped or deferred: p20/p80 without the wide window, p10/p90 for 30 epochs, the sentiment rerun on low-KL gates.
- Evidence: `SWEEP_NOTES.md`, commits 61f00d7, e0d9ce1, b2157bd.

### 12-07.6 Refusal direction and the top ten writers (Qwen3-8B), session dfb3, 20:18 to 23:33
- This work lives in another repo, `emotion-neurons`, branch `refusal-qwen3-hydra`. Claude read it and computed cosines on the Mac.
- User claim tested (20:19): "if median ablate 10 neurons, we find 10 new neurons which make up a direction very similar to refusal direction. is that correct?"
- [M] After clamping the top ten: refusals 22 of 32 (27 intact). Re-extracted direction has cosine 0.916 with r and norm 73.56 against 77.60.
- [M] The next ten writers' summed direction: cosine 0.31 with r, 0.27 with the original top ten. The original ten: 0.48 with r. Projecting the ten's direction out: 0 of 32 refusals.
- [M] The next ten write about twice as strongly after the clamp (norm 13.99 to 26.49).
- [M] Over 30 recursive rounds (300 units) cosine with r falls to 0.58 and refusals are gone by round 10.
- [I] Mostly redundancy, with a small real reaction. The claim as stated does not hold.
- Failure: the random-direction test (cosines 0.9, 0.7, 0.5, 0.3) never ran. The L4 request returned 503. Code is on branch `refusal-qwen3-random-cosine`.
- The cosine scripts were only in a scratchpad. Nothing was committed.

---

## 12-08 (session 60ff, from 23:23)

### 12-08.1 Check of the user's own write-up, 23:24
- Claude listed fixes: the DLA claim was backwards on raw numbers, an attention baseline existed, 915 and 937 were swapped, 937 was low and not high in intact.
- A cleaned copy was written to `overfit/learned_thresholds.md`.
- [M] New check for the doc: the 2,136 values only the learned gate removes add +0.003 to the ` number` logit in total.

### 12-08.2 Launch: wide window plus high penalty, 23:48
- Results in 12-09.2. Config commit bac0a3c.

---

## 12-09

### 12-09.1 Fixed bands on layers 4-27 only, 00:21
- [M] Held-out KL, all 28 layers against layers 4-27: p5/p95 1.206 / 0.809. p10/p90 0.381 / 0.291. p15/p85 0.178 / 0.139. p20/p80 0.088 / 0.068.
- [I] Layers 0-3 account for about a third of the p5/p95 damage.

### 12-09.2 Wide window, weight 4, from p20/p80, 00:55
- Setup: `qwen3-0.6b-mlp-p20p80-w4-wide-seed0`. lr 0.01 cosine, 15 epochs, 1 warmup epoch, window 1.0 shrinking to 0.05 over 5 epochs, 4 batches per step for 3 epochs, fp32 T4.
- [M] WikiText 0.232, IMDB 0.231, kept 13.7% (from 41%). The earlier p5/p95 run had 0.333 at 13.2%.
- [M] The same gate with layers 0-3 left open and no retraining: 0.189, 12.9% kept in layers 4-27.
- [I] The start band no longer decides the result. Several settings changed at once, so the cause is not isolated.
- The trained layers 4-27 run was stopped by the user at about step 100. No result.

### 12-09.3 Discussion: self-repair, brakes, masks, 00:41 to 00:56
- User (00:41): "i was actually hoping to start with the full thing without any ablation. and then put sparsity on it."
- User (00:44): "self-repair being thrown around as a term is fine, but its not really something we understand well". Claude agreed to say instead: low KL shows the model can do without those values, not that it was not using them.
- Corrected: Claude had treated -0.85 (direct) and +0.3 to +0.6 (total) as agreeing. They have opposite signs.
- [I] Candidate brakes 27.974, 26.861, 25.1009 weaken as attention's push weakens. One prompt, correlation only. Test parked.
- [I] Edge Pruning learns one mask per specific task, not on general text (subagent). KL 0.25 with 96.6% of edges removed on name copying. Not comparable with our numbers.
- [P] A whole-neuron on/off mask on our text is the missing baseline. Never queued by the end of 12-09.

### 12-09.4 Open start, two thresholds, 01:00 to 02:59
- Setup: `qwen3-0.6b-mlp-open-w4-seed0`. Everything kept at step 0. Weight ramps 0 to 4 over 10 epochs, 30 epochs, lr 0.005 cosine, fp32 T4, 111 minutes. Snapshots every 2 epochs.
- [M] Final: WikiText 0.305, IMDB 0.305, kept 9.8%, train KL 0.218, loss change +0.243.
- [M] Snapshots: 14.3% kept KL 0.212 (epoch 8). 12.6% KL 0.246 (epoch 10). 11.0% KL 0.281 (epoch 14).
- [M] Epochs 20 to 30 move kept share by under 1 point and KL by under 0.02.
- [I] At matched share it is about level with the wide-window run (0.225 interpolated against 0.232, one seed). It is the sparsest gate so far.
- Two readings exist. At 02:59 Claude said "about level" with the previous best. At 10:34 a fresh session said open start "beats every earlier recipe" at the same share. The gap is about 0.007 to 0.02 from one seed, with twice the epochs.
- Evidence: `sweep.md`, `SWEEP_NOTES.md`, commits 887fe17, c97af5d.

### 12-09.5 Open start with ten intervals, 02:59 to 05:47
- [M] `qwen3-0.6b-mlp-open-w4-pairs10-seed0`: WikiText 0.266, IMDB 0.269, kept 11.2%, 154 minutes. KL + 4 x kept: 0.715 against 0.696 for two thresholds.
- [M] At 11% kept two thresholds pass 0.281. At about 14% the order flips (0.212 against 0.226).
- [M] Intervals hold about a third of what is kept. Over 90% of that is in the outer 20% on either side. About 1% lies between p30 and p70.
- [I] Two thresholds with open start is the recipe to build on.

### 12-09.6 Ideas the user rambled through, 01:00 to 01:08. PARKED
- Beacons: a small set of neurons that predicts a direction. Sets of neurons that co-occur in certain ranges (biclustering). User: "im slightly sitll confused and it is not well formed right now".
- The user's own hypothesis (01:07): "the signal is buried in a large number of actors cancelling a lot of stuff intentionally to keep some sort of predictable vector flowing through".
- [P] Test: variance of the sum against the sum of variances. Not run.
- Evidence: `overfit/TODO.md`.

### 12-09.7 Merge to main, 10:38
- Branch `docs/multi-interval-handoff` merged to `main` (fast-forward, 92 commits).

### 12-09.8 Open-start seed test. FROM THE WORKTREE `mask-learn-on-every`, commit 66b27f2 (12-09 13:31)
- No transcript for this work was found. It ran on an H200, outside these sessions.
- [M] Seeds 1, 2, 3: WikiText 0.301, 0.302, 0.300. Kept 9.83% in all three. IMDB 0.308, 0.309, 0.305. 46 minutes each.
- [M] Snapshot paths overlap: epoch 8 KL 0.202 to 0.206 at 14.4%. Epoch 20 KL 0.292 to 0.296 at 10.1%.
- [M] Seed 0 (T4, other poles build) is 0.006 to 0.009 higher at matched epochs.
- Runs are local to that machine, not on S3.

### 12-09.9 Do seeds learn the same thresholds? FROM THE WORKTREE, commit 1d70a4a (12-10 00:13)
- [M] No. Median SD across seeds 0.073 widths. 50.4% of neurons have a threshold with SD above 0.1. Pearson 0.68 overall, 0.40 in layer 0, 0.91 in layer 27.
- [M] Constant lr 0.005: KL 0.362, 0.367, 0.362 at 8.0% kept. Spread keeps growing (0.120 at epoch 30, 84% of neurons unstable).
- [M] Mean of three seeds: 0.301 at 9.44% kept. Midpoints 0.298 to 0.304 at 9.53 to 9.55%.
- [I] One connected flat region. Aggregate results reproduce, individual thresholds do not.
- Contrast with B2: on 8B from p5/p95 at lr 0.0003 the seeds agreed at Pearson 0.965. There the thresholds also moved much less.
- Evidence: worktree `SWEEP_NOTES.md`, `seeds_open_w4.md`, `seeds_open_w4_const.md`, `seed_thresholds.py`, `interpolate_seeds.py`.

---

## 12-13 (session 0899)

### 12-13.1 Recap and write-up for the mentor, 11:43 to 11:50
- User (11:47): "I need to send a small write-up to my mentor about the experiments that we did."
- Document "Learned activation ranges" created: https://claude.ai/artifact/ScQemHUfWvWdnEa6fNfX1J
- Corrected from the user's memory: start was p5/p95 and not p3/p97. The small model is 0.6B and not 0.8B. DLA was on the intact model.
- [M] DLA restated for the doc, change in the ` number` logit if a set is moved to its medians: replaced 76,941 neurons (raw DLA +11.00) -0.85. Kept 9,075 neurons (raw DLA -3.89) +5.17. So the 5.17 and the -3.89 seen elsewhere are two different quantities. Source: `overfit/learned_thresholds.md`.
- Ideas parked by the user: compare input distributions over many tokens, median-ablate the found circuit or project out its write directions, open start on attention alone and on both writers, train 10 more epochs after convergence and see which thresholds drift.

### 12-13.2 Kept share per layer, open-start gate, 13:45 to 13:48
- [M] Layer 0 keeps 16.5%, layers 1-3 12 to 14%, layers 8-27 6.7 to 9.8%. Average 9.1%, against 9.8% measured on held-out text.
- [M] Wide-window gate: 21.1% at layer 0, 10 to 13% late.
- Estimated from calibration values, not from a held-out run. The script was left in a scratchpad.
- On 12-09 the same quantity was given as "about 17% in layer 0 and 13-14% in layers 1-3, against 7-10% in layers 6-27".

### 12-13.3 Neuron sections of the doc, 13:20 to 13:54
- Added the 15-neuron table, the 1663 and 915 readings and the learned minus p5/p95 heatmap.
- The user asked about neuron 680. It was never studied. The neuron studied in depth is 937.


---

## Between 12-13 and 12-24 (no transcript in this project)

### 12-22.1 Literature search: validation tests that do not reuse the training loss
- Known only from the file `docs/validation-experiments.md` (untracked), dated 2026-12-22. The session that made it was not found in this project's transcripts.
- [I] Core point: the gate is trained on output KL, so any test that reads output KL on similar text is the training loss again. A mask can look good even on a random network.
- [P] Ranked tests. None has been run: (1) train the same gate on a random-weight or shuffled model, (2) agreement with circuits found by another method (RelP), (3) replace in-band values with other in-band values instead of the median, (4) compare layer Jacobians, (5) base against post-trained gates judged by behaviour, (6) plant a known band and see if the gate finds it, (7) auto-interpret kept and replaced values separately, (8) worst-case tokens instead of the mean.
- Also parked that day in `overfit/TODO.md`: an attribution graph with error nodes, and per-layer FVU (fraction of variance unexplained). FVU was run on 12-25.

---

## 12-24 (session 5838, 10:57 to 23:55)

Common setup for this day unless noted: Qwen3-0.6B-Base, revision da87bfb, fp32, Colab T4 or L4, MLP writer, all 28 layers. "Baseline" = `qwen3-0.6b-mlp-open-w4-seed0` (open start, two thresholds, 9.8% kept). HumanEval = first 92 problems, greedy, 512 new tokens. GSM8K = 256 items, 5-shot, 256 new tokens, strict score. Other benchmarks = 1,000 items. Intervals are paired 95% intervals over items. All of this work is uncommitted and not on S3.

### 12-24.1 First capability benchmarks of the open-start gates, 10:59 to 14:20
- Question (user): "can you run capability benchmarks on these? whatever we have? i want numbers. compared to others too".
- [M] Scores (percent):

| | Intact | Fixed p5/p95 | Baseline (two thresholds) | Open, 10 intervals |
|---|---:|---:|---:|---:|
| Kept, WikiText | 100 | 11.3 | 9.8 | 11.2 |
| HumanEval | 45.7 | 10.9 | 26.1 | 21.7 |
| GSM8K strict | 51.6 | 0.0 | 14.5 | 14.8 |
| MMLU | 49.3 | 35.0 | 41.0 | 41.1 |
| HellaSwag acc | 39.8 | 33.7 | 35.4 | 36.0 |
| WinoGrande | 60.1 | 49.7 | 56.4 | 54.9 |
| ARC-Easy acc | 64.7 | 57.0 | 63.5 | 61.1 |
| ARC-Challenge acc | 32.8 | 27.7 | 31.3 | 31.6 |

- [M] Change from intact, baseline: HumanEval -19.6 ± 9.2. MMLU -8.3 ± 3.6. HellaSwag -4.4 ± 1.6. WinoGrande -3.7 ± 3.4. ARC-Easy -1.2 ± 2.6. ARC-Challenge -1.5 ± 2.5.
- [M] Baseline against p5/p95 on HumanEval: +15.2 ± 8.0. Two thresholds against ten intervals: HumanEval 4.3 ± 6.0, GSM8K 0.4 ± 4.7. No clear winner.
- [I] Multiple choice survives. Long generation does not.
- Trouble: only one GPU was allowed, so jobs shared it. Several ran out of memory and were restarted. Time estimates were too low.
- Small mismatch: p5/p95 solved 9 of 92 on 12-06 and 10 of 92 here.
- Small mismatch: p5/p95 on GSM8K is 0.0% strict and 3.1% flexible in `benchmarks.json` (8 of 256). The chat at 18:17 says lenient scoring gives 4 of 256, by a different rule.
- Evidence: `qwen3-0.6b-open-benchmarks/`, `benchmarks_open.yaml`.

### 12-24.2 Is missing code data the reason for the HumanEval drop? 11:27 to 12:56
- Question (user, 11:27): "shit we also lose a lot on humaneval mmm, wikitext does not contain code though right?"
- [M] KL of prose-trained gates on held-out Python (CodeParrot, 23,888 positions) against WikiText (24,023 positions): baseline 0.283 / 0.304. Ten intervals 0.242 / 0.265. p5/p95 0.831 / 1.204. The gates are not worse on code by KL.
- [M] Relative loss rise for the baseline: 16% on Python, 8% on WikiText.
- Setup of the direct test: `qwen3-0.6b-mlp-open-w4-codemix-seed0`. 40k WikiText, 10k IMDB, 50k Python tokens. Same recipe, WikiText medians, 59 minutes. Four files dropped for sharing a 10-word run with HumanEval.
- [M] Code-mix gate: Python KL 0.204 (kept 11.1%, baseline 10.6%). WikiText KL 0.292 (kept 10.8%). WikiText loss change +0.247 against +0.244.
- [M] HumanEval 27.2% (25 of 92) against 26.1% (24 of 92): +1.1 ± 5.7. Multiple choice within half a point of the baseline.
- [M] Answers that hit the length limit fell from 30 to 13 of 92.
- [I] Lower KL on code, by 28%, did not give better code. Missing code in training is not the main reason. GSM8K was not run on this gate.
- Evidence: `qwen3-0.6b-codemix-benchmarks/`, `qwen3-0.6b-heldout-python-codemix/`, `prepare_code.py`.

### 12-24.3 Top-k neurons per token and the paper's method, 11:25 to 14:21
- Trigger (user): arXiv 2610.24521, "this paper is similar". Shabalin and Piotrowski, "Comparing Sparsified MLPs and Transcoders", October 2026.
- A subagent found a working Gemma-2-2B version in the user's `openaudit` repo (branch `kl-neurons/3-benchmarks`). The core was ported.
- [M] At k = 300 of 3,072 (9.8% kept), or k = 64 (2.1%):

| | WikiText KL | Python KL | HumanEval | MMLU | ARC-Easy | WinoGrande |
|---|---:|---:|---:|---:|---:|---:|
| Baseline gate | 0.304 | 0.283 | 26.1 | 41.0 | 63.5 | 56.4 |
| Top-300, zero fill | 1.258 | 0.687 | 1.1 | 30.6 | 45.9 | 52.5 |
| Top-300, median fill | 0.634 | 0.546 | 14.1 | 32.9 | 57.5 | 48.5 |
| Top-300, trained map | 0.256 | 0.381 | 17.4 | 37.2 | 62.1 | 55.1 |
| Top-64, zero fill | 4.853 | 4.704 | 0.0 | 22.9 | 29.5 | 51.5 |

- Setup of the trained map: one 1024 x 1024 output matrix plus bias per layer (about 29M numbers, against 172k thresholds). Loss = FVU + KL, scaled to equal weight. Muon, lr 0.003, 3M tokens seen once, 1,201 steps. Three learning-rate pilots: validation KL after 80 steps 0.389 (0.001), 0.337 (0.003), 0.446 (0.01).
- [M] Baseline minus paper's method: HumanEval +8.7 ± 7.2. MMLU +3.8 ± 3.1. The other four are within noise.
- [I] Median fill matters a lot. Lower prose KL (0.256 against 0.304) went with worse code. KL on Python ranks them correctly.
- Fair claim at the time: "at 9.8% kept on Qwen3-0.6B, our gate beats our reconstruction-only version of the paper's method on HumanEval." It is not "we beat the paper". The skip connection was left out, k is larger, training is much shorter (paper: at least 41M tokens), one seed.
- Not run: the skip version, GSM8K for top-k.
- Trouble: two crashes in training from GPU memory and one leftover process.
- Evidence: `qwen3-0.6b-topk-benchmarks/`, `qwen3-0.6b-topk300-recon-benchmarks/`, `src/ranges/topk.py`, `runs/pilot-topk300-*`, `runs/qwen3-0.6b-topk300-recon`.

### 12-24.4 Reading the failures, 18:15 to 18:33
- User (18:15): "KL is not enough of a metric. to make sure that the model does not screw up."
- Method: Claude read all 20 code problems the baseline gate lost and a random 30 of the 104 maths problems it lost. Labels are Claude's own judgement.
- [I] Clear pattern: fluent answers that lose details of the question. Conditions dropped ("twice her age" vanishes), wrong number used, right outline with a wrong detail. Repetition is only 4 of 20 code failures and 2 of 30 maths failures.
- [M] Of problems intact solves, the gate still solves: code with solutions under 15 tokens 15 of 17. Code with 30 or more tokens 3 of 16. Maths with 2 steps 17 of 49. Maths with 5 or more steps 0 of 12.
- [M] 50 of 89 lost maths answers already look wrong at the first calculation. For answers that stay right, 1 of 26.
- User (18:21): "huh. these are clear reasoning failures".
- Corrected: Claude had said errors add up over long answers (14:13). The first-calculation count says that is not the full story.
- [M] Top-300 trained map: both solve 13 of 42, only ours 9, only top-k 2, both lose 18. It also breaks on very simple functions.
- Artifact: https://claude.ai/artifact/L9HhVcwRJKSW8kJo99NfeC

### 12-24.5 Do attention patterns differ on failed problems? 18:34 to 18:53
- Question (user): attention-pattern KL for these questions, "compare how these patterns look compared to other places where it was right".
- Setup: both models read the question plus the original's correct answer. 104 lost and 28 kept maths, 20 lost and 22 kept code, 40 windows each of WikiText and Python.
- [M] Mean attention KL, lost / kept: maths question 0.165 / 0.161. Maths answer 0.215 / 0.217. Code question 0.093 / 0.083. Code answer 0.112 / 0.094. After length control the code gap is 0.000 ± 0.009. WikiText 0.104 short, 0.146 long. Python 0.123.
- [M] No single head survives correction for 448 heads. Output KL is slightly higher on lost answers: +0.031 ± 0.023 maths, +0.079 ± 0.053 code (length controlled).
- [M] Given the correct answer so far, the gate picks the same next token about 92% of the time on lost maths.
- [I] Claude's guess then: the heads look in roughly the right places and the content is damaged. This was overturned the same evening by 12-24.6.
- Evidence: `attention_patterns.py`, `qwen3-0.6b-attention-patterns.json`.

### 12-24.6 Attention swap: give the gated model the intact model's patterns, 19:15 to 20:33
- Setup: at every step, one model's softmax weights are forced into the other. Values still come from the running model. 132 maths and 42 code problems that intact solves.
- [M] Solved when writing their own answers:

| | GSM8K (132) | HumanEval (42) |
|---|---:|---:|
| Gated | 21 | 21 |
| Gated + intact patterns | 83 | 29 |
| Intact + gated patterns | 33 | 23 |

- [M] Gain from intact patterns: GSM8K +47.0 ± 9.1 points (64 gained, 2 lost). HumanEval +19.0 ± 18.0 (12 gained, 4 lost).
- [M] Split: problems first lost: GSM8K 9 to 58 of 104, HumanEval 1 to 11 of 20. Problems first kept: GSM8K 12 to 25 of 28, HumanEval 20 to 18 of 22.
- [M] Output KL on fixed text, gated / gated with intact patterns / intact with gated patterns: maths lost 0.158 / 0.062 / 0.127. Code lost 0.158 / 0.095 / 0.102. Code kept 0.117 / 0.115 / 0.083. WikiText 0.283 / 0.206 / 0.191.
- [I] Changed MLP outputs shift where heads look, and much of the maths damage goes through that. It is an upper bound: the patterns come from an intact model running alongside and leak its knowledge.
- **Noise warning.** [M] The same baseline gate, with a different batch size, solved only 12 of the 28 GSM8K problems it had solved before, and 9 it had lost. Total 21 instead of 28 of 132. The paired intervals in this log do not include this rerun noise.
- Evidence: `qwen3-0.6b-attention-swap/`, `attention_swap.py`.

### 12-24.7 Training runs from the CLOSED gate. WEAK TESTS, 19:15 to 23:54
- User asked for two tests: a KL loss on attention patterns, and training on K generated tokens. User rules: K = 32 first, do not mix the two, "if both improve, then mix them".
- Flaw: all five runs continued the finished baseline gate for 300 steps. Median threshold moves were only 1.6 to 5.7% of the p5-p95 width.
- [M] Results. Kept share and attention KL on training-side validation text. The first four rows share that text. The last two do not.

| Run | Attention KL | Kept | HumanEval | GSM8K | Median move |
|---|---:|---:|---:|---:|---:|
| Start (baseline gate) | 0.110 | 9.2% | 26.1 | 14.5 | |
| Control, no attention loss | 0.112 | 8.6% | 21.7 | 9.8 | 3.9% |
| Attention weight 3 | 0.092 | 9.1% | 22.8 | 11.7 | 4.0% |
| Attention weight 30 | 0.075 | 11.1% | 27.2 | 12.9 | 5.2% |
| Weight 30, 768-token windows | 0.173 to 0.113 | 7.8 to 10.0% | 23.9 | 16.0 | 5.7% |
| K=32 rollouts, lr 0.002 | 0.088 (no change) | 9.9 to 9.6% | 25.0 | 8.6 | 1.6% |

- [M] Weight 30 minus control: HumanEval +5.4 ± 6.3, GSM8K +3.1 ± 4.7. Weight 3 minus control: +1.1 ± 6.4, +2.0 ± 4.7. All within noise.
- [I] The attention loss does lower attention KL. No benchmark gain beyond noise.
- Overturned as evidence: Claude (12-25 00:21) said these runs "don't tell us whether the attention loss or K tokens work". Claude put the cost at about four GPU hours.
- Configured but never run: `train_rollout_gated_k32_lr0.005`, `train_rollout_intact_k32_lr0.005`, `benchmarks_open_epoch14` (11.0% kept).
- Evidence: `qwen3-0.6b-attention-loss-*-benchmarks/`, `qwen3-0.6b-rollout-gated-k32-benchmarks/`.

---

## 12-25 (sessions 5838, c841, 3fe1)

### 12-25.1 Decision: always train from the open gate, 00:20 to 00:38
- User (00:26): "there are a lot of things here which would have been fine if you had just started from open gates lol. it actually does not make sense to start from cloosedf if we alreayd know that gradient signal is too low".
- User (00:37): "i bhonestly dont want the whole problem of gradientnot flowing again please".
- Saved as a rule in Claude's memory.

### 12-25.2 Do the gated model's own mistakes build up? 00:21 to 00:34. STOPPED BY THE USER
- Setup: KL between intact and gated on text written by the gated model, against text written by the intact model.
- [M] WikiText prompts, greedy, difference (own minus intact text): tokens 1-32 -0.002 ± 0.024. 33-64 -0.009 ± 0.025. 65-128 -0.001 ± 0.024. 129-256 -0.004 ± 0.007.
- [M] Sampled, tokens 129-256: 0.315 own, 0.376 intact text (-0.06 ± 0.05).
- [I] No sign of snowballing on prose. Python prompts were not finished.
- User (00:34): "im not interested in your other checks. its geting wonky now". The check was stopped. Script: `rollout_kl.py`.

### 12-25.3 Attention-pattern KL from the open gate, weight 10, 12-24 23:47 to 12-25 02:53
- Setup: `qwen3-0.6b-mlp-open-w4-attention10-seed0`. The baseline recipe plus 10 x attention KL (mean over layers, heads, tokens). 2,370 steps, about 2 hours, T4. Started with 99.85% kept at step 10.
- [M] Training text, epochs 1 / 5 / 10 / 20 / 30: attention KL 0.0000 / 0.0142 / 0.0261 / 0.0325 / 0.0325. Kept 93.3 / 28.2 / 19.7 / 16.2 / 15.8%.
- [M] HumanEval 27.2%, GSM8K 24.2%. Against the final baseline: +1.1 ± 6.4 and +9.8 ± 5.2.
- [M] Against baseline snapshots at a similar share:

| Gate | Kept (WikiText eval) | HumanEval | GSM8K |
|---|---:|---:|---:|
| Baseline, epoch 6 | 17.2% | 29.3 | 28.1 |
| Attention KL 10 | 15.8% (training text) | 27.2 | 24.2 |
| Baseline, epoch 8 | 14.3% | 27.2 | 21.1 |
| Baseline, epoch 12 | 11.6% | 21.7 | 18.0 |
| Baseline, final | 9.8% | 26.1 | 14.5 |

- [M] Against epoch 8: HumanEval +0.0 ± 6.1, GSM8K +3.1 ± 5.2.
- Corrected at 02:53: the +9.8 GSM8K gain reported at 02:16 came mostly from keeping more values.
- [M] GSM8K follows kept share across the baseline's own snapshots: 14.5, 18.0, 21.1, 28.1 at 9.8, 11.6, 14.3, 17.2%.
- Caveat: snapshots are from mid-training, with the sparsity weight still rising. They are not settled gates.
- Evidence: `qwen3-0.6b-mlp-open-w4-attention10-benchmarks/`, `qwen3-0.6b-open-epoch6-8-benchmarks/`.

### 12-25.4 K = 32 rollout training from the open gate, 02:53 to 06:53
- Setup: `qwen3-0.6b-rollout-open-k32-seed0`. 128 real tokens, then the gated model writes 32 (half greedy, half sampled). Loss at those 32 tokens plus 4 x kept share. 2,400 steps.
- [M] Final validation: KL 0.210 on its own text, 0.225 on intact text, attention KL 0.069, kept 11.7% (own validation rollouts).
- [M] HumanEval 25.0%, GSM8K 16.4%. Against epoch 12: +3.3 ± 3.6 and -1.6 ± 5.3. Against the final baseline: -1.1 ± 3.7 and +2.0 ± 4.9.
- [I] No gain at matched share. The combined run was not done, by the user's rule.
- The Colab session `attn` was left idle and billing about 1.3 units an hour while Claude waited for an answer. It was gone by 12-25 11:01, when `colab sessions` showed no active sessions.
- Evidence: `qwen3-0.6b-rollout-open-k32-benchmarks/`, `qwen3-0.6b-open-epoch12-benchmarks/`.

### 12-25.5 Did the patterns get better? Held-out measurement, 09:46 to 09:56
- [M] 64 held-out WikiText windows. Kept / attention KL / output KL:
  - baseline final 9.5% / 0.095 ± 0.002 / 0.307
  - attention KL 10 final 15.7% / 0.040 ± 0.001 / 0.176
  - baseline epoch 6 16.8% / 0.052 ± 0.001 / 0.169
  - attention KL 10 epoch 16 16.6% / 0.038 ± 0.001 / 0.168
- [I] At matched share and output KL, the loss lowers attention KL by about 27%. It has not shown up in benchmarks.
- Results: `runs/analysis/2026-12-25/attention_kl_by_epoch.json` (gitignored).

### 12-25.6 Side-by-side code answers, 09:49 to 10:00
- User (09:57): "I believe that the attention train thing is doing better than the baseline qualitatively itself, not just in the number of problems solved."
- [M] Solved by both 20, neither 63, only baseline 4, only attention-KL 5 (of 92). Answers that end in repetition: intact 3, baseline 27, attention KL 27, epoch 8 19, epoch 6 24.
- [I] After reading, Claude did not agree that it is better overall. It withdrew its own earlier comment about loops in the baseline.
- [I] Why the pressure falls short: training settles where the terms balance, and more weight mostly buys more kept values. Main suspect, untested: averaging over 448 heads hides a few badly wrong ones.
- Artifact: https://claude.ai/artifact/UDwrWjS9357Yv62P4uA27X

### 12-25.7 FVU (fraction of variance unexplained) per layer, 10:02 to 10:11
- Question (user): "Targeting the worst heads is a temporary patch right now. Can you measure fvu first?"
- [M] Prose, 64 WikiText windows, mean over 28 layers:

| Gate | Kept | Local FVU | In-context FVU | Residual FVU | Attention KL | Output KL |
|---|---:|---:|---:|---:|---:|---:|
| Attention KL 10 | 15.7% | 0.105 | 0.239 | 0.106 | 0.040 | 0.176 |
| Baseline, epoch 6 | 16.8% | 0.104 | 0.252 | 0.114 | 0.052 | 0.168 |
| Baseline, epoch 8 | 14.0% | 0.129 | 0.308 | 0.143 | 0.065 | 0.211 |
| Top-482, median | 15.7% | 0.120 | 0.387 | 0.204 | 0.086 | 0.358 |
| Baseline, final | 9.5% | 0.185 | 0.423 | 0.208 | 0.095 | 0.307 |
| Top-300, trained map | 9.8% | 0.171 | 0.433 | 0.241 | 0.082 | 0.250 |
| Top-300, median | 9.8% | 0.174 | 0.540 | 0.299 | 0.128 | 0.598 |
| Top-300, zero | 9.8% | 0.197 | 0.799 | 0.482 | 0.236 | 1.206 |

- [M] Code (92 HumanEval problems with reference solutions): baseline final in-context 0.445, attention KL 0.105. Trained map 0.562, 0.121.
- [M] The baseline loses 58 to 74% of MLP output variance in layers 7-15 with all gates on. Attention KL peaks at 0.22 in layer 13.
- [I] Local FVU barely separates the gates. Error that builds up in the residual stream tracks attention KL. This is a pattern over eight gates, not proof of cause.
- Results: `runs/analysis/2026-12-25/fvu.json` (gitignored).

### 12-25.8 Minimal set of heads for one problem (`decode_shift`), 10:04 to 10:17. FAILED, PARKED
- Method: start from all 448 intact patterns and remove heads while the right token still wins.
- [M] Margin of right over wrong token: intact +1.93, attention KL 10 +1.11, baseline -0.26, baseline with all intact patterns +0.34, intact with all baseline patterns +1.56.
- [M] 73 of 448 heads flip the token alone. Random single heads do so about 17% of the time. The same swap (L25H12) read -0.09 in a batch and +0.04 alone.
- [I] No trustworthy set. The baseline was almost tied on this token. Patterns return only 0.60 of the 2.19 margin lost, so here most damage is not in where heads look.
- `remove_duplicates` was considered and dropped, because intact fails it too.
- User (10:17): "I would say remove the head searching code also." Code deleted.

### 12-25.9 Residual FVU loss at five layers ("run A"), 10:15 onward. FINISHED 13:35
- User idea (10:15): "instead of keeping the residual stream sane at every point, is can we just focus on a few of them? Maybe the pressure is easier. I know that when we do this we are cheating here."
- Setup: `qwen3-0.6b-mlp-open-w4-residual5-seed0`. Baseline recipe plus 2 x mean residual FVU after layers 4, 8, 12, 16, 22. Open start. No attention term.
- Failure: the first VM was dropped at step 400 of 2,370 (about 10:53). No snapshots had been copied. Relaunched at about 11:06. The likely cause (idle-looking VM) is inferred.
- [M] Gradient check on one batch of a trained gate: changing the micro-batch split changes only rounding, yet the gradient similarity falls to 0.72 for the baseline loss and 0.85 with the residual term.
- [M] Epoch 12, held-out. "Matched" is the baseline interpolated between epochs 6 and 8:

| | Run A | Baseline epoch 12 | Baseline, matched share |
|---|---:|---:|---:|
| Prose kept | 15.2% | 11.3% | 15.2% |
| Prose output KL | 0.191 | 0.267 | 0.193 |
| Prose attention KL | 0.049 | 0.082 | 0.060 |
| Prose residual FVU, 28 layers | 0.115 | 0.193 | 0.139 |
| Code kept | 17.0% | 13.0% | 17.0% |
| Code output KL | 0.122 | 0.179 | 0.130 |
| Code attention KL | 0.054 | 0.090 | 0.067 |
| Code residual FVU, 28 layers | 0.131 | 0.217 | 0.159 |

- [M] FVU fell 22% at the five penalised layers and 16% at the other 23. Layers 26-27 did not improve.
- [I] At matched share the internals are closer to intact. Output KL is about the same. This is a mid-training comparison and says nothing yet about answers.
- Finished 13:05. 2,370 steps, 121 minutes, 5.0 GB peak, `EXIT 0`. Last epoch, training text: 13.3% kept, output KL 0.154.
  Baseline: 9.7%, 0.219. Attention KL 10: 15.8%, 0.129.
- [M] Final gate, held-out. "Matched" is the baseline interpolated to the same kept share. FVU here is the raw residual
  stream, averaged over 28 layers, so it differs a little from the epoch-12 table above.

| | Run A final | Baseline, matched share | Change |
|---|---:|---:|---:|
| Prose (13.2% kept): output KL | 0.212 | 0.228 | -7% |
| Prose: attention KL | 0.056 | 0.070 | -21% |
| Prose: residual FVU | 0.129 | 0.154 | -16% |
| Code (14.7% kept): output KL | 0.135 | 0.152 | -11% |
| Code: attention KL | 0.062 | 0.078 | -21% |
| Code: residual FVU | 0.150 | 0.182 | -17% |

- [M] Penalised layers improve by 21 to 22%, the other 23 layers by 15 to 16%.
- [M] Benchmarks: HumanEval 22 of 92 (23.9%). GSM8K 58 of 256 (22.7%). Intact scored 45.7% and 51.6%, as before.

| Run A minus | HumanEval | GSM8K |
|---|---:|---:|
| Baseline final (9.5% kept) | -2.2 ± 6.0 | +8.2 ± 5.4 |
| Baseline epoch 12 (11.4%) | +2.2 ± 4.3 | +4.7 ± 5.4 |
| Baseline epoch 8 (14.0%) | -3.3 ± 5.6 | +1.6 ± 5.4 |
| Baseline epoch 6 (16.8%) | -5.4 ± 7.6 | -5.5 ± 5.9 |
| Attention KL 10 (15.7%) | -3.3 ± 6.4 | -1.6 ± 5.3 |

- [M] Baseline interpolated to 13.2% kept: about 20% on GSM8K and 26% on HumanEval. Run A has 22.7% and 23.9%.
- [M] Replies that end in loops, HumanEval: run A 21, baseline epoch 8 19, baseline final 28, intact 3.
- [I] The insides are closer to intact at the same kept share. Answers are not measurably better. The +8.2 on GSM8K
  against the final baseline comes with more kept values.
- [I] This is the second loss, after attention KL, that fixes the insides and not the answers.
- Caveats: one seed. Intervals are paired over items and leave out rerun noise. Baseline snapshots are mid-training gates.
- Run B (all 28 layers) was not started. The Colab machine was stopped at 13:35.
- Evidence: `train_mlp_open_w4_residual5.yaml`, `src/ranges/residual_fvu.py`, `runs/analysis/2026-12-25/m12_prose.json`, `m12_code.json`, `eval_prose.json`, `eval_code.json`, `compare_run_a.py`, `qwen3-0.6b-mlp-open-w4-residual5-benchmarks-*/`.

### 12-25.10 New idea: a small network that picks the neurons for each token, 12:15 to 12:28 (session 3fe1, worktree)
- User (12:17): "on a given token. a set number of MLP neurons are useful. And our core assumption is that we can learn which neurons should put their contribution into the residual stream solely from the input of that MLP layer."
- [I] Claude: today's bands are already a mask computed from the MLP input, but each neuron sees only its own value. The new claim is that the same value can matter in one context and not in another.
- [P] Order proposed: untrained scores (distance from median times output size), bands shifted by context at low rank, a pure linear mask, a two-layer network, then a fixed k. Controls: another token's input, and a random-weight model.
- [I] Literature subagent: no exact match found. Closest: VPD (arXiv 2610.20748), Deja Vu, DAG Router, DiffMask. Goodfire's November 2026 report finds untrained per-token top-k beats fixed p5/p95 bands on GSM8K and HumanEval+ on a 35B mixture-of-experts model, but not on MBPP+. Citations were not checked by the main session.
- Status: discussion only. Nothing built. Whether the mask should see the neuron's own value is an open question to the user.

### 12-25.11 Request for this log, 12:28
- User: "once done. i want a full research log. about everything." Then a report, then "the top level goals of the project and where we can go from here. what are the main burning questions for success".

---

### 12-25.12 Is KL the right objective for reasoning? 12:40 to 12:48. PARKED BY THE USER
- User: "KL is not the right thing to test here or even optimize. What is the right thing to optimize for reasoning?"
- [P] Measure where an answer breaks by letting the intact model finish it from several cut points. Then train on those tokens.
- [I] Literature subagent: KL is probably not the main fault. The text and the averaging are likelier. 10% kept may be too little capacity.
- Nothing run. Notes: `docs/reasoning-objective.md`, `docs/reasoning-literature.md`.

---

# Threads

## (0) Which coding problems do the gates fix? (12-25 12:31)

- [M] Ten learned gates, HumanEval, 92 problems. Intact solves 42. All ten gates solve 14 of those, some solve 20, none solves 8.
- [M] The ten gates pass 20 to 27 problems, keeping about 10% to 17%.
- [I] The 20 mixed problems are not impossible for sparse gates in general. Much of the spread between gates could be noise.
- User (12-25): "the more tractable question right now is to find a way to keep sparsity while fixing the coding problems"

## (a) Decisions the user made, with reasons

- 12-06 00:59. Start tails at p5/p95 and never from older thresholds. Reason: the new run should not inherit the old solution.
- 12-06 14:54. Move to Qwen3-0.6B and all layers. Reason: iteration speed is "quite shit right now", and "just last layer is not useful".
- 12-06 14:55. Keep the norm live, not frozen. Reason, verbatim: "in m =y original tests frozen works worse".
- 12-06 15:25. Keep the benchmarks package. Reason, verbatim: "its an iomportant part of testing ablations."
- 12-06 15:58. Stop general training and overfit one example, to see what the ranges look like.
- 12-06 20:58. Park why heads 25.11 and 26.3 write less.
- 12-07 00:18. Lower the sparsity. Reason: "we do need lesser KL, otherwise its not a fair comparison."
- 12-07 10:16. Put sparsity first. Reason: "we NEED lower number of writers no matter what."
- 12-07 10:46. Stop both machines and change computer. Two runs lost.
- 12-09 00:41. Try the open start. It became the standard recipe.
- 12-09 00:56. Stop the layers 4-27 run. Reason: "our run did well it seems".
- 12-13 11:47. Write up for the mentor. Reason: "we just want to send signal that work is getting done and we want some help".
- 12-24 11:27. Never train on the benchmark.
- 12-24 18:15. Read failures and not only KL. Reason: "KL is not enough of a metric."
- 12-24 evening. Test attention loss and rollouts separately. "if both improve, then mix them."
- 12-25 00:26. All training starts from open gates. Reason: the gradient signal from a closed gate is too low.
- 12-25 10:02. Measure FVU before targeting heads. Reason: targeting the worst heads "is a temporary patch right now."
- 12-25 10:17. Residual FVU term, no attention term yet. Head search code removed.

## (b) Claims later corrected

The claims in quotation marks here are short paraphrases, not verbatim.

- 12-06. Interpolated percentiles put islands at p15-40. Exact grid: p6-10.
- 12-06. "37% lower KL" for ten intervals was training text. Held-out: about 25%.
- 12-06. "Sink heads are harmless." The two heads that carry the answer are classed as sinks.
- 12-06. "937's move is all direct replacement." Better split: two thirds replacement, one third drift.
- 12-06. "Replaced neurons are a large constant that cancels." The constant sits in a few neurons, and the cancellation is what random signs would give.
- 12-06. "One kept neuron matters 6 to 8 times more." At equal distance from the median: about 1.7 to 2 times.
- 12-06. "S has to go" was read as strong evidence. The reviewer called it close to circular.
- 12-07. "Training is travel-limited." The step budget was not the limit. The gradient was weak and noisy.
- 12-07. "Ten new neurons make up a direction very similar to refusal" (user). Cosine is 0.31 with r and 0.27 with the first ten.
- 12-08. The user's draft swapped 915 and 937 and had the DLA claim backwards on raw numbers.
- 12-09. +0.85 direct and +0.3 to +0.6 total were said to agree. The signs are opposite.
- 12-24. "Errors add up over long answers." Over half of lost maths answers go wrong at the first calculation.
- 12-24. "The heads look in the right places." The swap rescued 58 of 104 lost maths problems.
- 12-25. "Attention loss gains 9.8 points on GSM8K." Most of it is kept share.
- 12-25. "Bigger micro-batches do not change the gradient." Rounding alone changes it a lot.
- 12-25. "The baseline loops and the attention gate does not." Both loop in 27 of 92 answers.

## (c) Open questions and parked ideas

Open questions
- Is the gate finding what the model uses, or a path that happens to work? (12-06, still open.) The random-weight null is not run.
- Does self-repair hide importance? Test designed 12-06, not run.
- Does context decide which values matter? (12-25)
- Do different examples use different ranges of the same neuron? (12-07 10:16, never tested.)
- Do ranges differ between two datasets, beyond seed noise? One seed per side in B5. This was the stated final goal on 12-06.
- Why does swapping patterns help maths so much, while training for patterns does not? (12-25)
- What kept share is needed for generation to recover? Baseline epochs 2 (45.7%) and 4 (22.9%) have never been benchmarked on GSM8K or HumanEval. This was suggested several times on 12-24.
- How large is benchmark rerun noise? Seen once (12 of 28 repeated), never measured properly.
- Do the benchmark gaps hold across seeds? All 0.6B benchmark results are seed 0.

Parked or never run
- 12-06: cosine decay seeds. Resampling fills. K tests (cells learned keeps and p5/p95 replaces). Outlier ablation on held-out problems. Matched-distance single-neuron ablations. Attribution patching.
- 12-06: why heads 25.11 and 26.3 write less.
- 12-07: random-start learned run. p10/p90 for 30 epochs. Convergence from different starts. Refusal random-direction test (other repo).
- 12-09: brakes test. Beacons and range sets. Whole-neuron mask baseline. Open runs at final weight 1 and 0.5.
- 12-13: open start on attention writers, and on both. Ten more epochs after convergence. Ablating the found circuit.
- 12-22: the eight validation tests. Attribution graph with error nodes.
- 12-24: overfit the general gate on one failed example and see which ranges move. Gate only the question or only the answer. Paper's method with the skip connection. KL on question-dependent tokens.
- 12-25: minimal head search. Run B. 12-epoch screening recipe with its own baseline. Per-token mask network.

Housekeeping
- All work since 12-24 is uncommitted on `main` and not on S3.
- `main` is two commits behind the worktree branch. `SWEEP_NOTES.md` has changed in both places.
- The 12-25 measurements (attention KL by epoch, FVU, epoch-12 evaluation) are in the gitignored `runs/analysis/2026-12-25/`.
- Worktree seed runs are local to another machine.

## (d) What the user said about goals and hypotheses (verbatim)

- 12-06 00:57: "the final goal is to actually pinpoint disjoint ranges if they exist when the threhsolds are learned on different datasets (imagine bio and code)"
- 12-06 20:01: "we want to know whether a neuron which is ablated is actually part of the circuit being used by the intact model, this is the first step."
- 12-06 21:21: "self-repair might actually be one competetor for us. im not able to place it correctly. why i think that is a case which might break our theory."
- 12-06 21:57: "the thresholds are learning. which parts are canceling each other out. So the assumption here is that across a large number of samples a signal is buried under a lot of noisy cancelling parts."
- 12-06 21:57: "there is a small vector which is buried inside which which brings variance is a in a predictable way. And learn thresholds are trying to find it and they are cancelling the other parts. Although this is too much of a leap actually."
- 12-06 21:57, on circuits: "it could really be that it has picked up one artificial circuit and that seems to be the default case here. But there is still value in this because we are still able to find a circuit in the model that is working."
- 12-06 21:57, on why intervals: "I was assuming that I would find an interval where it was working with another neuron's interval consistently."
- 12-07 10:16: "we want to find the sparse path the code takes. there is a chance this is not achievable because different examples use different ranges and the neuron's full range is then distribujted across different examples/concepts. we want to verify this final thing."
- 12-09 01:07: "the original assumption of mine that the signal is buried in a large number of actors cancelling a lot of stuff intentionally to keep some sort of predictable vector flowing through"
- 12-13 11:47: "we just want to send signal that work is getting done and we want some help on like we just want some feedback from it."
- 12-24 18:15: "KL is not enough of a metric. to make sure that the model does not screw up."
- 12-25 12:15: "The project right now works on the assumption that signals at the outlier activations are useful for MLP neurons. and it is learning the thresholds for those. We are currently iterating on that and trying to fix the performance on coding evals."
- 12-25 12:17: "The new assumption that we want to try now. is that on a given token. a set number of MLP neurons are useful."
- 12-25 12:28: "what are the main burning questions for success"
