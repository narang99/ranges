# What to optimise and measure to preserve reasoning

How to read this file:

- **Measured** means a paper reports the result.
- **Claim** means the authors say it, but the evidence is thinner.
- **Inference** means it is our reading for our setting. No paper found here tests per-neuron median gating with learned thresholds.
- Found by a subagent on 2026-12-25. The main session checked only that six key links match their titles.
- Numbers about our own model come from the task brief. All other numbers were read in the source.
- Links are in section 8.

## 1. Short answer

**Is KL the wrong thing to optimise?**

- KL itself is probably not the main fault. The likely faults are which text it is computed on, whose prefixes it uses, and the plain average over tokens. (Inference.)
- The closest paper compresses Qwen3-0.6B, 1.7B and 4B. Training on fixed text with KL kept 82% of short-form QA accuracy but only 35% on MATH-500, averaged over four models. Training on the compressed model's own full answers raised MATH-500 retention to 70%. (Measured, 2609.26708.)
- A second paper changed the data and the divergence separately. Own answers mattered more than the KL direction. (Measured, 2610.29378. Its prompt pools also differed between arms.)
- So the first objective to try is KL on the gated model's own full-length maths and code answers, after the current KL training as a warm start.
- Our 32-token rollout test gave no clear gain. That is real evidence against this idea. The papers differ from it in answer length and prompts, and they train all weights.

**Which tokens matter?**

- For compression, the best evidence points to confident tokens: digits, operators and copied values. Sending only low-entropy tokens to the full-precision model recovered a large part of the lost accuracy. Sending high-entropy tokens recovered little. (Measured, 2606.15682.)
- RL papers point the other way, to high-entropy "fork" tokens. They ask which tokens to learn from, not which tokens compression breaks.
- The direct test is causal. Change a token, continue, and see if the answer changes.

**Do we need RL?**

- Not first. RL alone from a heavily compressed model went below its starting point in one study (2610.29378). Another says it often fails without a viable start (2601.14888).

**What is a finer metric?**

- Use a hand-off curve. Give the intact model the first t tokens of the gated model's answer. Measure how often it still finishes correctly. The largest drop marks where reasoning broke.

**Why 92% agreement is not reassuring**

- A 1.5B and a 32B model pick a different token only 11% of the time. Fewer than half of those differences change the meaning. Yet routing 12.9% of tokens to the large model raised accuracy 4.6 times. (Measured, 2505.21600.)

## 2. Ways to score token importance

| Method | How it works | Rollouts? | Cost | Evidence | Fit for us |
|---|---|---|---|---|---|
| **Token-class swap** (2606.15682, 2505.21600) | The damaged model writes. The intact model picks the token in one class only. | One answer per class | Two models side by side. No training. | **Causal.** Low-entropy routing recovers most. The effect size is in a figure we could not read exactly. Sampling was at temperature 0.6. | **Best first test.** It may be weaker under greedy decoding. |
| **Critical tokens** (2411.19943) | Resample from each token of a wrong answer. Find where success falls to zero and stays low. | 64 per token | Very high | **Causal.** Found in 99 of 100 GSM8K traces. Replacing the token lifts Pass@1 to about 30% and Pass@64 above 90%. | Good for a small labelled set. |
| **Contrast proxy** (same paper) | Compare a model tuned on right answers with one tuned on wrong ones. | No, after tuning | 0.002% of the rollout cost on GSM8K | cDPO on Llama3-8B: GSM8K 56.4 to 67.9. | Possible. Needs two extra tuned models. |
| **Pivotal token search** (2412.08905) | Split the answer recursively. Keep single tokens that move P(success) by a set gap. | Yes | Lower than every token | Causal by design. We did not find an isolated ablation. | Good. Binary search suits short GSM8K answers. |
| **Forking paths** (2412.07961) | Resample alternatives at every token. | 30 per branch | About 1 million tokens per example | Causal | Too costly beyond a few examples. |
| **Thought anchors** (2506.19143) | Resample whole sentences. A cheaper version masks attention to a sentence. | 100 per sentence, or none for masking | High, or low for masking | Resampling is causal. Masking correlates with it. | Our answers are short, so steps are a natural unit. |
| **Low entropy and high KL** (2604.14084) | Keep tokens where the student is confident and the teacher disagrees. | No | No extra passes during distillation | Training result. 10% of tokens gave 76.1 on MATH-500, against 76.7 for all. KL alone at 10% gave 74.3. | **Cheap and matches our symptom.** |
| **Teachable disagreement** (2605.26844) | High KL, and the teacher's choice is already in the student's top K. | No | No extra passes during distillation | 10% budget, 1.7B student: average 44.89, against 42.37 for all tokens. Small, noisy test sets. | Good variant. Off-support errors may need more kept values. |
| **With and without context** (2410.23771) | Score the drop in token probability when the context is removed. | No | One extra forward pass | Separates answer tokens from others with 85.6% accuracy. The training loss helped long-context tasks. | The question-removed version is **our idea**. We found no text-only maths test of it. |
| **Excess loss** (2404.07965, Rho-1) | Keep tokens where the model trails a reference model. | No | One reference pass | Training result at 1B and 7B. Up to 16% better few-shot maths. | Our per-token KL already plays this role. |
| **High entropy** (2506.01939) | Apply RL only to the top 20% by entropy. | RL rollouts | Free on top of RL | Matches full RL on Qwen3-8B. Better at 14B and 32B. | Weak fit. RL result, not a compression result. |

What this adds up to:

- Causal methods need rollouts. Cheap methods are proxies.
- A human-marked error is often not the critical token. They differed in 65% of GSM8K cases and 87% of MATH cases (2411.19943).
- High KL is a weak guide to later damage. Its correlation with divergence over the next 50 tokens was 0.126 (2606.00305).
- In quantised reasoning models the highest-KL tokens were words like "Wait" and "But". Maths tokens had the lowest KL (2606.00206). A mean-KL loss can therefore improve without touching the maths. (Inference.)

## 3. Finer reasoning metrics

| Metric | How it works | Cost | Evidence | Fit for us |
|---|---|---|---|---|
| **Hand-off curve** | V(t) = share of intact-model completions that are correct after the gated model's first t tokens. | 8 to 16 completions per cut point | Same quantity as Math-Shepherd step labels (N=8, 2312.08935). 2606.22600 plots this curve for a teacher continuing a Qwen3-0.6B or 1.7B student. | **Recommended main metric.** |
| **First break by binary search** | Search for the first cut point where V(t) collapses. | About log2(steps) cut points | OmegaPRM reports 75 times better efficiency than per-step labelling (2406.06592). | Recommended. Assumes V(t) mostly falls once. |
| **Reverse hand-off** | The intact model writes the first t tokens and the gated model finishes. | Same | Cross-model continuation is studied in 2512.20647 and 2605.28913. | Shows whether the gated model can execute a correct plan. |
| **Pass@k** | Sample k gated answers. Ask if any is right. | k answers | In 27 of 27 comparisons, distilled Pass@1 did not exceed the starting student's Pass@n (2609.37326). | **Run before any long training.** Low Pass@k suggests lost capacity. |
| **Arithmetic probe** | "What is (7 + 5) - 6? Answer:" Score the first answer token. | One forward pass each | Layer pruning cut accuracy from 72.5% to 29.0%. Recovery training reached 51.1% (2602.01997). | Very cheap. Our failures start at the first calculation. |
| **First error type** | Label the first wrong step: setup, method or calculation. | Judge model calls | Five-judge vote matched humans 97.2% of the time (2505.11574). | Good on the 104 lost problems. |
| **Loops and no stop** | Count repeated text and answers that hit the length limit. | Free | Qwen3-0.6B at low bits looped in 70% of MATH outputs (2609.26708). | Must check. It is a different failure from wrong maths. |
| **Trained step scorers (PRMs)** | A model scores each step. | One pass, plus the PRM | They generalise poorly beyond GSM8K and MATH (2412.06559). | Skip. The intact model is a better judge for us. |
| **Code: share of tests passed** | Count tests, not only all-or-nothing. | Free | Used as a reward in 2603.16158. | Recommended. Also log syntax and undefined-name errors. |
| **Code: first execution split** | Run against a reference solution. Find the first differing state. | Tracing | HumanEval 82.1, which is 3.1 above GRPO, at 18% overhead (2603.16158, workshop paper). | Second stage. |

Notes:

- V(t) measures damage that the intact model cannot repair. It can miss errors the intact model quietly corrects.
- We use 92 HumanEval problems. Near 26% accuracy the standard error is about 4.6 points. "No HumanEval gain" may hide a small gain. (Our arithmetic.)

## 4. Losses that preserve reasoning

| Loss | How it works | Rollouts? | Evidence | Fit for us |
|---|---|---|---|---|
| **KL on own answers** (2609.26708) | The compressed model writes full answers. The intact model scores each token. A small verifier reward is added. | Yes | Qwen3-0.6B at 2.79 bits: GSM8K 32.75 to 43.14, HumanEval 29.9 to 35.4. Full precision scores 41.62 and 36.6. Fixed-text training with 3 times the steps did not catch up. | **Main candidate.** They train all weights. No pure-KL ablation was read. |
| **Dynamic KL on own answers** (2610.29378) | Mixes forward and reverse KL per candidate token. | Yes | Same number of response tokens, MATH: fixed forward KL 59.00, fixed dynamic 61.00, own-answer dynamic 69.40. | Good. No 0.6B result. |
| **Forward or reverse KL on own answers** (2610.29378) | Changes direction only. | Yes | MATH: reverse 63.00, forward 66.20, dynamic 67.20. | **Keep forward KL at first.** It is our current loss. |
| **GKD** (2306.13649) | Mix of fixed and own answers. | Yes | Small T5 student, GSM8K gain with forward KL: 8.8 on own answers, 4.7 on fixed data. | Supports the same choice. |
| **Early-token weighting** (2606.22600) | Weights early tokens more, because long student answers drift. | Yes | With a Qwen3-0.6B student, the first 30% of tokens did about as well as all. The last 30% barely taught anything. | Could cut cost. Suits failures at the first calculation. |
| **Token-weighted KL** (2604.14084) | Weight by entropy and KL together. | Works with either | Best weighting at 50% of tokens: 79.1 against 76.7. For a 1.5B student: 56.2 against 55.1. | Cheap to add. Expect a small gain. |
| **Entropy sharpening** (2606.15682) | Lowers entropy where the model should be near certain. | No | R1-Qwen-14B on AIME: 65.94, against 65.46 for tuned full precision. | Later. It could sharpen wrong answers. |
| **Self-generated calibration data** (2512.02185) | Choose what to prune using the model's own reasoning traces. | Generation only | Qwen3-8B at 40% sparsity, GSM8K: 14.40 for the baseline method, 65.13 with own traces, 81.27 when traces are refreshed from the pruned model. | **Closest pruning evidence.** It supports changing the training text. |
| **DistiLLM-2** (2503.07067) | Different losses for teacher and student answers. | Yes | HumanEval, 1.5B coder: 40.85 for GKD, 42.24 for this. | Small step beyond GKD. |

We found no strong small-model result for a pure margin loss or a pure top-token agreement loss. Top-token agreement works well as a metric (2311.01544).

**One caution for 0.6B.** In 2609.26708 a same-size 0.6B teacher added only 2.80 and 6.44 GSM8K points. A teacher of 1.7B or larger added 11.0 to 14.1. Our intact teacher is also 0.6B. A larger teacher would change the goal from preserving the network to improving it, so it belongs in a separate arm.

## 5. RL: when it is needed and what it costs

**When it could help**

- Pass@k is clearly above Pass@1, so correct answers are still reachable.
- KL on own answers has stopped improving.
- The remaining failures depend on the final answer, not on matching the intact model.

**Why not first**

- From a damaged start, GRPO alone took MATH from 41.40 to 31.40 and HumanEval+ from 3.66 to 0.61 (2610.29378).
- RL after layer pruning raised GSM8K retention from 0.329 to 0.418 on Qwen2.5-7B, and from 0.395 to 0.61 on Mistral-7B (2602.01997). It helped but did not close the gap.
- KL gives a signal at every token. RL gives one signal per answer.

**Cost**

| Setup | Reported cost | Source |
|---|---|---|
| Qwen3-8B, RL against own-answer distillation | 17,920 against 1,800 GPU hours. AIME24 67.6 against 74.4. | 2505.09388 |
| Own-answer distillation, Falcon3-1B | 11 GPU hours, 2.8 hours wall time | 2609.26708 |
| Own-answer distillation, Qwen3-4B | 57 GPU hours, 14 hours wall time | 2609.26708 |
| Budgeted GRPO, Qwen3-0.6B and Qwen2.5-1.5B | Many runs near half an hour on one H200, with 12.25 million tokens | 2611.13560 |
| RL on one steering vector per layer, Qwen2.5-1.5B | About 9 hours on 16 H100s. GSM8K 73.84, against 78.91 for full tuning. | 2505.18706 |

- RL at 0.6B is not always slow.
- Having few trainable values does not make it cheap. Generating answers sets the cost.
- The steering result is useful to us. A small set of values can carry most of an RL gain.

**Cheaper options**

- **DPO from the first wrong step** (2505.11574). Cut the wrong answer there and add a correct continuation. The authors claim as few as 332 examples and 3 to 5 minutes on one GPU. Their own ablation is mixed. In all four settings MATH was higher than with random pairs, but GSM8K was about the same.
- **Step-DPO** (2406.18629). About 10,000 pairs and under 500 steps. The headline gain was about 3% on MATH, for models above 70B.
- **Evolution strategies** (2509.24372, 2601.20861). No gradients needed. Results conflict. In the second paper GRPO won on most tasks, and evolution strategies forgot more.
- **Step rewards from rollouts** (2611.13560). Not cheaper. They ended 14.3 points below plain GRPO at equal tokens on Qwen2.5-1.5B.

## 6. Counter-evidence

**Against replacing KL**

- KL tracks answer flips well on multiple choice (2407.09141).
- A systematic study found KL distillation a robust objective for low-bit reasoning models (2601.14888).
- Forward KL nearly matched Dynamic KL on own answers (2610.29378).

**Against own-answer training**

- An uncompressed study found no consistent advantage in final accuracy (2609.35259).
- On uncompressed Qwen3-0.6B-Base, MATH-500 was 47.80 for fixed-data KD and 50.09 for own-answer distillation (2603.07079). That gap is small.
- A fixed negative signal on unlikely tokens matched the teacher's signal in 2608.31046. Part of the gain may be tail removal, not teaching. Only its abstract was read.
- Our own 32-token test showed no clear gain.

**Against clever token selection**

- A random 20% of tokens reached 42.60, against 43.55 for all (2605.07660). Every weighting test needs a random control.
- In 2605.26844, low-entropy high-KL selection cut KL less than random selection did (0.010 against 0.021). This conflicts with 2604.14084.
- Reported gains from weighting are often one or two points.

**Against any loss being enough**

- Full finetuning after layer pruning still fell short on GSM8K: 65.2 against 89.4 for Qwen (2602.01997).
- At 50% sparsity, refreshed traces still left MathQA near 10% (2512.02185).
- Neuron pruning hurt a 1.5B code model early. HumanEval fell from 62.80 to 47.56 at 5% pruned. Tuning only brought it to 48.78 (2604.27115).
- So 10% kept may be too few values for code. Experiments 1 and 4 test this.

## 7. Experiments, cheapest first

### Experiment 1. Token swap and hand-off. No training.

**Question:** which wrong tokens cause the lost answers?

- Take the 104 lost GSM8K problems and a matched set of kept ones. Use separate problems to choose any cut-offs.
- The gated model writes the answer. At each disagreement, the intact model may replace the token, but only in one class:
  - digits and operators;
  - tokens where the intact model has low entropy;
  - tokens where the intact model has high entropy;
  - a random choice among disagreements;
  - all disagreements, as the ceiling.
- Match classes on the **number of tokens actually changed**. A random choice among all positions would mostly change nothing and be an unfair control.
- Score problems recovered. On kept problems, count new failures.
- On the same answers, record V(t), Pass@8, the arithmetic probe and the loop rate.

**Proved wrong if:** random disagreements recover as much as the chosen class at the same number of changes. Then no small class is special and plain averaging is fine.

### Experiment 2. Change the text, then the weights. No rollouts in the training loop.

- Generate the intact model's own answers to maths and code training prompts once. Keep the correct ones.
- Train thresholds from open gates at the same final kept share. Compare:
  - current text, plain KL;
  - own answers, plain KL;
  - own answers, KL weighted to the class found in experiment 1;
  - own answers, the same weights shuffled across tokens.
- Repeat with more than one seed.

**Proved wrong if:** shuffled weights match the chosen weights, so selection adds nothing. If own answers match current text, the text was not the problem.

### Experiment 3. KL on the gated model's own full answers.

- Start from the best experiment 2 model. Use maths and code prompts and full-length answers.
- Keep forward KL and the intact 0.6B teacher.
- Control: the same prompts, steps and token count with fixed intact answers.
- Hold the kept share equal. Otherwise gates may simply open.
- Thresholds barely move once converged in our setup. Check that they move. If not, bring rollouts in earlier, while gates are still closing.
- Optional arms: only the first 30% of each answer, and a 1.7B teacher.

**Proved wrong if:** the fixed-answer control matches it on GSM8K and V(t) at the same kept share.

### Experiment 4. Capacity check, then DPO or RL.

- First raise the kept share in steps, with the best loss so far. Plot GSM8K, HumanEval and Pass@8 against kept share.
- If Pass@8 is well above Pass@1, try DPO from the first break found in experiment 1. Try small GRPO after that.

**Proved wrong if:** pair accuracy rises but held-out GSM8K does not. If only a higher kept share helps, the limit is capacity, not the objective.

## 8. Sources and verification

Titles and authors were checked on each arXiv abstract page unless noted. Most are preprints without confirmed peer review.

### Read in the paper text (relevant sections or tables, not always the whole paper)

| Source | First author |
|---|---|
| [Train Where the Quantized Model Goes](https://arxiv.org/abs/2609.26708) | Chen et al., 2026 |
| [Right On Q](https://arxiv.org/abs/2610.29378) | Zheng et al., 2026 |
| [ReQAT](https://arxiv.org/abs/2606.15682) | Lee et al., 2026 |
| [Quantization Meets Reasoning](https://arxiv.org/abs/2505.11574) | Li et al., 2025 |
| [Think Before You Prune](https://arxiv.org/abs/2512.02185) | Wang et al., 2025 |
| [On the Limits of Layer Pruning for Generative Reasoning](https://arxiv.org/abs/2602.01997) | Shrestha et al., 2026 |
| [Exploring the Limits of Pruning](https://arxiv.org/abs/2604.27115) | Siam et al., 2026 |
| [What Makes Low-Bit QAT Work for Reasoning LLMs?](https://arxiv.org/abs/2601.14888) | Lv et al., 2026 |
| [Quantized Reasoning Models Think They Need to Think Longer](https://arxiv.org/abs/2606.00206) | Lotfi et al., 2026 |
| [Divergent Token Metrics](https://arxiv.org/abs/2311.01544) | Deiseroth et al., 2023 |
| [Accuracy is Not All You Need](https://arxiv.org/abs/2407.09141) | Dutta et al., 2024 |
| [Critical Tokens Matter](https://arxiv.org/abs/2411.19943) | Lin et al., 2024 |
| [Phi-4 Technical Report](https://arxiv.org/abs/2412.08905) | Abdin et al., 2024 |
| [Forking Paths in Neural Text Generation](https://arxiv.org/abs/2412.07961) | Bigelow et al., 2024 |
| [Thought Anchors](https://arxiv.org/abs/2506.19143) | Bogdan et al., 2025 |
| [80/20 rule, high-entropy tokens in RL](https://arxiv.org/abs/2506.01939) | Wang et al., 2025 |
| [TIP](https://arxiv.org/abs/2604.14084) | Xu et al., 2026 |
| [Bridging Reasoning Trajectories in OPD](https://arxiv.org/abs/2606.00305) | Jiang and Ferraro, 2026 |
| [Not All Disagreement Is Learnable](https://arxiv.org/abs/2605.26844) | Wang et al., 2026 |
| [Not All Tokens Learn Alike](https://arxiv.org/abs/2605.07660) | Li et al., 2026 |
| [Rho-1](https://arxiv.org/abs/2404.07965) | Lin et al., 2024 |
| [What is Wrong with Perplexity for Long-context Language Modeling?](https://arxiv.org/abs/2410.23771) | Fang et al., 2024 |
| [R2R](https://arxiv.org/abs/2505.21600) | Fu et al., 2025 |
| [Math-Shepherd](https://arxiv.org/abs/2312.08935) | Wang et al., 2023 |
| [OmegaPRM](https://arxiv.org/abs/2406.06592) | Luo et al., 2024 |
| [ProcessBench](https://arxiv.org/abs/2412.06559) | Zheng et al., 2024 |
| [EGCA, execution-grounded credit](https://arxiv.org/abs/2603.16158) | Kumar et al., 2026 |
| [GKD](https://arxiv.org/abs/2306.13649) | Agarwal et al., 2023 |
| [DistiLLM-2](https://arxiv.org/abs/2503.07067) | Ko et al., 2025 |
| [Entropy-Aware On-Policy Distillation](https://arxiv.org/abs/2603.07079) | Jin et al., 2026 |
| [On-Policy or Off-Policy Learning?](https://arxiv.org/abs/2609.35259) | Piskorz et al., 2026 |
| [Solving Without Stopping](https://arxiv.org/abs/2609.37326) | Li et al., 2026 |
| [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) | Yang et al., 2025 |
| [Bias-only adaptation with steering vectors](https://arxiv.org/abs/2505.18706) | Sinii et al., 2025 |
| [Are Dense Rewards Worth Their Tokens in GRPO?](https://arxiv.org/abs/2611.13560) | Singh et al., 2026 |
| [Step-DPO](https://arxiv.org/abs/2406.18629) | Lai et al., 2024 |
| [Evolution strategies at scale](https://arxiv.org/abs/2509.24372) | Qiu et al., 2025 |
| [Evolutionary Strategies lead to Catastrophic Forgetting](https://arxiv.org/abs/2601.20861) | Abdi et al., 2026 |

### Abstract or first page only

| Source | First author |
|---|---|
| [On the Position Bias of On-Policy Distillation](https://arxiv.org/abs/2606.22600) | Xie et al., 2026 |
| [Does On-Policy Distillation Really Distill?](https://arxiv.org/abs/2608.31046) | Ding and Zhang, 2026 |
| [Reasoning Relay](https://arxiv.org/abs/2512.20647) | Lu et al., 2025 |
| [Reasoning that Travels](https://arxiv.org/abs/2605.28913) | Cheng et al., 2026 |

### Title and authors checked, content not read, not used as evidence

- [MiniLLM](https://arxiv.org/abs/2306.08543), Gu et al.
- [DistiLLM](https://arxiv.org/abs/2402.03898), Ko et al.
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050), Lightman et al.

### Could not verify

- The exact size of the low-entropy routing effect in ReQAT. It is only in a figure.
- The exact restored scores for Qwen2.5-0.5B in 2505.11574. They are only in a figure.
- An open-source pivotal token tool (codelion/pts) appeared in search. It was not opened.
- Two multimodal papers that compare KL with and without the image (2510.09285, 2604.01840) appeared in search. They were not opened.
- Any test of these methods on learned per-neuron thresholds. We found none.
