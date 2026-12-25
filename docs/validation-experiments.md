# Validation experiments that do not reuse the training objective

Literature search from 2026-12-22, done by a search agent with web search.
Every arXiv link was checked against the arXiv API for its title and authors. Other links were fetched.
Items marked [unverified] were not confirmed from a fetched page.
This file builds on [literature.md](literature.md). Papers already listed there are cited, not summarised again.

## The problem

- The gate is trained on KL(intact ‖ gated) on WikiText plus a kept-share penalty, with a median fill.
- Any intervention test that measures output KL or loss on similar text is the training loss again. Passing it says little.
- Optimising a mask is powerful on its own. Masks over a randomly weighted network reach good accuracy ([Ramanujan et al. 2019](https://arxiv.org/abs/1911.13299)). Optimised interventions can also work through dormant pathways ([Makelov et al. 2023](https://arxiv.org/abs/2311.17030)).
- So a convincing test must change at least one of these: the model's weights, the metric, the data, the fill, or who chose the units.

## Gist

Ranked by how much each would convince a sceptic, per unit of compute.

1. **Random-weights null model.** Train the same gate on a Qwen3-0.6B-Base with re-initialised or shuffled weights. If islands, seed agreement and KL gains look the same, the structure comes from the gate and percentiles, not from the model. ([Heap et al. 2025](https://arxiv.org/abs/2501.17727), [Cao et al. 2021](https://arxiv.org/abs/2104.03514))
2. **Agreement with circuits found by a different method.** Find neuron circuits on the intact model with RelP ([Arora et al. 2026](https://arxiv.org/abs/2601.22594)). Check that the gate keeps exactly those cells at those tokens more often than matched random cells.
3. **Within-band resampling.** Replace in-band values with in-band values from other tokens instead of the median. If "the middle carries nothing" is true, KL should barely change. The gate never saw this fill. ([Causal scrubbing](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing), [Miller et al. 2024](https://arxiv.org/abs/2407.08734))
4. **Jacobian faithfulness.** Compare per-layer Jacobians of the intact and gated model on held-out tokens. The objective matches output values, not local derivatives. ([Shabalin & Piotrowski 2026 §3.4](https://arxiv.org/abs/2610.24521), [Farnik et al. 2025](https://arxiv.org/abs/2502.18147))
5. **Base vs post-trained diff, judged by behaviour.** Fit gates on Qwen3-0.6B-Base and Qwen3-0.6B. Patch only the neurons whose bands moved and measure a behaviour (refusal, chat format) never in the objective, against matched random neurons. ([Prakash et al. 2024](https://arxiv.org/abs/2402.14811), [Chen et al. 2024](https://arxiv.org/abs/2406.14144))
6. **Planted bands.** Edit a model so that a known interior band of known neurons drives a known output. Score whether the gate recovers that band. ([Shabalin & Piotrowski 2026, App. P](https://arxiv.org/abs/2610.24521), [InterpBench](https://arxiv.org/abs/2407.14494))
7. **Interpretability of kept vs replaced cells, per activation decile.** Auto-interpret tail cells, island cells and replaced cells separately, with detection and fuzzing scores, plus a shuffled-label sanity check. ([Paulo et al. 2024](https://arxiv.org/abs/2410.13928), [Oikarinen et al. 2025](https://arxiv.org/abs/2506.05774))
8. **Worst-case tokens.** Report the tail of per-token KL and search for inputs where the gate fails. The objective only controls the mean. ([uit de Bos & Garriga-Alonso 2024](https://arxiv.org/abs/2407.15166))

## Candidate experiments

Cost: CPU, small GPU (T4/L4, Qwen3-0.6B), big GPU (A100, Qwen3-8B).

| Experiment | What it tests | Why it is not circular for ranges | Who did it | Cost | Convincing result |
| --- | --- | --- | --- | --- | --- |
| Random-weights null | Whether gate structure reflects learned computation | Changes the weights. Same objective, same code | [Heap et al. 2025](https://arxiv.org/abs/2501.17727); [Cao et al. 2021](https://arxiv.org/abs/2104.03514); [Farnik et al. 2025](https://arxiv.org/abs/2502.18147) | Small GPU | Trained model: much larger share of fixed-band KL recovered at matched kept share, more reproducible islands than the random model |
| Agreement with RelP neuron circuits | Whether the gate keeps cells an independent method calls causal | Units chosen by attribution on the intact model, on prompts not in training | [Arora et al. 2026](https://arxiv.org/abs/2601.22594); [MIB](https://arxiv.org/abs/2504.13151) | Small GPU | Circuit cells kept far above base rate and above matched random cells; gated model still passes the circuit's own faithfulness test |
| Within-band resample | Whether in-band values carry information | Changes the fill. The gate was trained with the median only | [Chan et al. 2022](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing); [Miller et al. 2024](https://arxiv.org/abs/2407.08734) | Small GPU, eval only | KL under in-band resampling close to median-fill KL. A large gap means the middle matters and the median is a crutch |
| Jacobian alignment | Whether local computation is preserved | First-order metric; the loss is zeroth-order | [Shabalin & Piotrowski 2026 §3.4](https://arxiv.org/abs/2610.24521); [Farnik et al. 2025](https://arxiv.org/abs/2502.18147) | Small GPU | High Frobenius cosine between intact and gated layer Jacobians, above a magnitude-threshold baseline at matched share |
| Base vs post-trained band diff | Whether moved bands carry the fine-tuning change | Behaviour metric (refusal rate, format) never in the objective | [Prakash et al. 2024](https://arxiv.org/abs/2402.14811); [Chen et al. 2024](https://arxiv.org/abs/2406.14144); [Kissane et al. 2024](https://www.alignmentforum.org/posts/fmwk6qxrpW8d4jvbd/saes-usually-transfer-between-base-and-chat-models) | Small GPU | Patching moved-band neurons recovers most of the behaviour gap; matched random neurons recover little. Moves exceed the seed floor |
| Planted bands | Recovery of a known mechanism | Ground truth set by us, not by KL | [Shabalin & Piotrowski 2026 App. P](https://arxiv.org/abs/2610.24521); [InterpBench](https://arxiv.org/abs/2407.14494); [Tracr](https://arxiv.org/abs/2301.05062) | Small GPU | High precision and recall for planted neurons and band edges; no spurious islands at planted widths |
| Board-game models | Kept cells vs known board-state features | Ground truth features from the game | [Karvonen et al. 2024](https://arxiv.org/abs/2408.00113) | Small GPU | Kept cells predict board state better than replaced cells, and better than random masks at the same share |
| Auto-interp per decile | Whether kept and replaced cells mean different things | LLM judge on text; no KL | [Paulo et al. 2024](https://arxiv.org/abs/2410.13928); [Lindsey et al. 2024 sort eval](https://transformer-circuits.pub/2024/august-update/index.html); [Oikarinen et al. 2025](https://arxiv.org/abs/2506.05774) | CPU + LLM API | Island and tail cells get coherent, distinct explanations; scores drop with shuffled labels and on the random-weights model |
| SAEBench on gated neurons | Gated neurons as a dictionary | Probing, absorption, SCR/TPP, RAVEL are outside the objective | [Ye et al. 2025](https://arxiv.org/abs/2510.22332); [SAEBench](https://arxiv.org/abs/2503.09532) | Small to big GPU | Gated tails beat raw neurons and TopK neurons on probing or disentangling |
| Worst-case tokens | Uniform faithfulness | Max over inputs, not the trained mean | [uit de Bos & Garriga-Alonso 2024](https://arxiv.org/abs/2407.15166) | Small GPU | Worst tokens are benign and rare. If not, report what they share |
| Init convergence | Whether thresholds are learned or inherited from the start | Agreement across starts is not in the loss | [Shabalin & Piotrowski 2026 §3.6](https://arxiv.org/abs/2610.24521) | Small GPU | Per-neuron thresholds from p5/p95, p10/p90, open and random starts converge to the same place |
| Random matched gates (hypothesis test) | Whether per-neuron placement beats chance | Partly circular (still KL); gives a null distribution | [Shi et al. 2024](https://arxiv.org/abs/2410.13032) | Small GPU, eval only | Learned gate beats ≥ 90% of random gates with the same per-neuron kept share, on held-out non-WikiText data |
| Downstream use vs strong baselines | Usefulness | New task and metric | [Karvonen et al. 2024 (SHIFT, TPP)](https://arxiv.org/abs/2411.18895); [Farrell et al. 2024](https://arxiv.org/abs/2410.19278); [Kantamneni et al. 2025](https://arxiv.org/abs/2502.16681); [AxBench](https://arxiv.org/abs/2501.17148) | Small to big GPU | Island-level ablation removes a concept with less collateral than whole-neuron ablation and diff-of-means |
| Kept cells vs special neurons | Whether the gate rediscovers known mechanisms | Neuron roles found by other papers | [Stolfo et al. 2024](https://arxiv.org/abs/2406.16254); [Sun et al. 2024](https://arxiv.org/abs/2402.17762); [Voita et al. 2023](https://arxiv.org/abs/2309.04827) | Small GPU | Entropy neurons keep wide bands even at low magnitude; magnitude baselines drop them |

## 1. Validation methods

### Null models and baselines

- **Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers.** Heap, Lawson, Farnik, Aitchison, 2025. https://arxiv.org/abs/2501.17727
  - Did: trained SAEs on Pythia models with random weights under several randomisation schemes.
  - Found: auto-interp scores and reconstruction often match those on trained models.
  - Validation: random-weights baseline. They recommend it as routine.
  - Ranges: train the gate on a randomised Qwen3-0.6B-Base.
    - Compare the share of fixed-band KL that learning recovers at matched kept share, not raw KL. Raw KL scales differ between models.
    - Compare seed Jaccard, island count and island width. The 0.94 seed Jaccard in multi-interval-thresholds means little until a random model scores lower.
    - Try two randomisations: full re-init, and per-layer weight shuffling, which keeps weight statistics.
- **Low-Complexity Probing via Finding Subnetworks.** Cao, Sanh, Rush, 2021. https://arxiv.org/abs/2104.03514
  - Did: learned masks over a frozen model as a probe.
  - Validation: the mask probe scores high on the pretrained model and low on a random model. An MLP probe does well on both.
  - Ranges: the same argument. A learned mask is only evidence if it fails on a random model.
- **What's Hidden in a Randomly Weighted Neural Network?** Ramanujan et al., 2019. https://arxiv.org/abs/1911.13299
  - Found: a subnetwork of a random Wide ResNet-50 matches a trained ResNet-34 on ImageNet.
  - Ranges: why a KL-trained mask passing an intervention test is weak evidence.
- **Hypothesis Testing the Circuit Hypothesis in LLMs.** Shi et al., 2024. https://arxiv.org/abs/2410.13032
  - Did: formal tests for six circuits.
  - Tests: equivalence (circuit vs model per input), independence (complement vs model, HSIC permutation test), minimality (each edge vs random edges), sufficiency (vs random circuits of the same size), partial necessity (knockout vs random knockout).
  - Found: synthetic circuits pass. Discovered circuits pass to varying degrees.
  - Ranges: sufficiency and partial necessity give a null distribution over random gates with the same per-neuron kept share. Still KL-based, so use held-out non-WikiText data and treat it as a control, not proof.
- **Designing and Interpreting Probes with Control Tasks.** Hewitt & Liang, 2019. https://arxiv.org/abs/1909.03368
  - Idea: selectivity. Accuracy on the real task minus accuracy on a control task with random labels.
  - Ranges: if bands are trained on a "task" corpus, also train on a label-shuffled or token-shuffled corpus. Real differences must exceed those.

### Faithfulness metrics and their weak points

- **Causal Scrubbing.** Chan, Garriga-Alonso, Goldowsky-Dill, Greenblatt, Nitishinskaya, Radhakrishnan, Shlegeris, Thomas, Redwood 2022. https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing
  - Did: a hypothesis says which activations are interchangeable. Resample them recursively from other inputs. Score the share of loss recovered.
  - Ranges: the gate implies the hypothesis "a value inside the band can be swapped for any other value inside the band".
    - Test it by resampling in-band values from other in-band tokens of the same neuron.
    - The gate was trained with the median fill only, so this fill is new.
    - Also try resampling from in-band values on a different corpus.
- **Transformer Circuit Faithfulness Metrics are not Robust.** Miller, Chughtai, Saunders, 2024. https://arxiv.org/abs/2407.08734
  - Found: faithfulness scores swing with small changes to the ablation method.
  - Ranges: report KL under median, mean, zero, resample and optimal-ablation fills. A gate whose quality depends on one fill is weaker evidence.
- **Adversarial Circuit Evaluation.** uit de Bos & Garriga-Alonso, 2024. https://arxiv.org/abs/2407.15166
  - Did: found inputs where IOI, greater-than and docstring circuits diverge most from the model.
  - Found: IOI and docstring circuits fail on benign in-task inputs.
  - Ranges: the gate minimises mean KL. Report the per-token KL tail (p99, max) on held-out data. Inspect the worst tokens. The qwen3-small-generation token-KL plots are a start.
- **Is This the Subspace You Are Looking For?** Makelov, Lange, Nanda, 2023. https://arxiv.org/abs/2311.17030
  - Found: a patch can change behaviour through a dormant parallel pathway. Behaviour change alone does not locate a feature.
  - Ranges: median filling may push the residual stream off-distribution. Check downstream representations, as the sentiment-direction experiment already does with direction cosine.
- **Have Faith in Faithfulness.** Hanna, Pezzelle, Belinkov, 2024. https://arxiv.org/abs/2403.17806
  - Found: circuits with high overlap with a reference can be unfaithful, and the reverse. Judge circuits by faithfulness, not overlap.
  - Ranges: when comparing gates (seeds, corpora), overlap and faithfulness should both be reported. Overlap alone is not enough.
- **IOI, ACDC.** [Wang et al. 2022](https://arxiv.org/abs/2211.00593) used faithfulness, completeness and minimality. [Conmy et al. 2023](https://arxiv.org/abs/2304.14997) scored discovered circuits against hand-found ones (ROC on edges).
  - Ranges: completeness is the useful one. Ablate only the kept cells, on top of the gate's complement, and check the model breaks. A gate that keeps cells which do not matter would fail minimality.

### Ground truth

- **Comparing Sparsified MLPs and Transcoders.** Shabalin & Piotrowski, 2026. https://arxiv.org/abs/2610.24521
  - Tests that are not circular:
    - §3.4 Jacobian alignment: Frobenius cosine between the MLP's Jacobian and the replacement's, per layer and per feature. Summed transcoder alignment was about 0.3.
    - §3.5 cross-seed: features stable across seeds (encoder and decoder cosine > 0.7) are mostly neuron features.
    - §3.6 movement from init: non-neuron TopK features stay near their random init (median cosine +0.48). Neuron features rotate away. This flags features the optimiser did not really learn.
    - App. P student-teacher: GeGLU students of widths 1,280 to 10,240 trained by MSE on a frozen Gemma 3 4B MLP. Teacher neurons are ground truth. At width 10,240, 72.6% of teacher neurons have a matching student neuron at cosine 0.7. Energy-matched neurons serve as a null.
  - Ranges:
    - Jacobian test: see the table.
    - Init test: `exp/start-band-sweep` found that thresholds move 1.3 to 3 percentile points from the start. Check whether different starts converge per neuron. If thresholds track their start, most "learned" structure is inherited.
    - Student-teacher: plant known bands (next item).
- **Planted bands (proposed, no paper does this for ranges).**
  - Pick 100 Qwen3-0.6B-Base MLP neurons. For each, pick an interior band, such as p40 to p45.
  - Add a hook or weight edit that writes a fixed direction to the residual stream only when the activation is in that band.
  - Fine-tune nothing. Train the gate on the edited model.
  - Score precision and recall of the planted neurons, and the error of the recovered band edges.
  - Ground truth here is ours, so it is independent of KL. It also tests the multi-interval design question of whether pairs can find bands at all.
  - Close relatives: [InterpBench](https://arxiv.org/abs/2407.14494) (Gupta, Arcuschin, Kwa, Garriga-Alonso, 2024) trains small transformers with known circuits using Strict IIT, and scores circuit discovery methods. [Tracr](https://arxiv.org/abs/2301.05062) (Lindner et al., 2023) compiles programs into transformers with known structure. Neither has gated MLPs with interior bands, so planting is closer to what ranges needs.
- **Board-game models.** Karvonen et al., 2024. https://arxiv.org/abs/2408.00113
  - Did: chess and Othello LMs. Board-state features ("knight on F3") become supervised metrics for SAEs.
  - Ranges: gate the MLP of a board-game model. Ask whether kept cells carry board state and replaced cells do not. Compare with random masks at the same share.
- **Towards Principled Evaluations of SAEs.** Makelov, Lange, Nanda, 2024. https://arxiv.org/abs/2405.08366
  - Did: built supervised feature dictionaries for IOI in GPT-2 Small as a reference. Scored SAEs on approximation, control and interpretability against them.
  - Found: feature occlusion and over-splitting.
  - Ranges: a supervised reference for a task lets you ask whether kept cells carry the task variables (name, position).

### Agreement with an independent method

- **Language Model Circuits Are Sparse in the Neuron Basis.** Arora, Wu, Steinhardt, Schwettmann, 2026. https://arxiv.org/abs/2601.22594 (also https://transluce.org/neuron-circuits)
  - Did: RelP attribution on MLP neurons. About 100 neurons control subject-verb agreement. Small neuron sets encode steps of the city-state-capital task.
  - Validation: faithfulness (circuit alone) and completeness (circuit ablated), mean ablation, comparison with SAE circuits, steering, an MIB comparison with a random row.
  - Ranges: you already run RelP neuron graphs in OpenAudit.
    - Find the circuit neurons on intact Qwen3 for capital two-hop or SVA prompts.
    - At those tokens, is each circuit neuron's activation kept by the gate? Compare with the base rate and with matched random neurons.
    - Then rerun the circuit's faithfulness on the gated model.
    - The circuit is found by gradients on prompts outside training, so this is independent of the KL objective.
- **MIB: A Mechanistic Interpretability Benchmark.** Mueller et al., 2025. https://arxiv.org/abs/2504.13151
  - Two tracks: circuit localisation and causal variable localisation, four tasks, five models.
  - Found: SAE features are not better than neurons for causal variable localisation. Supervised DAS is best.
  - Ranges: use neurons restricted to kept ranges as a featurisation in the causal variable track. Whether Qwen3 is one of the five models is [unverified].

### Interpretability scores

- **Automatically Interpreting Millions of Features.** Paulo, Mallen, Juang, Belrose, 2024. https://arxiv.org/abs/2410.13928
  - Scores: detection, fuzzing, surprisal, embedding, intervention.
  - Samples explanations across activation deciles. Explanations from top examples generalise poorly to lower deciles.
  - Includes neurons as a baseline (they score lower than SAE features) and random explanations.
  - Ranges: this is the natural tool for ranges. Explain each neuron's lower tail, upper tail and islands separately. Score each explanation on held-out cells from its own range and from the replaced middle.
- **Sort and contrastive evals.** Lindsey, Cunningham, Conerly, Anthropic Circuits Update, August 2024. https://transformer-circuits.pub/2024/august-update/index.html
  - Sort eval: a judge sees top examples of two features and picks which one a query activated. Pairs are random or nearest by decoder cosine.
  - Ranges: treat lower tail and upper tail of one neuron as two "features". A high sort score says the two tails mean different things. Compare with two halves of the replaced middle.
- **Evaluating Neuron Explanations: A Unified Framework with Sanity Checks.** Oikarinen, Yan, Weng, 2025. https://arxiv.org/abs/2506.05774
  - Found: many explanation metrics do not change after large changes to the concept labels.
  - Ranges: before trusting any auto-interp score, check that it drops when explanations are shuffled across neurons.
- **Rigorously Assessing Natural Language Explanations of Neurons.** Huang et al., 2023. https://arxiv.org/abs/2309.10312
  - Two modes: observational (does the neuron fire on the concept) and intervention (does the concept drive output through the neuron).
  - Ranges: check both modes for island explanations.
- **An Interpretability Illusion for BERT.** Bolukbasi et al., 2021. https://arxiv.org/abs/2104.07143
  - Found: neurons look monosemantic on one corpus and not on another.
  - Ranges: explain bands on WikiText, then test explanations on code, chat and IMDB.
- **Language Models Can Explain Neurons in Language Models.** Bills et al., OpenAI 2023. https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html
  - Explain, simulate, score. Details of how scoring handles activation ranges were not on the fetched page [unverified].

### Benchmarks of feature quality

- **SAEBench.** Karvonen et al., 2025. https://arxiv.org/abs/2503.09532
  - Eight metrics, including interpretability, disentanglement and unlearning.
  - Found: gains on proxy metrics do not reliably carry over to practical tasks.
- **Transformer Key-Value Memories Are Nearly as Interpretable as SAEs.** Ye, Suzuki, Inaba, Kuribayashi, NeurIPS 2025. https://arxiv.org/abs/2510.22332
  - Did: treated FF neurons (raw, TopK with k = 10, norm-scaled) as a dictionary and ran SAEBench metrics plus human evaluation.
  - Found: FF neurons are close to SAEs, sometimes better.
  - Validation includes a randomly initialised Transformer, which scores close to trained models on sparse probing and auto-interp.
  - Note: the method is TopK, not learned thresholds.
  - Ranges: the closest template. Add "gated neurons" (sign-split tails and islands as separate units) as a row beside raw and TopK neurons. Whether SAEBench runs on Qwen3 out of the box is [unverified].
- **A is for Absorption.** Chanin et al., 2024. https://arxiv.org/abs/2409.14507
  - Feature absorption: a general feature fails to fire where a more specific one does.
  - Ranges: check whether a neuron's island fires where its tail "should" and the tail does not.
- **RAVEL.** Huang et al., 2024. https://arxiv.org/abs/2402.17700. Applied to SAEs by [Chaudhary & Geiger 2024](https://arxiv.org/abs/2409.04478).
  - Disentangling entity attributes (e.g. country vs language of a city) with interventions.
  - Ranges: does intervening on one island change one attribute and not another?
- **Sparse probing.** [Gurnee et al. 2023](https://arxiv.org/abs/2305.01610) (k-sparse probes on neurons), [Kantamneni et al. 2025](https://arxiv.org/abs/2502.16681) (SAEs vs baselines under data scarcity, class imbalance, label noise, covariate shift; SAEs did not consistently win).
  - Ranges: probe on kept-cell features vs raw activations vs replaced-cell features. Kantamneni's lesson: compare with strong non-dictionary baselines.
- **Concept removal.** [Karvonen et al. 2024](https://arxiv.org/abs/2411.18895) (automated SHIFT and TPP), [Farrell et al. 2024](https://arxiv.org/abs/2410.19278) (WMDP-bio unlearning with SAE features), [AxBench](https://arxiv.org/abs/2501.17148) (prompting and diff-of-means beat SAEs for steering and detection).
  - Ranges: remove a concept by ablating islands only. Compare collateral damage with whole-neuron ablation and diff-of-means.
- **SAEs Do Not Find Canonical Units.** Leask et al., 2025. https://arxiv.org/abs/2502.04878
  - SAE stitching and meta-SAEs show SAE latents are neither complete nor atomic.
  - Ranges: ranges works in a fixed basis, so this critique mostly does not apply. It does apply to merged ranges: check whether a wide range splits into islands when the gate has more pairs.

## 2. Model diffing

Crosscoders, the crosscoder diffing updates, sparsity artifacts (Minder et al.), diff-SAEs, the KL-gap metric (Dumas et al.), narrow fine-tuning traces, stage-wise diffing and weight diffing are in [literature.md §2](literature.md). New items below.

### Sources

- **Fine-Tuning Enhances Existing Mechanisms (CMAP).** Prakash, Rott Shaham, Haklay, Belinkov, Bau, 2024. https://arxiv.org/abs/2402.14811
  - Did: entity tracking in Llama-7B and math fine-tunes. The same circuit runs in both. Cross-model activation patching (CMAP) moves activations from the fine-tuned model into the base model.
  - Validation: the base model's circuit, run on the fine-tuned model, beats the full base model.
  - Ranges: CMAP restricted to moved bands. Patch the post-trained model's activations into the base model only for neurons whose bands moved. Measure the behaviour gap recovered.
- **Safety Neurons.** Chen et al., 2024. https://arxiv.org/abs/2406.14144
  - Did: inference-time activation contrasting between aligned and unaligned models finds about 5% safety neurons. Dynamic activation patching of only those restores over 90% of safety performance without hurting general ability.
  - Found: safety and helpfulness neurons overlap but need different activation patterns.
  - Ranges: this is neuron-level diffing, and "same neurons, different activation patterns" is a band claim. Compare their neuron set with neurons whose bands move between Qwen3-0.6B-Base and Qwen3-0.6B.
- **Assessing the Brittleness of Safety Alignment via Pruning and Low-Rank Modifications.** Wei et al., 2024. https://arxiv.org/abs/2402.05162
  - Did: scored weights on safety data and on utility data (SNIP, Wanda), and took the set difference. About 3% of parameters are safety-critical. Removing them breaks safety, not utility.
  - Ranges: a direct baseline for the refusal-corpus-split experiment. Score neurons by importance on harmful vs harmless prompts, take the set difference, and compare with neurons whose bands differ between the two fits.
- **SAEs (Usually) Transfer Between Base and Chat Models.** Kissane, Krzyzanowski, Conmy, Nanda, AF 2024. https://www.alignmentforum.org/posts/fmwk6qxrpW8d4jvbd/saes-usually-transfer-between-base-and-chat-models
  - Metrics: CE loss recovered, explained variance, L0. A base SAE recovers about 98.85% of CE loss on Mistral-7B chat activations.
  - Failure: outlier-norm tokens such as BOS. Gemma v1 2B did not transfer.
  - Ranges: cross-apply the base gate to the chat model and the reverse. Report where it fails by token type. Template tokens and BOS are the expected failures.
- **Model Diff Amplification.** Aranguri & McGrath, Goodfire 2025. https://www.goodfire.com/papers/model-diff-amplification
  - Method: sample from logits_after + α(logits_after − logits_before).
  - Validation: rare harmful outputs went from about 1 in 10,000 to about 1 in 30 in an emergent-misalignment model. A backdoor phrase rose about 100×.
  - Ranges: a behaviour-level check for a band diff. Amplify only through moved-band neurons (scale their activation difference). If the rare behaviour still rises, the moved bands carry it.
- **Convergent Linear Representations of Emergent Misalignment.** Soligo, Turner, Rajamanoharan, Nanda, 2025. https://arxiv.org/abs/2506.11618
  - Did: 9 rank-1 LoRA adapters misalign Qwen2.5-14B-Instruct. A direction from one fine-tune ablates misalignment in others.
  - Validation: transfer across fine-tunes with different data and LoRA ranks.
  - Ranges: a model organism with a known, tiny diff. Gate both models and check that band changes concentrate where the adapters write.
- **Base Models Know How to Reason, Thinking Models Learn When.** Venhoff et al., 2025. https://arxiv.org/abs/2510.07364
  - Constructive diffing: rebuild the base-to-fine-tuned gap from interpretable parts. Score the share of the gap recovered (about 76% for RL models, 11% for SFT-distilled).
  - Ranges: report the share of the behaviour gap that band-moved neurons recover, not only that bands moved.
- **Persona Features Control Emergent Misalignment.** Wang et al., OpenAI 2025. https://arxiv.org/abs/2506.19823
  - SAE-based diffing of misaligned fine-tunes. Details not read beyond the abstract [unverified].
- **Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks.** Jain et al., 2023. https://arxiv.org/abs/2311.12786
  - Found: fine-tuning mostly adds a thin "wrapper" on existing capabilities.
  - Ranges: predicts few moved bands, localised in late layers. Testable.
- **Simple Mechanistic Explanations for Out-of-Context Reasoning.** Wang et al., 2025. https://arxiv.org/abs/2507.08218
  - Found: some fine-tunes amount to adding a steering vector.
  - Ranges: a steering-vector diff would show up as a shift of medians and both tails together, not as new islands. Check which kind of change you see.

### A diffing protocol for ranges

- Models: Qwen3-0.6B-Base and Qwen3-0.6B (both on the Hub). Qwen3-8B-Base and Qwen3-8B for the big run.
- Calibrate each model on the same corpus. Report moves in percentile units and in raw units.
- Floor: train three seeds per model. A band difference counts only if it exceeds the seed-to-seed difference (see `exp/open-start-seeds`).
- Include a third arm: the base model trained on chat-formatted text. This separates "the data changed" from "the model changed" (the stage-wise 2×2 in literature.md).
- Validation, none of which is in the objective:
  1. Behaviour recovery by CMAP restricted to moved-band neurons, vs matched random neurons.
  2. Overlap with an independent neuron diff (Chen et al. activation contrasting, Wei et al. set difference).
  3. Cross-applied gates: KL cost of running one model under the other's gate, split by token type.
  4. Amplification through moved-band neurons only.

## 3. Neuron, threshold and activation-sparsity baselines

Already in literature.md: NeuronLens, JumpReLU, CATS, CHESS, TEAL, SCAP, Optimal Ablation, Edge Pruning, lazy neurons, ProSparse, negative pre-activations, PACT/LSQ, universal neurons, LAPE.

- **Deja Vu: Contextual Sparsity.** Liu et al., 2023. https://arxiv.org/abs/2310.17157
  - Predicts per input which heads and MLP neurons to skip.
  - Ranges: a per-token learned keep baseline. Its predictor sees the input, so it should beat a fixed per-neuron band. The gap measures what a fixed band gives up.
- **ReLU Strikes Back.** Mirzadeh et al., 2023. https://arxiv.org/abs/2310.04564
  - ReLU-fied LLMs reach high activation sparsity with little loss, after training.
  - Ranges: an upper bound on sparsity when weights may change.
- **Wanda.** Sun, Liu, Bair, Kolter, 2023. https://arxiv.org/abs/2306.11695. **SparseGPT.** Frantar & Alistarh, 2023. https://arxiv.org/abs/2301.00774
  - Weight pruning, not activation gating.
  - Ranges: Wanda's score (|weight| × |input activation|) gives a per-cell baseline. Keep the cells with the largest |x_i| × ‖W_down[:, i]‖ at the same kept share. If ranges does not beat this, the learned bands are mostly output-weighted magnitude.
- **Neurons in LLMs: Dead, N-gram, Positional.** Voita, Ferrando, Nalmpantis, 2023. https://arxiv.org/abs/2309.04827
  - Many early-layer OPT neurons are dead or token/n-gram detectors. Some are positional.
  - Ranges: break down gate behaviour by neuron type. N-gram detectors should keep one tail. Positional neurons may need interior ranges.
- **Confidence Regulation Neurons.** Stolfo et al., 2024. https://arxiv.org/abs/2406.16254
  - Entropy neurons act through the unembedding null space and regulate confidence. Token frequency neurons shift toward the unigram distribution.
  - Ranges: KL is sensitive to confidence, so the gate should keep these neurons widely, even at small magnitude. Magnitude baselines would not. A check that the gate finds a known mechanism.
- **Massive Activations.** Sun, Chen, Kolter, Liu, 2024. https://arxiv.org/abs/2402.17762
  - A few activations are up to 100,000× larger and act as biases.
  - Ranges: check how many kept tail cells are massive activations at BOS or delimiters. If most KL gain comes from them, the result is about attention sinks, not features.
- **Finding Neurons in a Haystack.** Gurnee et al., 2023. https://arxiv.org/abs/2305.01610
  - k-sparse probes find neurons for features. Some features are in superposition across neurons.
  - Ranges: probes restricted to kept cells vs replaced cells.
- **Language Model Circuits Are Sparse in the Neuron Basis** and **Transformer KV Memories Are Nearly as Interpretable as SAEs**: see §1. Both say neurons are a strong basis. Ranges asks a finer question: which part of each neuron's range.

## Circularity check

The objective has six parts. A test is independent of a part if it changes or does not use it.

| Test | Weights | Metric (output KL) | Data (WikiText) | Fill (median) | Unit choice | Aggregation (mean) |
| --- | --- | --- | --- | --- | --- | --- |
| Random-weights null | **changed** | same | same | same | same | same |
| RelP circuit agreement | same | **different** (attribution, faithfulness) | **different** (task prompts) | same | **independent** (RelP picks units) | **different** (per token) |
| Within-band resample | same | same | same or different | **changed** | same | same |
| Jacobian alignment | same | **different** (first order) | held-out | same | same | same |
| Base vs post-trained diff | **changed** (second model) | **different** (behaviour) | **different** | same | same | same |
| Planted bands | **changed** (we edit them) | **different** (recovery vs ground truth) | same | same | **independent** (planted) | **different** |
| Board-game models | **changed** | **different** (board-state probes) | **different** | same | same | same |
| Auto-interp per decile | same | **different** (LLM judge) | **different** | not used | same | **different** |
| SAEBench on gated neurons | same | **different** | **different** | not used or same | same | **different** |
| Worst-case tokens | same | same | **different** (searched) | same | same | **changed** (max) |
| Init convergence | same | **different** (agreement) | same | same | same | same |
| Random matched gates | same | same | held-out non-WikiText | same | same | same |
| Downstream concept removal | same | **different** (task accuracy, collateral) | **different** | same | same | **different** |
| Special-neuron check | same | **different** (known roles) | same | same | **independent** (other papers) | same |

- Random matched gates are the weakest test. They share the metric, fill and unit choice. Use them as a needed control, not as proof.
- The RelP, planted-band and diffing tests are the strongest. They change two or more parts at once.
- The interventions run so far share the weights, metric family and fill. That is why they were rightly set aside.

## Notes and things not verified

- The brief named "Lindsey et al. Jacobian SAEs". The Jacobian SAE paper is by Farnik, Lawson, Houghton, Aitchison (2025). No Lindsey paper on Jacobian SAEs was found.
- The brief described Ye et al. 2025 as "thresholded neurons". The paper evaluates raw, TopK (k = 10) and norm-scaled FF neurons, not learned thresholds.
- 2610.24521 Appendix P numbers came from a summarising fetch of the HTML. Only the 72.6% figure is quoted here. Recheck others against the PDF before citing.
- Chance levels and neuron baselines for the Anthropic sort eval were not stated in the part of the page that was read.
- Whether SAEBench and MIB support Qwen3 without changes was not checked.
- Persona Features (Wang et al. 2025) and Bills et al. 2023 were read only at abstract or table-of-contents level.
- Whether percentile calibration is meaningful on a random-weights Qwen3 is untested. Activations of a random model may be near-Gaussian with no steep edges, which alone could remove islands. Report that as part of the null result, not as a confound to ignore: also run a random model whose per-neuron activation histograms are matched (for example by shuffling weights within each matrix).
- The planted-band design is a proposal. No paper was found that plants activation-range mechanisms.
