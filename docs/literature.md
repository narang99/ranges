# Related work

Two literature searches from 2026-12-06, done by search agents with web search.
Items marked [unverified] were not confirmed from a fetched page.

## 1. Work close to our gate

Our gate is per native neuron: two learned tails plus interior intervals, trained against output KL with an L0-style penalty, and every other cell is filled with the median.

### Closest works

- **Neurons Speak in Ranges (NeuronLens).** Haider, Rizwan, Sajjad, Ju, Siddique, TMLR 2026. https://arxiv.org/abs/2502.06809
  - Concepts occupy near-Gaussian, low-overlap value bands within one neuron. Intervening on one concept's μ±2.5σ band hurts unrelated concepts less than masking the whole neuron.
  - Differs from ours:
    - the ranges are supervised statistics, one per concept;
    - the fill is zero;
    - there is no KL or sparsity objective;
    - the models are small, with one layer each.
- **JumpReLU SAEs.** Rajamanoharan et al., 2024. https://arxiv.org/abs/2407.14435
  - The same rectangle-kernel straight-through thresholds with an L0 penalty.
  - Differs from ours: one threshold per SAE latent, an MSE reconstruction loss, and a zero fill.
- **CATS, CHESS, TEAL, SCAP:** replace a middle band with a constant to make activations sparse.
  - CATS: https://arxiv.org/abs/2404.08763
  - CHESS: https://arxiv.org/abs/2409.01366
  - TEAL: https://arxiv.org/abs/2408.14690
  - SCAP: https://arxiv.org/abs/2412.07174
  - SCAP is the closest. It centers each channel on its mode, then prunes values near that mode.
  - Differs from ours:
    - thresholds are calibrated per layer or channel, not learned against KL;
    - they have no interior intervals;
    - they are evaluated on task accuracy, not output faithfulness.
- **Optimal Ablation.** Li & Janson, NeurIPS 2024. https://arxiv.org/abs/2409.09951
  - Learns the replacement constant that minimizes loss. It is a direct upgrade to our median fill.
- **Edge Pruning.** Bhaskar et al., NeurIPS 2024. https://arxiv.org/abs/2406.16778
  - Learned masks trained against KL, but each mask covers a whole edge, not a value range.

### Supporting or in tension

- **Lazy neurons:** only 3–6% of MLP activations are nonzero in ReLU Transformers. https://arxiv.org/abs/2210.06313
- **ProSparse and ReLU Strikes Back:** reach about 90% sparsity, but by retraining the model.
- **Negative pre-activations matter:** these support keeping `lo`.
  - Kong et al., ICLR 2026: https://arxiv.org/abs/2509.24198
  - GLUScope: https://arxiv.org/abs/2602.23826
  - Anthropic, "Returning to the Neuron Basis", 2026: https://alignment.anthropic.com/2026/neuron-basis-theory/
- **Linear Explanations for Individual Neurons** (Oikarinen & Weng, ICML 2024) says top activations carry little of a neuron's causal effect. https://arxiv.org/abs/2405.06855
  - This is in tension with our tails result. It studies vision models, and its ablation details are [unverified].
- **Learned range boundaries in quantization:** PACT (https://arxiv.org/abs/1805.06085) and LSQ (https://arxiv.org/abs/1902.08153).
  - They are close mathematically but have the opposite aim: they clip the tails, while we collapse the middle.
  - Our gate is a learned dead-zone quantizer. No paper was found with that framing.
- **Seed stability:**
  - SAE features: only about 30% are shared across seeds (Paulo & Belrose, ICLR 2026). https://arxiv.org/abs/2501.16615
  - Our neurons are fixed across seeds, so per-neuron Jaccard needs no feature matching.

### What seems new

No work was found that learns per-neuron keep sets of two tails plus disjoint interior intervals against output KL. The disjoint middle ranges that reproduce across seeds also appear new.

### Baselines to add

1. TEAL/CATS-style magnitude thresholds at matched kept share, with both a zero fill and a median fill.
2. SCAP mode-centered thresholds.
3. Optimal-ablation constants per neuron, with the gate frozen.
4. NeuronLens μ±τσ ranges as the keep set.
5. Whole-neuron learned masks at matched KL, to measure the gain from gating by range.
6. A symmetric |x − median| > θ gate, to isolate the value of asymmetric tails.

## 2. Model diffing, weighted towards two closely related models

### Example-driven diffing

- **Neel Nanda, "Neel Does Research (Vibe Coding Edition)":** Gemma 2 2B vs 9B. https://www.youtube.com/watch?v=LP_NTmMvp10
  - The transcript was not read [unverified]. No write-up was found.
- **SAE on activation differences.** Aranguri, Drori, Nanda, AF 2025. https://www.alignmentforum.org/posts/XPNJSa3BxMAN4ZXc7/sae-on-activation-differences
  - Picks the tokens with the highest KL between base and chat, then attributes the gap to the latents of a diff-SAE.
- **What We Learned Trying to Diff Base and Chat Models.** Dumas, Minder, Nanda, AF 2025. https://www.alignmentforum.org/posts/xmpauEXEerzYcJKNm/what-we-learned-trying-to-diff-base-and-chat-models-and-why
  - Metric: the share of the KL gap a method recovers. Crosscoder recovered about 60%, diff-SAE about 88%.
  - Template tokens dominate the gap.
- **Diff Mining.** Kocher et al., 2026. https://arxiv.org/abs/2608.26462
  - Uses logits only to find the tokens a fine-tune amplifies.
- **Narrow Finetuning Leaves Clearly Readable Traces.** Minder et al., ICLR 2026. https://arxiv.org/abs/2510.13900
  - Narrow data leaves strong artifacts. Mixing in general text removes them.
- **The Quantization Model of Neural Scaling.** Michaud et al., NeurIPS 2023. https://arxiv.org/abs/2303.13506
  - Mines per-token loss across Pythia sizes and clusters tokens into skills.
- **LLM-based diffing baselines:**
  - Chughtai et al., AF 2026: https://alignmentforum.org/posts/qi4mNbZYAFDYwfRba/building-and-evaluating-model-diffing-agents
  - Kempf et al., 2026: https://arxiv.org/abs/2602.10371

### Crosscoders

- **Sparse Crosscoders.** Lindsey et al., Anthropic 2024. https://transformer-circuits.pub/2024/crosscoders/index.html
- **Insights on Crosscoder Model Diffing.** Anthropic, 2025. https://transformer-circuits.pub/2025/crosscoder-diffing-update/index.html
- **Sparsity artifacts in crosscoders.** Minder, Dumas et al., NeurIPS 2025. https://arxiv.org/abs/2504.02922
  - Shared vs exclusive labels are fragile. Latent scaling and BatchTopK help.
- **Cross-Architecture Model Diffing.** Jiralerspong & Bricken, 2026. https://arxiv.org/abs/2602.11729
  - Includes Qwen3-8B.
- **Stage-Wise Model Diffing.** Bricken et al., Anthropic 2024. https://transformer-circuits.pub/2024/model-diffing/
  - A 2×2 design: {model} × {data}.
- **Crosscoding Through Time.** Bayazit et al., ACL 2026. https://arxiv.org/abs/2509.05291
  - Compares Pythia checkpoints.

### Weight diffing

- Watch the Weights: https://arxiv.org/abs/2508.00161
- Learning to Interpret Weight Differences: https://arxiv.org/abs/2510.05092
- Both could pick which down-projection columns changed, before any gating.

### Matching across sizes or seeds

- **CKA.** Kornblith et al., 2019. https://arxiv.org/abs/1905.00414
- **Convergent Learning.** Li et al., 2015. https://arxiv.org/abs/1511.07543
  - Matches neurons one to one by correlation.
- **Universal Neurons in GPT2.** Gurnee et al., 2024. https://arxiv.org/abs/2401.12181
  - Only 1–5% of neurons are universal across seeds.
- **Universality across LLMs via SAEs.** Lan et al. https://arxiv.org/abs/2410.06981
- **Semantic Convergence.** Son et al., 2025. https://arxiv.org/abs/2507.22918
  - Compares Gemma-2 2B and 9B.
- **Model stitching.** Chen et al., NeurIPS 2025. https://arxiv.org/abs/2506.06609
  - Affine maps between sizes of one model family.

### Domain diffing within one model

- **Language-Specific Neurons (LAPE).** Tang et al., ACL 2024. https://arxiv.org/abs/2402.16438
- **SAE data-analysis toolkit.** Jiang et al., ICML 2026. https://arxiv.org/abs/2512.10092
- **Pruning as a Domain-specific LLM Extractor.** Zhang et al., 2024. https://arxiv.org/abs/2405.06275
- **Are Neural Nets Modular?** Csordás et al., ICLR 2021. https://arxiv.org/abs/2010.02066
  - Compares per-task masks by overlap.

### How our gate could diff two related models

- **Same architecture (base vs instruct, or two checkpoints).**
  - Compare kept sets neuron by neuron, in both percentile and raw units.
  - Cross-apply: run model B under model A's gate. The KL cost is the diff.
- **Different sizes.**
  - Match neurons by activation correlation first; expect a few percent to match.
  - Otherwise, compare layers with CKA or with stitching.
- **Starting from tokens where the small model is wrong.**
  1. Mine tokens with a high loss or KL gap between the two models.
  2. Train the gate on those tokens and on control tokens.
  3. Treat neurons whose ranges change, or matter only on the divergent tokens, as candidates.
  4. Check them by patching and measuring the share of the KL gap closed.

## Most actionable next steps

1. Report the recovery of the KL gap, against a cross-applied gate baseline.
2. Diff only ranges that reproduce across seeds within one domain.
3. Mix some general text into each narrow domain, to avoid format artifacts.
4. Beat simple baselines: quantile shift, NeuronLens ranges, LAPE entropy, and TEAL/SCAP thresholds.
5. Try optimal-ablation constants in place of the median fill.
