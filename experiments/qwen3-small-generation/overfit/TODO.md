# Parked experiments (HumanEval/2 overfit gate)

- **Self-repair control (key threat to the method).** Low KL after replacing a range does not show the range is unused:
  later layers can make up for a removed component (the Hydra effect, self-repair). The learned thresholds minimize
  KL, so they may measure how much damage the model absorbs rather than what it uses.
  - Three readings of "the learned gate removes S and the output holds": A, pruning (S was a dead branch); B, the
    learned bands engineer compensation (a new circuit); C, the model's own backup components take over (as the
    backup name mover heads in IOI).
  - Test: for each ablation, report the total effect (ablate, let the model run on) next to the unrepaired effect
    (ablate, but hold everything downstream at intact values: layers, attention patterns, norm scales). Large
    unrepaired with small total means repair hides real importance.
  - First clue at ` return`: setting the replaced set to the median removes +0.85 from the ` number` logit on the
    direct path; the total effect of a similar ablation is +0.3 to +0.6. No sign of large hidden importance there, but
    internal paths were not checked.
- **Why S hurts the learned model through indirect paths.** S (learned band, in a p5/p95 tail) is optional in intact
  (KL 0.014 when removed) but hurts the learned model when added back, even at intact values (0.024 -> 0.090); a random
  undo of equal size does not (0.024-0.036). S's direct push on the output is small (KL 0.0002-0.015 per token) and
  nothing rebuilds it consistently (`s_compensation_HumanEval-2.md`), so the harm goes through later layers. Kept-neuron
  drift and attention changes are large and cancel at the output.
- **Compensation at important downstream components (test 3 of A vs B).** For heads 25.11 and 26.3 and big tail
  neurons such as 974: how much removing S alone in the intact model moves them, against how much they actually moved
  in the learned model. The share that comes back is a compensation ratio per target.

- **Why heads 25.11 and 26.3 write less under the gates.** They carry most of the attention's push toward ` number`
  at ` return` (intact +6.18 and +5.32; learned +4.76 and +4.36; p5/p95 +3.70 and +3.40), with almost no change in
  where they look (KL at ` return` 0.019 and 0.040).
  - Step 1: split each head's change into pattern change, value change, and the cross term; per key token.
  - Step 2: split the value change at each key token into upstream layers (each MLP and attention output), projected
    through the head's value path onto the readout (DLA with the head folded into the readout).
  - Step 3: for an MLP layer that stands out, split its change into the gate's own decision (after minus before the
    gate) and drift from further upstream (before the gate minus intact).
  - Check: activation patching. Copy one layer's intact output into the learned model at the key tokens and see how
    much of the heads' contribution returns.
- **Outlier ablation on held-out problems.** Set every replaced-set neuron beyond p10/p90 to the median in the intact
  model, on HumanEval problems the gate was not trained on. On HumanEval/2 (in-sample) ` number` stays top
  (0.757 -> 0.752).
- **Binned single-neuron ablations.** Replaced vs kept neurons within the same percentile bin (and layer group), to
  separate "the gate keeps important neurons" from "kept neurons are further from the median".
- **Drift of kept neurons.** For neurons the learned gate keeps at their poles in the intact model, how far their
  values move in the learned model, by layer, weighted by importance.
- **Attribution patching across all layers and tokens.** Total-effect score for every neuron, then the share of the
  important ones that the gate replaces.
- **More harmless-edit baselines** for attention KL (four edits so far: mean KL 0.014 vs learned 0.085).
- Deferred earlier: full two-tail training on 0.6B; warmup plus cosine learning rate; README updates.
- **Are the late neurons that push against ` number` brakes?** A brake reads a signal that is already in the stream and
  writes against it, so it goes quiet when the signal weakens. This could explain why later layers react to an ablation.
  - Hint (one prompt, only a correlation): attention's push on ` number` goes +17.5 intact, +15.0 learned, +11.4 p5/p95.
    Neuron 27.974 goes -4.1, -3.0, -1.7. Neuron 26.861 goes -2.7, -1.7, -0.8. Neuron 25.1009 goes -1.1, -0.5, -0.2.
  - Test, intact model at ` return`: scale the outputs of heads 25.11 and 26.3 from 0 to 1.5 and read the values of
    27.974 and 26.861. Head 26.3 runs before the layer-26 MLP, so both neurons can read both heads.
  - Control: scale random heads of the same layers.
  - A brake follows the heads' push both up and down. A neuron that stays put is not responding to these heads.
  - Cheap first check, weights only (Gerstner et al., EMNLP 2026, https://aclanthology.org/2026.emnlp-main.455): does the
    neuron write against what it reads? Compute cos(up row, down column), with the RMSNorm gain folded into the gate and
    up rows and both up and down multiplied by sign(cos(gate, up)). Compare with random neurons of the same layers.
    - With the gate open, a negative cosine opposes the `up` direction whatever the sign of the neuron's value.
    - This only finds candidates. The head-scaling test shows whether the neuron reacts.
  - Literature (search agent, 2026-12-09; papers not re-read, nothing found on Qwen3):
    - Copy suppression, GPT-2 small head 10.7: reads "token T is predicted" and T in context, writes about minus T's
      unembedding row. Weights and ablation. https://arxiv.org/abs/2310.04625
    - Layer-2 heads of a 4-layer model erase about 91% of one layer-0 head's output. https://arxiv.org/abs/2310.07325
    - Counterweight neurons oppose a true/false verdict neuron, including in Qwen2.5-7B. Recent preprint, no replication
      found. https://arxiv.org/abs/2610.02173
    - Share of self-repair on name copying: 39% in GPT-2 small, about a third in GPT-2 XL. In Pythia, brakes offset about
      73% of the loss at 410M and just over 10% at 12B. https://arxiv.org/abs/2611.07891 (XL and Pythia)
    - Dropout is not needed: the effect appears in a model trained without it. https://arxiv.org/abs/2307.15771
- **Beacons: can a few neurons stand in for a direction?** If a concept is a direction written by many MLP neurons, a small
  set of them (beacons) may be enough to work out the whole direction.
  - The idea, in steps:
    - One neuron's activation may be predictable by a linear model from how the other neurons fire.
    - A direction should be predictable the same way, from a sparse set of neurons.
    - All directions are then covered by a set of sparse linear models.
    - A gate could pick which model to use, as in a mixture of experts.
  - Open worries:
    - The gate may reach a trivial solution, because it sees the full vector.
    - This may be an elaborate form of clustering.
  - Dense prediction proves little. An MLP's output is already linear in all its neurons, so the question is how few are
    enough, on held-out text.
  - Possible first test, with no gate: predict the values our thresholds replace from the values they keep, with a sparse
    linear model. Use the prediction in place of the median and compare KL.
  - Sharper version: look for **sets of neurons that often sit in certain ranges at the same time**, such as
    {A: p60-65, B: above p97, C: p10-15, ...}. The ranges need not be high.
    - It is not a rule between two neurons, and it need not cover every neuron or every token.
    - Each set is a group of neurons with their ranges, plus the tokens where it shows up. Sets may overlap.
    - The known name for this is biclustering: grouping tokens and neurons at once.
    - Beacons are then the smallest part of a set that identifies it.
