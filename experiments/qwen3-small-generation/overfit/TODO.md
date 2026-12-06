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
