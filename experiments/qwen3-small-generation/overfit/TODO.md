# Parked experiments (HumanEval/2 overfit gate)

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
