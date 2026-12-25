# Parked: what to optimise so that reasoning survives (2026-12-25)

Status: parked on 2026-12-25. Nothing here has been run.

## The question

Goal: keep sparsity while fixing the coding problems. A gain that comes from keeping more values does not count.

The starting view:

- KL gives a decent answer overall, but it may be the wrong thing to test or optimise.
- Some parts of an answer matter more than others. How do we know which ones?
- We need a concrete measure of where reasoning worked or broke, finer than solved or not solved.
- RL is the worst case, because it is likely slow.
- Attention KL and residual FVU protect the network's insides. They sidestep the question.

## What our data says

- Python text in training cut KL on held-out Python by 28% (0.283 to 0.204). HumanEval went from 24 to 25 of 92.
- 50 of 89 lost maths answers already look wrong at the first calculation (labels by Claude).
- On lost maths problems, given the correct answer so far, the baseline gate picks the same next token about 92% of the time.
  The figure for kept problems was not saved, so this does not show that the other 8% cause the failures.
- At the tokens where the pick differs, attention patterns are not much worse: 0.222 against 0.215.
- Rerun noise is large. With another batch size the baseline re-solved 12 of 28 GSM8K problems.

## Proposed measure: hand the answer back

1. The gated model writes an answer.
2. Cut it at several points. The intact model finishes it several times from each cut.
3. The share of correct finishes is the value of that prefix.

- A sharp drop marks the tokens where reasoning broke.
- Use only problems the intact model solves reliably.
- Control: do the same with the intact model's own answers. They drop too, and that sets the noise level.

## Proposed objectives, cheapest first

1. Weighted KL: count the tokens at the drops more.
2. Margin: at a drop, push the right token above the wrong one.
3. RL on final answers.

## What would prove this wrong

- The value fades slowly, with no sharp drops. Then damage is spread out, and protecting the insides is the better path.
- Turning the gate off at the marked tokens does not rescue more answers than turning it off at random tokens.

## Before running anything

- Measure rerun noise.
- Use a larger coding test than 92 HumanEval problems.

## Literature

Full write-up with sources: [reasoning-literature.md](reasoning-literature.md). Most sources are preprints. None tests learned per-neuron thresholds.

- **KL itself is probably not the main fault.** The likelier faults are the text, whose words the model is reading, and averaging over all tokens.
  - On low-bit Qwen3 models, KL on fixed text kept 82% of short question answering but 35% on MATH-500.
  - Training on the model's own full answers, with a small reward for correct ones, raised that to 70% ([2609.26708](https://arxiv.org/abs/2609.26708)).
  - Our 32-token rollout run gave no gain, which counts against this. It used short continuations of general text, not full maths or code answers.
- **Which tokens matter?** For compressed models, confident tokens such as digits and operators ([2606.15682](https://arxiv.org/abs/2606.15682)). RL papers point to uncertain tokens instead. Results conflict, so every test needs a random control.
- **92% agreement is not reassuring.** A 1.5B and a 32B model differ on only 11% of tokens ([2505.21600](https://arxiv.org/abs/2505.21600)).
- **RL is not the first step.** From a damaged model, RL alone made results worse in one study ([2610.29378](https://arxiv.org/abs/2610.29378)).
- **The main risk is capacity.** Pruning 5% of neurons took a 1.5B coding model from 62.80 to 47.56 on HumanEval, and tuning only brought it to 48.78 ([2604.27115](https://arxiv.org/abs/2604.27115)). 10% kept may be too little for code.

## Suggested first experiment (no training)

- The gated model writes the answer. Where the two models disagree, the intact model replaces the token, but only for one kind of token at a time.
- Kinds: digits and operators, confident tokens, uncertain tokens, a random pick among disagreements, and all disagreements as the ceiling.
- Change the same number of tokens for each kind.
- Wrong if random disagreements rescue as many answers as the chosen kind.
- Record the hand-back curve and whether any of 8 sampled answers is right. If none is, the gate may have lost capacity, and a better loss will not fix it.

## What the residual loss showed (2026-12-25)

- The residual FVU loss brought attention patterns and the residual stream closer to intact at the same kept share (by 21% and 16% on prose).
- HumanEval 23.9% and GSM8K 22.7% are within noise of the baseline at the same kept share.
- With attention KL, that makes two losses that fixed the insides and not the answers.
- Details: the residual FVU entry in [EXPERIMENTS.md](../EXPERIMENTS.md#residual-fvu).

## Also parked: is 10% kept too little for code and maths? (2026-12-25)

- If it is, no loss will fix the answers.
- Cheap check, no training: sample 8 answers per problem from the baseline gate and from intact. Count problems where any answer is right.
- If the gate is rarely right even once on problems intact solves, it has probably lost the ability.
- Then benchmark baseline snapshots with more kept. Epoch 4 (22.9%) and epoch 2 (45.7%) were never run on GSM8K or HumanEval.
