# Learned Thresholds

Model: Qwen3-0.6B (base model, does not do assistant-like behavior)

## Main results

All of this is on one prompt, and the thresholds were trained on that same prompt.

1. **The neuron that got median ablated had almost no effect on the answer in the intact model.** Neuron 937 sits in its extreme low tail in the intact model, but contributes only +0.006 to a logit gap of +4.15.
2. **That neuron was not about this kind of code.** It fires most strongly on code that builds lists. Our answer is `return number - int(number)`, which builds no list.
3. **All the median ablated neurons together matter little for the winning logit.** Setting them to the median removes +0.85 from a logit of 24.64 (direct effect).
4. **The learned thresholds also remove some extreme values that p5/p95 keeps.** The intact model does not need these values. The learned model gets worse if we put them back. We do not know why yet.

## Setup

We have three models.

- **Intact:** the original model.
- **p5/p95:** for every MLP neuron in every layer, any value between its 5th and 95th percentile is replaced by its median. Only the extreme values (the tails) pass through.
- **Learned:** the same, but each neuron has its own lower and upper threshold. They start at p5/p95 and are trained to keep the output close to the intact model (low KL) while keeping few values.

Percentiles come from each neuron's activations on general text (WikiText-2). p50.0 in the tables below means the neuron was replaced by its median.

The p5/p95 model hurts performance on the HumanEval benchmark: it passes 9 of 92 problems, the intact model passes 42. The model starts going into repeating patterns of outputs, and sometimes flips the logic of an if condition (`in` becomes `not in`).

We overfit the thresholds on a single example to see what the learned thresholds are doing differently.

Prompt:

```python
def truncate_number(number: float) -> float:
    """ Given a positive floating point number, it can be decomposed into
    and integer part (largest integer smaller than given number) and decimals
    (leftover part always smaller than 1).

    Return the decimal part of the number.
    >>> truncate_number(3.5)
    0.5
    """
```

Intact reply:

```python
    return number - int(number)
```

p5/p95 reply (cut short, it keeps looping):

```python
    return 1 - (1 - 1 / 100) ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ** 10 ...
```

We see it going into a gibberish loop. We overfit the thresholds on only this prompt and its intact reply. The new model gives the same reply as the intact model. KL on this text goes from 0.476 to 0.031, with 11% of the values kept.

## Which neurons differ where the answer changes?

The answer changes right after `return`: the intact model predicts ` number`, the p5/p95 model predicts a space (the start of ` 1 - ...`). So we look at the neurons of all three models at the `return` token. The plot shows the difference in activations between the models, for all neurons, in percentile points.

![Difference in activations between the three models at the return token](neuron_diffs_return.png)

`intact - learned` and `intact - p5/p95` do not give a lot of information. Median ablation changes most neurons a little, which makes the whole plot colorful. The last plot, `learned - p5/p95`, is sparse: only 8.1% of neurons differ by 10 points or more.

These are the neurons in the last layer (layer 27) which differ most between learned and p5/p95:

| Neuron | Learned model keeps | Intact | p5/p95 model | Learned model |
| --- | --- | --- | --- | --- |
| **1663** | < p4.1 or > p98.2 | p90.9 | p1.2 | p99.1 |
| **915** | < p1.4 or > p96.5 | p99.5 | p2.5 | p99.4 |
| 680 | < p2.8 or > p96.0 | p99.1 | p50.0 | p0.5 |
| **937** | < p2.3 or > p98.3 | p1.1 | p0.6 | p50.0 |
| 356 | < p3.9 or > p95.1 | p98.0 | p50.0 | p99.1 |
| 994 | < p3.4 or > p94.3 | p97.6 | p50.0 | p99.1 |
| 173 | < p4.2 or > p97.3 | p1.3 | p50.0 | p0.9 |
| 333 | < p7.1 or > p97.8 | p99.8 | p99.1 | p50.0 |
| 783 | < p3.7 or > p97.9 | p95.4 | p98.9 | p50.0 |
| 1312 | < p1.2 or > p97.3 | p99.5 | p50.0 | p1.1 |

We looked at three of them: 1663 and 915, where the p5/p95 model flips to the opposite extreme, and 937, which the learned model median ablated. For each one we collected the tokens where it fires in the intact model, on general text and on HumanEval code (an atlas).

### 1663 and 915: the p5/p95 model flips them, the learned model does not

**1663**

- High tail (learned model): code statement keywords after an indent (`return`, `if`, `while`) sit at a median of p99.5. Over all 208 `return` tokens in the code, 51% are above the upper threshold and 15% are below the lower one.
- Low tail (p5/p95 model): the strongest firings are all type annotations in Python `def` lines, like `def decode_shift(s: str)`.

> The high tail looks like "we are at a return statement". The low tail looks more like "we are still in the function signature".

**915**

- It is high when an argument name is returned after `return`, which is what our example needs.
- When an argument name follows `return` (20 cases), 50% are above the upper threshold. When anything else follows (188 cases), 9% are.

Both tails of both neurons also have a lot of unrelated tokens, like pieces of split words. So these readings are suggestive, not proven.

### 937: the learned model median ablated it, and it is not about this code

This is the interesting one. It is in its extreme low tail in the intact model (p1.1) and in the p5/p95 model (p0.6). The learned model replaced it with the median.

The learned threshold would have kept the intact value. But in the learned model, the neuron's input had already changed because of the ablations in earlier layers. Its value before the threshold was p83.7, so it got replaced.

What does it fire on?

- The strongest low tail firings are code that builds lists:
  - `groups = [⟦s⟧[(3 * i):...]`
  - `"".join([⟦chr⟧(...`
  - `return [⟦num⟧ / (max_num - min_num) ...`
- Around the value it has in our example (p0.6 to p1.6), the biggest group is pieces of words and names in prose (15 of 42 sampled tokens).

So it is a neuron which does respond to code, but not to what this prompt needs. The learned model loses its firing and gets the answer right. The p5/p95 model keeps its firing and gets it wrong.

## Do the median ablated neurons matter for the answer?

We use direct logit attribution (DLA): how much a neuron's output directly pushes a token's logit. It does not count effects that go through later layers. For the last layer there are no later layers, so it is close to the full effect at this token.

### The three neurons

This is the push towards ` number` over the space token which the p5/p95 model picks. The total gap in the intact model is +4.15.

| Neuron | Intact | p5/p95 model | Learned model |
| --- | ---: | ---: | ---: |
| 937 (median ablated by learned) | +0.006 | +0.006 | 0.000 |
| 1663 | +0.001 | -0.003 | +0.004 |
| 915 | -0.125 | +0.020 | -0.091 |

937 had almost no effect on the answer in the intact model, even though it was at an extreme value. **An extreme activation does not mean that the neuron matters for this output.** The flips in 1663 and 915 do not explain the p5/p95 failure either.

### All the neurons

We take the intact model and split all its MLP neurons at `return` by what the learned thresholds would do to them. The logit of ` number` is 24.64.

| Set | Neurons | DLA on ` number` | Change in DLA if set to the median |
| --- | ---: | ---: | ---: |
| Replaced | 76,941 | +11.00 | **-0.85** |
| Kept | 9,075 | -3.89 | **+5.17** |

The last column is the one to look at. The replaced set has a large DLA, but it would have almost the same DLA at the median, so ablating it changes little. The kept set is about 8 times smaller and changes the logit about 6 times more. The kept neurons push *against* ` number` on the whole. The push towards ` number` comes mostly from attention (+17.52).

We also ablated random groups of neurons in the intact model, which includes the effects through later layers:

| Neurons ablated together | Replaced set: median logit change | Kept set: median logit change |
| ---: | ---: | ---: |
| 1 | 0.0005 | 0.0041 |
| 10 | 0.0042 | 0.0236 |
| 100 | 0.016 | 0.119 |

Part of this gap is expected. Kept neurons are further from their median, so ablating them is a bigger change. Per unit of distance, the gap is about 2 times.

## The values where the thresholds widened: what were they doing?

p5/p95 keeps everything below p5 and above p95. The learned thresholds widened for many neurons, for example to p2 and p98. Then a value at p96.5 is kept by p5/p95 but median ablated by learned. 89% of neurons widened on at least one side.

We call these values the **widened set**: extreme values which only the learned model removes. There are 2,136 of them at `return`. They are a set of neuron values at each token, not a fixed list of neurons.

**They were doing almost nothing directly for the answer.** In the intact model, the whole set together adds +0.003 to the ` number` logit compared to sitting at the median. One by one their effects are not zero (the sizes add up to 3.94), but the pushes up and down offset each other.

Then we tested what happens when we remove them or put them back. KL is against the intact model, averaged over the reply.

| Run | KL | Probability of ` number` |
| --- | ---: | ---: |
| Intact | 0 | 0.757 |
| Intact, widened set removed | 0.014 | 0.750 |
| Learned | 0.024 | 0.825 |
| Learned, widened set put back | **0.142** | **0.326** |
| Learned, widened set put back with its intact values | **0.090** | 0.564 |
| Learned, a random set of similar size put back (6 runs) | 0.024 to 0.036 | 0.70 to 0.81 |
| p5/p95 | 0.612 | 0.163 |

- The intact model does not need these values. Removing them changes almost nothing.
- The learned model depends on them being gone. Putting them back makes KL about 6 times worse, even though we are ablating *less*.
- It is not only because the values had drifted. Even their intact values hurt.

So keeping more of the model is not automatically better. The thresholds work together as a set. The harm has to come mostly through later layers, because the direct effect is so small. We have not traced it.

Two cautions. Training picked this set on this same prompt, so some harm from undoing it is expected. And the random set is not a perfect control, because its values are closer to the median.

## Attention patterns

We only ablate MLP neurons, but this also changes where attention looks. Mean KL(intact ‖ model), in nats per head and query token:

| | p5/p95 | Learned |
| --- | ---: | ---: |
| Mean, all layers and tokens | 0.127 | 0.085 |
| Median | 0.070 | 0.048 |
| At `return` | 0.143 | 0.103 |
| Worst single head and token | 11.9 | 2.19 |

![KL of the attention patterns against the intact model](attention_kl_HumanEval-2.png)

The learned model is closer to intact, but the two heatmaps look similar. As a baseline, we changed one word in the prompt in the intact model (four different edits). That gives a mean KL of 0.014. So the attention patterns in the learned model have moved about 6 times more than with a harmless edit, even though the reply is the same.

## What we can and cannot say

- The neurons which the learned thresholds ablate have little effect on the winning logit in the intact model.
- The inside of the learned model is still quite different from the intact model. Neurons like 937 move, and the attention patterns shift.
- We do not know if the learned model is the original circuit with the unneeded parts removed, or a somewhat different path to the same answer.
- The ablation results are partly circular. The thresholds were trained so that median ablation does not change the output on this prompt. The same tests need to be run on held-out prompts.
- Low KL can also mean that later layers made up for the damage (self-repair), and not that the ablated parts were unused. We have not tested this.

## Open questions

- Do these results hold when the thresholds are trained on a large amount of data?
- Why does putting the widened set back hurt the learned model?
- When a positive contribution is ablated, was a negative one cancelling it in the intact model?
- Where does the drift start?
