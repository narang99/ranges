# Splitting the change in a neuron's input across upstream pieces, through RMSNorm

Used by `neuron_input_change.py`. It explains why one MLP neuron's input differs between two models (for example the
intact and learned models) at the same token: how much each upstream piece of the residual stream contributed, plus
the change of the norm scale. Every step is algebra; the rows add up exactly to the change.

## Setup

The residual stream entering layer $\ell$'s MLP at the token is a sum of pieces:

$$
x = \text{embed} + \sum_{j \le \ell} \text{attn}_j + \sum_{j < \ell} \text{mlp}_j = \sum_p p .
$$

The MLP applies RMSNorm with weight $\gamma$ and then projects. For one neuron, its gate input is

$$
g = w \cdot \left( \gamma \odot \frac{x}{r} \right), \qquad r = \operatorname{rms}(x) = \sqrt{\tfrac{1}{d} \textstyle\sum_i x_i^2 + \varepsilon} ,
$$

with $w$ the neuron's row of `gate_proj` (the `up` half is the same with the row of `up_proj`). $r$ is one positive
number for this token in this model. Since $w \cdot (\gamma \odot x) = (\gamma \odot w) \cdot x$, write
$\hat w = \gamma \odot w$:

$$
g = \frac{\hat w \cdot x}{r} .
$$

## The change between two models

Model $I$ (intact) and model $L$ (learned) read the same text:

$$
\Delta g = g_L - g_I = \hat w \cdot \left( \frac{x_L}{r_L} - \frac{x_I}{r_I} \right) .
$$

Add and subtract $x_I / r_L$:

$$
\frac{x_L}{r_L} - \frac{x_I}{r_I}
= \frac{x_L - x_I}{r_L} + x_I \left( \frac{1}{r_L} - \frac{1}{r_I} \right) .
$$

The pieces are additive, so $x_L - x_I = \sum_p (p_L - p_I)$, and

$$
\Delta g = \underbrace{\sum_p \frac{\hat w \cdot (p_L - p_I)}{r_L}}_{\text{one row per piece}}
\; + \; \underbrace{\hat w \cdot x_I \left( \frac{1}{r_L} - \frac{1}{r_I} \right)}_{\text{norm row}} .
$$

Since $\hat w \cdot x_I = g_I \, r_I$, the norm row simplifies:

$$
\text{norm row} = g_I \left( \frac{r_I}{r_L} - 1 \right) .
$$

It is the intact input rescaled because the stream's overall size changed, whatever the pieces did. If
$r_L = 1.1\, r_I$, the intact input shrinks by about 9% from rescaling alone.

## The split is not unique

Adding and subtracting $x_L / r_I$ instead gives another exact split:

$$
\Delta g = \sum_p \frac{\hat w \cdot (p_L - p_I)}{r_I} \; + \; g_L \left( 1 - \frac{r_L}{r_I} \right) .
$$

The two differ only in how the norm change is shared between the rows. The symmetric choice (the Shapley value of the
two "factors", pieces and scale) is their average:

$$
\Delta g = \sum_p \hat w \cdot (p_L - p_I) \cdot \frac{1}{2} \left( \frac{1}{r_L} + \frac{1}{r_I} \right)
\; + \; \frac{1}{2} \left[ g_I \left( \frac{r_I}{r_L} - 1 \right) + g_L \left( 1 - \frac{r_L}{r_I} \right) \right] .
$$

All three add up to $\Delta g$ exactly. The script prints all three; a row whose size depends on the choice shows the
norm change matters for it. When $r_L \approx r_I$ they agree.

## What it does not say

- Each row blames the last writer: if layer 20's MLP output changed because layer 10 changed, the layer-20 row
  carries it. Finding root causes means repeating the split for that piece's own inputs.
- It splits the neuron's input ($g$ or $up$), not its value $\operatorname{SiLU}(g) \cdot up$, which is nonlinear.

## Background

- Residual stream as a sum of pieces, read through a direction: Elhage et al. 2021, "A Mathematical Framework for
  Transformer Circuits" (the basis of direct logit attribution).
- Comparing runs by subtracting per-component contributions: activation and attribution patching (see `READING.md`).
- Splitting the change of a ratio into a component part and a scale part, and the ordering problem: the
  Kitagawa / Oaxaca-Blinder decompositions in demography and economics; the symmetric average is the Shapley value.
