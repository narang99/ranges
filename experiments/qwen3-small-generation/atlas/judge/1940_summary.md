# Neuron 1940 (layer 27 MLP): Haiku explain-then-detect

- Explainer: one Haiku subagent per tail saw `1940_<tail>_explain.md` (15 most extreme + 15 random tail tokens, with values) and wrote `1940_<tail>_explanation.md`.
- Judge: a fresh Haiku subagent saw only the explanation and 40 shuffled held-out tokens (`1940_<tail>_score.md`): 20 random tail tokens unseen by the explainer, 20 random replaced-range tokens. Chance is 0.5.
- Graded by `judge_score.py` against `1940_<tail>_key.json`. The low-tail judge prompt shortened a few long contexts with "...".

| tail | accuracy | precision | recall | held-out tail values |
| --- | ---: | ---: | ---: | --- |
| above p96.1 | 0.575 | 0.71 | 0.25 | 18 of 20 at +0.21 to +0.85; 2 spikes (+13.7, +14.9), both caught |
| below p4.0 | 0.55 | 0.56 | 0.50 | 16 of 20 at -0.22 to -0.69; 4 at -2.9 to -22.7 |

- Spikes (|value| > ~5) read cleanly: the first fragment of a word split by the tokenizer (`fl`anked, `uns`atisfactory, `S`zenwald).
- The moderate tail, which is most of each tail and where the gate's lo/hi sit, has no explanation a judge can use: both judges are near chance on it.
