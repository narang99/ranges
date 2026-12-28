# ranges

Which activation values does a language model need?

This repository learns two thresholds per MLP neuron of a frozen model. A value between them is replaced by the
neuron's median, and a value outside them is kept. Training pushes the thresholds apart while the model's next-token
predictions must stay close to the original. It is the code of the LessWrong post "Learning when a neuron fires".

On Qwen3-0.6B-Base, with all 28 MLP layers gated (held-out WikiText-2):

| | Values kept | KL (nats/token) | Loss change |
| --- | ---: | ---: | ---: |
| Fixed band, 5th to 95th percentile | 11.3% | 1.205 | +1.153 |
| **Learned band** | 9.8% | 0.303 | +0.242 |
| Top 300 neurons per token, others at their median | 9.8% | 0.635 | +0.590 |
| Top 300 neurons per token + trained map | 9.8% | 0.255 | +0.164 |

Intact loss is 3.066 nats per token over 24,023 positions. The numbers come from `experiments/open-start/results/heldout`.

## Reproduce the post

```
uv sync
uv run pytest                  # CPU, seconds, no downloads
bash scripts/reproduce.sh      # GPU, every 0.6B number and figure
```

[REPRODUCE.md](REPRODUCE.md) lists each step with its time and output. [post/README.md](post/README.md) maps every
number and figure of the post to the file it comes from.

## Where to look

| Folder | What |
| --- | --- |
| [experiments/open-start](experiments/open-start/README.md) | The learned band: recipe, held-out KL, benchmarks |
| [experiments/trained-map](experiments/trained-map/README.md) | The comparison arm: top-300 neurons plus a trained map (Shabalin and Piotrowski) |
| [experiments/attention-swap](experiments/attention-swap/README.md) | The learned band reading with the intact model's attention patterns |
| [experiments/qwen3-8b](experiments/qwen3-8b/README.md) | Qwen3-8B results, copied from the branch that made them |
| [post](post/README.md) | The post's tables (`numbers.md`) and figures |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Every earlier experiment, what it showed, and the `exp/*` tag with its code |
| [ISSUES.md](ISSUES.md) | Problems found in the refactor of 2026-12-28 |

## Scripts

Run from the repository root. Every GPU script takes a YAML config, and any setting can be overridden on the command
line: `--seed 3 --training.epochs 5`.

| Script | What it does |
| --- | --- |
| `scripts/poles.py` | The 5th, 50th and 95th percentile of every neuron |
| `scripts/prepare_text.py` | The IMDB and Python text files |
| `scripts/train_bands.py` | Learns the thresholds |
| `scripts/train_output_map.py` | Trains the comparison arm's map |
| `scripts/heldout.py` | KL, loss change and kept share on held-out text |
| `scripts/benchmarks.py` | Capability benchmarks of every arm on the same items |
| `scripts/attention_swap.py` | Generation benchmarks with borrowed attention patterns |
| `scripts/post_tables.py`, `scripts/post_figures.py` | The post's numbers and figures, from result files (CPU) |

HumanEval, HumanEval+ and MBPP+ run code that the model wrote. Use a throwaway machine.

## Library

```
src/ranges/
  config.py          run settings of every script
  model.py           loading, and hooks on what a layer's MLP writes
  corpus.py          token windows from text datasets
  batching.py        padded batches
  prepared_text.py   balanced IMDB and Python excerpts
  poles.py           percentiles of every neuron
  thresholds.py      threshold files
  gate.py            the trainable gate and its straight-through gradient
  training.py        schedules and the training loop of the gate
  ablation.py        the arms an evaluation compares: bands, and top-k with or without a trained map
  output_map.py      the trained map of the comparison arm
  map_training.py    its training loop
  metrics.py         KL, loss and kept share
  attention_swap.py  generation with another arm's attention patterns
  benchmarks/        capability benchmarks and paired statistics
  post.py            reading result files for the post
  artifacts.py       output paths and JSON files
```

Large outputs go to `runs/<run_id>/`, which is gitignored. Small results are committed next to their configs.
