# ranges

Which activation values does a language model need?

This repository learns two thresholds per neuron on a frozen model. A value between them is replaced by the neuron's median. Training
pushes the thresholds apart while the model's next-token predictions must stay close to the original.

On Qwen3-0.6B-Base, with all 28 MLP layers gated and 9.8% of the values kept:

| | Kept | KL to intact | HumanEval | GSM8K | MMLU | ARC-Easy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact model | 100% | 0 | 45.7 | 51.6 | 49.3 | 64.7 |
| **Learned thresholds** | 9.8% | 0.304 | 26.1 | 14.5 | 41.0 | 63.5 |
| Fixed 5th and 95th percentiles | 11.3% | 1.204 | 10.9 | 0.0 | 35.0 | 57.0 |

Multiple choice mostly survives. Long answers in code and maths do not. The open problem is to fix those without keeping more values.

## Where to look

- [experiments/open-start](experiments/open-start/README.md): the recipe, its commands and its results.
- [EXPERIMENTS.md](EXPERIMENTS.md): every experiment so far, what it showed, and the tag that holds its code.
- [docs](docs): related work, validation ideas, and notes on what to optimise for reasoning.

## Run it

```
uv sync
uv run pytest
```

The tests run on a CPU in seconds, without downloads. Everything else needs a GPU. Run the scripts from the repository root:

| Script | What it does |
| --- | --- |
| `scripts/poles.py` | Measures the 5th, 50th and 95th percentile of every neuron |
| `scripts/prepare_text.py` | Builds the IMDB and Python text files |
| `scripts/train_bands.py` | Learns the thresholds |
| `scripts/heldout.py` | KL, loss and kept share on held-out text |
| `scripts/benchmarks.py` | HumanEval, GSM8K, MMLU, ARC, HellaSwag and WinoGrande |
| `scripts/generate.py` | Prints what a model writes for a prompt |

- All but `prepare_text.py` and `generate.py` take a YAML config. Any setting can be overridden: `--seed 3 --training.epochs 5`.
- HumanEval runs code that the model wrote. Use a throwaway machine.

## Layout

```
src/ranges/
  config.py          run settings
  model.py           loading, and hooks on the activations a layer writes
  corpus.py          token windows from text datasets
  batching.py        padded batches
  prepared_text.py   balanced IMDB and Python excerpts
  poles.py           percentiles of every neuron
  thresholds.py      threshold files
  gate.py            the trainable gate and its gradient
  training.py        schedules and the training loop
  ablation.py        what an evaluation compares: bands and top-k
  metrics.py         KL, loss and kept share
  benchmarks/        capability benchmarks and paired statistics
  generation.py      text from a model
  artifacts.py       paths under runs/, and their S3 copies
```

Large outputs go to `runs/<run_id>/`, which is gitignored. `ranges.env` names the S3 folder that mirrors it. A missing file raises an
error with the command that fetches it.
