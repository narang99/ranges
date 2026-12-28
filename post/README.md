# The numbers of the post

`scripts/post_tables.py` writes [numbers.md](numbers.md), and `scripts/post_figures.py` writes [figures/](figures).
Both read only result files. This table says where each part of the post comes from.

| Post section | What | Made by | Result files |
| --- | --- | --- | --- |
| Intro | Table of kept share, KL and loss change | `numbers.md`, Intro table | `experiments/open-start/results/heldout`, `experiments/qwen3-8b/results/heldout-*` |
| Results | 8B against 0.6B table, epoch-12 snapshot | `numbers.md`, Results | as above, plus `experiments/open-start/results/heldout-snapshots` |
| Results | Benchmark figure and its claims | `figures/benchmarks_solved.png`, `numbers.md` claims | `experiments/open-start/results/benchmarks`, `experiments/qwen3-8b/results/benchmarks*` |
| Borrowing the intact attention patterns | 8B swap figure | `figures/attention_swap_8b.png` | `experiments/qwen3-8b/results/attention-swap`, `experiments/qwen3-8b/results/benchmarks*` |
| Comparison with a trained map | Held-out table and benchmark figure | `numbers.md`, Comparison; `figures/trained_map.png` | `experiments/open-start/results/{heldout,benchmarks,benchmarks-top-k}` |
| Appendix | Full held-out tables, benchmark counts | `numbers.md` | as above |
| Appendix | How we arrived at the recipe: start bands, intervals, extra losses | not regenerated | [EXPERIMENTS.md](../EXPERIMENTS.md) and its `exp/*` tags |

## Display choices in the figures

- Intact is a thin green vertical line. Every other arm is a dot of the same size.
- The grey bar spans all markers of a row.
- The x axis is the share of items solved, so benchmarks of different sizes share one axis.
- Where two dots fall on one spot, the dot drawn later hides the other:
  - attention swap, 8B: on HumanEval+ the purple dot (72) covers most of the blue one (73).
  - benchmarks, 0.6B: on HellaSwag the blue dot (354) covers part of the orange one (344).
  - trained map: on HellaSwag the pink dot (342) hides the orange one (344) completely; on HumanEval+ the pink dot (11)
    hides most of the orange one (10); on WinoGrande the pink dot (562) covers most of the blue one (569). On ARC
    challenge, MATH-500 and CRUXEval neighbouring dots touch. The exact counts are in `numbers.md`.
- The 8B swap figure mixes baselines. Intact, p5/p95 and the learned band come from the benchmark runs, except the
  learned band on GSM8K: that count (195, flexible) is the swap run's own plain run, against 197 strict in the
  benchmark run. GSM8K uses the flexible score for every marker, because the swap run scored only that.
  The 0.6B swap run in `numbers.md` takes all its baselines from its own run.

## Not regenerated

- GoodFire's row of the intro table is quoted from their post.
- The appendix section on how the recipe was found reports older runs. Their code and outputs are at the `exp/*` tags
  named in EXPERIMENTS.md. They used earlier versions of this library.
