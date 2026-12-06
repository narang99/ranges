# Band ablation on a small model: Qwen3-0.6B-Base on HumanEval

The 8B runs take hours per gate. This folder moves to Qwen3-0.6B-Base, gates **every** MLP layer (28 × 3,072 neurons), and asks where the ablated model breaks on code.

- Benchmark: the first 92 HumanEval problems. The model completes the function body greedily, and the problem's unit tests decide pass or fail.
- Ablation: at the input of each MLP down-projection, values inside a neuron's band are replaced by its calibration median.
- Arms:
  - `p5/p95`: the band is fixed at the calibration p5 to p95.
  - `two-tail`: learned `lo`/`hi` per neuron. This is the original learned-threshold gate, without the extra ranges.

## Setup

- Model: `Qwen/Qwen3-0.6B-Base` (no revision pinned yet). float32 on a Colab T4, which has no bfloat16.
- Calibration: the first 24,000 tokens of WikiText-2 train. Gives p5, p50 and p95 per neuron, plus a 0.5-point percentile grid. This is the one calibration for this model; see Artifacts.
- Two-tail training: same objective and schedule as the 8B `train_stable.yaml`.
  - Loss: KL(intact ‖ gated) + 2 × active share.
  - Optimizer: Adam at a constant 0.0003, 30 epochs, batch 8.
  - Data: 100,000 WikiText-2 train tokens after the calibration tokens.
  - Tails start at p5/p95.
- Held-out: 24,000 tokens of WikiText-2 validation.
- HumanEval problems: `humaneval_first92.jsonl` (task_id, entry_point, prompt, test).
  - `mac_intact_passed` is the intact result of an earlier local bf16 run on Apple MPS, for reference only.
  - Stop strings: `\ndef `, `\nclass `, `\nif __name__`, `\nprint(`, `\n#`, at most 512 new tokens.

## Results

### HumanEval pass rate, 92 problems

| Arm | Pass | Lost vs intact | Gained |
| --- | ---: | ---: | ---: |
| Intact | 42 (45.7%) | | |
| p5/p95 | 9 (9.8%) | 33 | 0 |
| Two-tail | pending | | |

### Per-token KL along prompt plus intact completion (teacher forced)

| Arm | Tokens | KL per token | Next-token loss, intact → ablated |
| --- | --- | ---: | ---: |
| p5/p95 | all (14,872) | 0.489 | 0.937 → 1.427 (+0.490) |
| p5/p95 | completion (4,418) | 0.345 | 0.222 → 0.603 (+0.381) |
| Two-tail | | pending | |

- p5/p95 on every layer is harsh. KL is spread over nearly every token, prompt included, rather than concentrated at a few break points. [Heatmap](qwen3-0.6b-humaneval/token_kl_p5-p95.png), [histogram](qwen3-0.6b-humaneval/token_kl_hist_p5-p95.png), [token view](qwen3-0.6b-humaneval/token_kl_p5-p95.html).
- Broken replies fail in three ways ([examples](qwen3-0.6b-humaneval/replies_p5-p95.md)):
  - a one-token logic flip: `in` became `not in`, and `.lower()` was dropped;
  - a plausible but wrong algorithm;
  - degenerate repetition.
- Generation is fast: 92 problems took 83 seconds batched on a T4, under one second per problem.

### Held-out WikiText-2

Pending: the p5/p95 and two-tail rows of `qwen3-0.6b-heldout/ablation.json`.

## Entry points

Run everything from the repository root. GPU steps run on Colab; plots and reports run locally without a GPU.

| Step | Command | Writes |
| --- | --- | --- |
| Calibrate (GPU) | `python scripts/poles.py --config experiments/qwen3-small-generation/poles.yaml` | `runs/qwen3-0.6b-poles/` |
| Train two-tail (GPU) | `python scripts/train_bands.py --config experiments/qwen3-small-generation/train_two_tail.yaml` | `runs/qwen3-0.6b-two-tail-seed0/` |
| Held-out KL and loss (GPU) | `python scripts/ablation.py --config experiments/qwen3-small-generation/heldout_eval.yaml` | `qwen3-0.6b-heldout/ablation.json` |
| HumanEval, all arms (GPU) | `python scripts/benchmarks.py --config experiments/qwen3-small-generation/humaneval.yaml` | `qwen3-0.6b-humaneval/benchmarks.json`, `humaneval_items.json` (every reply, per arm) |
| Per-token KL (GPU) | `python scripts/completion_kl.py --config experiments/qwen3-small-generation/completion_kl.yaml` | `qwen3-0.6b-humaneval/token_kl.json`, `token_kl_summary.json` |
| Heatmap, histogram, token view | `uv run --with matplotlib python experiments/qwen3-small-generation/plot_token_kl.py --run experiments/qwen3-small-generation/qwen3-0.6b-humaneval --arm p5/p95` | `token_kl_<arm>.png`, `token_kl_hist_<arm>.png`, `token_kl_<arm>.html` |
| Replies report | `uv run python experiments/qwen3-small-generation/replies_markdown.py --run experiments/qwen3-small-generation/qwen3-0.6b-humaneval --arm p5/p95` | `replies_<arm>.md` |

Poking at the model by hand: `uv run python scripts/generate.py --model Qwen/Qwen3-0.6B-Base --prompt "def fib(n):"`. It runs on the Mac (MPS); see `ranges.generation`.

Local-only scripts from the first look, superseded by `scripts/benchmarks.py`:
- `humaneval.py`: one problem, base or chat, with full output.
- `humaneval_all.py`: all problems, sequentially, on the Mac.

## Code

- `src/ranges/benchmarks/humaneval.py`: the HumanEval benchmark. It handles loading, greedy completion through the shared GSM8K decoder, and running the tests in a subprocess.
- `scripts/completion_kl.py`: teacher-forced KL and next-token loss at every token, per arm.
- `src/ranges/ablation.py`: the gate itself (`replaced_mask`, `MeanAblation`) and `position_kl`.
- `src/ranges/artifacts.py`: fixed paths of canonical results, which raise with an S3 fetch command when missing.
- `src/ranges/generation.py`: single-prompt generation, base or chat.

## Artifacts

Each is gitignored locally and stored at `s3://narang99-private/ranges/runs/<run_id>/`. The prefix is in `ranges.env`.

- `qwen3-0.6b-poles`: `thresholds.safetensors` (p5, p50, p95) and `percentiles.safetensors` (the grid). In code: `ranges.artifacts.qwen3_0_6b_poles()`.
- `qwen3-0.6b-two-tail-seed0`: pending.

Fetch: `aws s3 sync s3://narang99-private/ranges/runs/<run_id>/ runs/<run_id>/`.

## Caveats

- The completion KL re-tokenizes the intact completion text. Near the prompt/completion boundary, the tokens can differ slightly from the ones the model generated.
- The standard HumanEval stop strings cut off helper functions written below the target function, which costs a few problems.
- One seed per arm so far.
