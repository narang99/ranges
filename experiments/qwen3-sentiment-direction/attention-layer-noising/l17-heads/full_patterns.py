"""Layer-17 patterns of both models over question and reply, with the 5 worked examples collapsed, for a viewer.

    python experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/full_patterns.py \
        --config experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/config.yaml --reply intact
    ... --reply l17

- Problems whose question is at most `--max-question` tokens (72 by default).
- `--reply intact`: the text is the prompt plus the intact model's saved correct reply (as in the teacher pass).
- `--reply l17`: the prompt plus the reply the `L17` arm of the main run wrote (`main/generate.jsonl`). Only
  problems that arm got wrong. The reply string is re-tokenized, so its tokens can differ slightly from the ones generated.
  In the L17 arm, layer 17 used the gated pattern, so `gated` here is what that arm attended with.
- Both models read the same text. Each model's own pattern; nothing patched.
- `intact` reply: one forward over the whole text, like the teacher pass, `question_patterns.npz` and `pattern_stats.json`.
- `l17` reply: the prompt alone, then one reply token at a time with the cache, like generation. The gated model's
  pattern on the question then differs from the one-pass files on some problems: its hard thresholds turn
  length-dependent float rounding (~1e-5) into different gate decisions (see the README).
- Queries: every question and reply token. Key columns, in order:
  the first token, then one column per worked example (the sum of its weights), then every question and reply token.
- `--full-keys`: instead, one file per problem, `full_keys/<name>.<reply>.npz`, with every key column kept
  (keys `intact`, `gated` (head, query, key), `tokens` from the first prompt token, `query_start`, `n_question`,
  `n_prompt_prefix` = tokens before the question). Rows are checked to sum to 1.
- `--full-keys --all-rows`: the same in `full_rows/`, with query rows for every token, examples included (`query_start` 0).
- Otherwise saved as float16 in `runs/attention-layer-noising/l17-heads/full_patterns_<reply>_reply.npz` with keys
  `<name>/intact` and `<name>/gated` (head, query, column), `<name>/tokens` (question + reply tokens),
  `<name>/n_question`, and `layout` (names of the leading columns).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run  # noqa: E402  (the noising runner: model, gate and problems)

LAYER = 17
LEADING = ["first_token"] + [f"example_{i}" for i in range(1, 6)]


def example_starts(pieces: list[str], question_start: int) -> list[int]:
    """Positions of the `Question` token that opens each worked example."""
    starts = [i for i, p in enumerate(pieces[:question_start]) if p == "Question"]
    assert len(starts) == 5 and starts[0] == 0, f"expected 5 worked examples, found starts {starts}"
    return starts


def collapse(pattern: torch.Tensor, starts: list[int], question_start: int) -> torch.Tensor:
    """(head, query, key) -> (head, query, 6 + keys from the question on)."""
    bounds = starts[1:] + [question_start]
    columns = [pattern[..., :1]] + [pattern[..., max(a, 1) : b].sum(-1, keepdim=True) for a, b in zip(starts, bounds)]
    return torch.cat(columns + [pattern[..., question_start:]], -1)


def one_pass_pattern(runner, gate: bool, ids: list[int]) -> torch.Tensor:
    """(head, query, key) from one forward over the whole text, as in the teacher pass."""
    with runner.patterns.record(layers={LAYER}) as recorded:
        runner.step(gate, torch.tensor([ids], device="cuda"), None)
    return recorded[LAYER][0].float()


def stepwise_pattern(runner, gate: bool, ids: list[int], prompt_length: int) -> torch.Tensor:
    """(head, query, key) computed the way generation computed it: the prompt alone, then one reply token at a time.

    The gate's hard thresholds make the gated model's state depend on float rounding, which depends on the
    sequence length of a pass. Only this order reproduces what the donor gave the L17 arm while it wrote the reply.
    """
    cache = DynamicCache()
    with runner.patterns.record(layers={LAYER}) as recorded:
        runner.step(gate, torch.tensor([ids[:prompt_length]], device="cuda"), cache)
    rows = [recorded[LAYER][0].float()]
    for position in range(prompt_length, len(ids)):
        with runner.patterns.record(layers={LAYER}) as recorded:
            runner.step(gate, torch.tensor([[ids[position]]], device="cuda"), cache)
        rows.append(recorded[LAYER][0].float())
    full = torch.zeros(rows[0].shape[0], len(ids), len(ids), device="cuda")
    full[:, :prompt_length, :prompt_length] = rows[0]
    for offset, row in enumerate(rows[1:]):
        query = prompt_length + offset
        full[:, query, : query + 1] = row[:, 0]
    return full


def save_full_keys(path: Path, patterns: dict[str, np.ndarray], pieces: list[str], query_start: int, first: int, answer: int) -> None:
    """Lossless (head, query, key) float16 patterns; queries from `query_start` on, keys from the first token."""
    for model, pattern in patterns.items():
        sums = pattern.astype(np.float32).sum(-1)
        assert np.abs(sums - 1).max() < 2e-3, f"{path.name} {model}: rows sum to {sums.min()}..{sums.max()}"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, intact=patterns["intact"], gated=patterns["gated"], tokens=np.array(pieces),
                        query_start=np.array(query_start), n_question=np.array(answer - first), n_prompt_prefix=np.array(first))


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reply", choices=["intact", "l17"], required=True)
    parser.add_argument("--max-question", type=int, default=72)
    parser.add_argument("--full-keys", action="store_true", help="one lossless file per problem, every key column kept")
    parser.add_argument("--names", nargs="+", help="only these problems")
    parser.add_argument("--all-rows", action="store_true", help="with --full-keys: query rows for every token from the first")
    args = parser.parse_args()
    cfg = run.NoisingConfig(**yaml.safe_load(args.config.read_text()))
    runner = run.Runner(cfg)
    tokenizer = runner.tokenizer
    l17_replies = {}
    if args.reply == "l17":
        for line in (cfg.out_dir / "main" / "generate.jsonl").read_text().splitlines():
            record = json.loads(line)
            if record["arm"] == "L17" and not record["right"]:
                l17_replies[record["name"]] = record["reply"]
    saved = {"layout": np.array(LEADING)}
    count = 0
    with runner.patterns.installed():
        for row in run.problems(runner):
            first, answer = row["question"], row["answer"]
            if answer - first > args.max_question or (args.names and row["name"] not in args.names):
                continue
            if args.reply == "l17":
                if row["name"] not in l17_replies:
                    continue
                ids = row["ids"][:answer] + tokenizer(l17_replies[row["name"]], add_special_tokens=False)["input_ids"]
            else:
                ids = row["ids"]
            pieces = tokenizer.convert_ids_to_tokens(ids)
            starts = example_starts(pieces, first)
            full = {}
            query_start = 0 if args.all_rows else first
            for model, gate in [("intact", False), ("gated", True)]:
                if args.reply == "l17":
                    pattern = stepwise_pattern(runner, gate, ids, answer)
                else:
                    pattern = one_pass_pattern(runner, gate, ids)
                full[model] = pattern[:, query_start:].half().cpu().numpy()
                if not args.full_keys:
                    saved[f"{row['name']}/{model}"] = collapse(pattern[:, first:], starts, first).half().cpu().numpy()
                del pattern
            if args.full_keys:
                folder = cfg.out_dir / cfg.tag / ("full_rows" if args.all_rows else "full_keys")
                save_full_keys(folder / f"{row['name']}.{args.reply}.npz", full, pieces, query_start, first, answer)
                saved = {"layout": saved["layout"]}  # nothing else is kept in memory in this mode
            saved[f"{row['name']}/tokens"] = np.array(pieces[first:])
            saved[f"{row['name']}/n_question"] = np.array(answer - first)
            count += 1
            print(f"[full] {row['name']} question {answer - first} reply {len(ids) - answer}", flush=True)
    if args.full_keys:
        print(f"[final] {count} problems -> {cfg.out_dir / cfg.tag / ('full_rows' if args.all_rows else 'full_keys')}", flush=True)
        return
    path = cfg.out_dir / cfg.tag / f"full_patterns_{args.reply}_reply.npz"
    np.savez_compressed(path, **saved)
    print(f"[final] {count} problems -> {path}", flush=True)


if __name__ == "__main__":
    main()
