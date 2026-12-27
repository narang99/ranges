"""How each layer-17 head's pattern differs between the intact and the gated model, on the 132 GSM8K texts.

    python experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/patterns.py \
        --config experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/config.yaml

- Both models read the same text: the 5-shot prompt, the question, and the intact model's correct answer.
  Each model's own patterns, nothing patched.
- Queries: every token from the question's first token to the end (question and answer, never the 5 examples).
- Per head and query, for each model: entropy, mass on the first token (the sink), on the previous token, on the
  query itself, on tokens holding a digit, on the 5 examples, on the question and on the answer so far,
  and the mean query-key distance (sum over keys of weight x (query - key)).
  Between models: Jensen-Shannon divergence (nats) of the two patterns.
- Means over the question queries and over the answer queries, per problem, go to `pattern_stats.json`.
- Layer-17 patterns over question tokens only (queries and keys in the question), both models, fp16, go to
  `runs/attention-layer-noising/l17-heads/question_patterns.npz` for the heatmaps.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run  # noqa: E402  (the noising runner: model, gate and problems)

LAYER = 17
TINY = 1e-12


def entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * p.clamp_min(TINY).log()).sum(-1)


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    m = (p + q) / 2
    kl = lambda a: (a * (a.clamp_min(TINY).log() - m.clamp_min(TINY).log())).sum(-1)  # noqa: E731
    return (kl(p) + kl(q)) / 2


def per_query(pattern: torch.Tensor, first_query: int, answer: int, digits: torch.Tensor) -> dict[str, torch.Tensor]:
    """`pattern` (head, query, key) for queries first_query..end. Each value is (head, query)."""
    heads, queries, keys = pattern.shape
    query_pos = torch.arange(first_query, first_query + queries, device=pattern.device)
    key_pos = torch.arange(keys, device=pattern.device)
    distance = (query_pos[:, None] - key_pos[None, :]).clamp_min(0).float()
    offset_mass = lambda k: pattern.gather(-1, (query_pos - k).clamp_min(0).expand(heads, -1)[..., None])[..., 0]  # noqa: E731
    return dict(
        entropy=entropy(pattern),
        sink=pattern[..., 0],
        previous=offset_mass(1),
        self=offset_mass(0),
        digits=(pattern * digits[None, None, :keys]).sum(-1),
        examples=pattern[..., 1:first_query].sum(-1),
        question=pattern[..., first_query:answer].sum(-1),
        answer=pattern[..., answer:].sum(-1),
        distance=(pattern * distance[None]).sum(-1),
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = run.NoisingConfig(**yaml.safe_load(args.config.read_text()))
    runner = run.Runner(cfg)
    tokenizer = runner.tokenizer
    out_dir = cfg.out_dir / cfg.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    stats, saved = {}, {}
    with runner.patterns.installed():
        for row in run.problems(runner):
            ids = torch.tensor([row["ids"]], device="cuda")
            first, answer = row["question"], row["answer"]
            patterns = {}
            for name, gate in [("intact", False), ("gated", True)]:
                with runner.patterns.record(layers={LAYER}) as recorded:
                    runner.step(gate, ids, None)
                patterns[name] = recorded[LAYER][0, :, first:].float()  # (head, query, key)
            pieces = tokenizer.convert_ids_to_tokens(row["ids"])
            digits = torch.tensor([any(c.isdigit() for c in p) for p in pieces], device="cuda", dtype=torch.float32)
            region = {"question": slice(0, answer - first), "answer": slice(answer - first, None)}
            entry = {}
            for name, pattern in patterns.items():
                values = per_query(pattern, first, answer, digits)
                entry[name] = {part: {k: v[:, where].mean(-1).tolist() for k, v in values.items()} for part, where in region.items()}
            js = js_divergence(patterns["intact"], patterns["gated"])
            entry["js"] = {part: js[:, where].mean(-1).tolist() for part, where in region.items()}
            stats[row["name"]] = entry
            q = answer - first
            saved[row["name"]] = dict(
                intact=patterns["intact"][:, :q, first:answer].half().cpu().numpy(),
                gated=patterns["gated"][:, :q, first:answer].half().cpu().numpy(),
                sink_intact=patterns["intact"][:, :q, 0].half().cpu().numpy(),
                sink_gated=patterns["gated"][:, :q, 0].half().cpu().numpy(),
                tokens=np.array(pieces[first:answer]),
            )
            print(f"[patterns] {row['name']} queries {pattern.shape[1]} js {[round(x, 3) for x in entry['js']['answer']]}", flush=True)
    (out_dir / "pattern_stats.json").write_text(json.dumps(stats) + "\n")
    np.savez_compressed(out_dir / "question_patterns.npz", **{f"{name}/{k}": v for name, d in saved.items() for k, v in d.items()})
    print(f"[final] patterns {len(stats)} problems", flush=True)


if __name__ == "__main__":
    main()
