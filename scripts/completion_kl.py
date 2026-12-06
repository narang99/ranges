"""Per-token KL(intact || ablated) along each problem's prompt and intact completion. GPU.

    python scripts/completion_kl.py --config experiments/qwen3-small-generation/completion_kl.yaml

- Text per problem: the prompt, then the completion the intact model wrote (from `scripts/benchmarks.py` items).
- Both models read the same text (teacher forcing), so position p's KL compares their next-token distributions
  after the same prefix. Where the ablated model generates differently, this shows the token where it started.
- Writes `token_kl.json`: per problem the task_id, token strings, where the completion starts, and per arm the KL at
  every position (the KL at position p is for predicting token p + 1). Also the next-token loss at every position,
  intact and per arm.
- Writes `token_kl_summary.json`: per arm, mean KL per token and mean next-token loss (intact, ablated, change), over
  all positions and over completion positions only (the positions that predict a completion token).
"""

import json
import sys

import torch

from ranges.ablation import configured_ablations, position_kl
from ranges.batching import batches
from ranges.benchmarks.humaneval import load_problems
from ranges.config import CompletionKlConfig, load_run_config
from ranges.models import adapter_for


@torch.no_grad()
def main() -> None:
    cfg = load_run_config(CompletionKlConfig, sys.argv[1:])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    arms = configured_ablations(cfg, model)
    problems = load_problems(cfg.problems)
    completions = json.loads(cfg.completions.read_text())["intact"]["samples"]
    assert len(problems) == len(completions), "problems and completions must line up"

    prompt_ids = [tokenizer(p["prompt"], add_special_tokens=False)["input_ids"] for p in problems]
    rows = [ids + tokenizer(c, add_special_tokens=False)["input_ids"] for ids, c in zip(prompt_ids, completions)]
    kl = {name: [None] * len(rows) for name in arms}
    loss = {name: [None] * len(rows) for name in ["intact", *arms]}
    for batch in batches(rows, tokenizer.pad_token_id, cfg.batch_size, model.device):
        mask = batch.attention_mask.bool()
        intact = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits.float().log_softmax(-1)
        targets = batch.input_ids.roll(-1, dims=1)
        lengths = mask.sum(1).tolist()

        def store(where: dict, name: str, values: torch.Tensor) -> None:
            for row, part in zip(batch.index, values.cpu().split(lengths)):
                where[name][row] = [round(v, 5) for v in part.tolist()]

        def next_token_loss(log_probs: torch.Tensor) -> torch.Tensor:
            # the last position of each row has no next token; its loss is meaningless and dropped later
            return -log_probs.gather(-1, targets[..., None])[..., 0][mask]

        store(loss, "intact", next_token_loss(intact))
        for name, arm in arms.items():
            with arm.applied(model, adapter):
                ablated = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits.float().log_softmax(-1)
            store(kl, name, position_kl(intact[mask], ablated[mask]))
            store(loss, name, next_token_loss(ablated))
            del ablated
        print(f"[kl] rows {batch.index[0]}..{batch.index[-1]}", flush=True)

    out = [
        dict(
            task_id=p["task_id"],
            tokens=[tokenizer.decode([t]) for t in ids],
            completion_start=len(pids),
            kl={name: kl[name][i][:-1] for name in arms},
            loss={name: loss[name][i][:-1] for name in loss},
        )
        for i, (p, ids, pids) in enumerate(zip(problems, rows, prompt_ids))
    ]
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    (cfg.result_dir / "token_kl.json").write_text(json.dumps(out) + "\n")
    summary = {name: {span: span_summary(out, name, span) for span in ("all", "completion")} for name in arms}
    (cfg.result_dir / "token_kl_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, spans in summary.items():
        for span, m in spans.items():
            print(f"[{name}] {span} positions {m['positions']}: KL/token {m['kl_per_token']:.4f}, "
                  f"loss {m['loss_intact']:.4f} → {m['loss_ablated']:.4f} ({m['loss_change']:+.4f})")


def span_summary(rows: list[dict], arm: str, span: str) -> dict:
    """Means over positions. `completion`: positions from the last prompt token on, which predict completion tokens."""
    first = (lambda r: r["completion_start"] - 1) if span == "completion" else (lambda r: 0)
    kl = [v for r in rows for v in r["kl"][arm][first(r):]]
    intact = [v for r in rows for v in r["loss"]["intact"][first(r):]]
    ablated = [v for r in rows for v in r["loss"][arm][first(r):]]
    n = len(kl)
    return dict(positions=n, kl_per_token=sum(kl) / n, loss_intact=sum(intact) / n, loss_ablated=sum(ablated) / n,
                loss_change=(sum(ablated) - sum(intact)) / n)


if __name__ == "__main__":
    main()
