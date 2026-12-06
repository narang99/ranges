"""Per-token KL(intact || ablated) along each problem's prompt and intact completion. GPU.

    python scripts/completion_kl.py --config experiments/qwen3-small-generation/completion_kl.yaml

- Text per problem: the prompt, then the completion the intact model wrote (from `scripts/benchmarks.py` items).
- Both models read the same text (teacher forcing), so position p's KL compares their next-token distributions
  after the same prefix. Where the ablated model generates differently, this shows the token where it started.
- Writes `token_kl.json`: per problem the task_id, token strings, where the completion starts, and per arm the KL at
  every position (the KL at position p is for predicting token p + 1).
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
    for batch in batches(rows, tokenizer.pad_token_id, cfg.batch_size, model.device):
        mask = batch.attention_mask.bool()
        intact = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits.float().log_softmax(-1)
        for name, arm in arms.items():
            with arm.applied(model, adapter):
                ablated = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits.float().log_softmax(-1)
            per_position = position_kl(intact[mask], ablated[mask]).cpu()
            lengths = mask.sum(1).tolist()
            for row, values in zip(batch.index, per_position.split(lengths)):
                kl[name][row] = [round(v, 5) for v in values.tolist()]
            del ablated
        print(f"[kl] rows {batch.index[0]}..{batch.index[-1]}", flush=True)

    out = [
        dict(
            task_id=p["task_id"],
            tokens=[tokenizer.decode([t]) for t in ids],
            completion_start=len(pids),
            kl={name: kl[name][i] for name in arms},
        )
        for i, (p, ids, pids) in enumerate(zip(problems, rows, prompt_ids))
    ]
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    (cfg.result_dir / "token_kl.json").write_text(json.dumps(out) + "\n")
    for name in arms:
        mean = sum(sum(r["kl"][name]) for r in out) / sum(len(r["kl"][name]) for r in out)
        print(f"[{name}] mean KL per token {mean:.4f}")


if __name__ == "__main__":
    main()
