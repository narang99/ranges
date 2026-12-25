"""Swap attention patterns between the intact and the gated model. Is the damage in where heads look, or in what they move?

    python experiments/qwen3-sentiment-direction/attention_swap.py --mode fixed
    python experiments/qwen3-sentiment-direction/attention_swap.py --mode generate --kind gsm --arm gated_intact_patterns

- Four arms: the gate on or off, with the patterns of the intact or of the gated model.
  - `intact` and `gated` use their own patterns.
  - `gated_intact_patterns`: gate on, but every head looks where the intact model looks on the same text.
  - `intact_gated_patterns`: gate off, but every head looks where the gated model looks. The damage of patterns alone.
- A swap replaces the softmax weights of all heads and layers. Values still come from the running model.
- `fixed`: both read the prompt and the intact model's correct answer. Reports output KL against intact.
- `generate`: greedy answers to the questions the intact model solves. At every step the donor model reads the same text
  as the running model, so the patterns always belong to what has been written so far.
"""

import argparse
import json
from contextlib import contextmanager, nullcontext

import attention_patterns as ap
import numpy as np
import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3
import yaml
from transformers import DynamicCache

from ranges.ablation import MeanAblation, load_poles, position_kl
from ranges.benchmarks import gsm8k, humaneval
from ranges.config import Qwen3Model
from ranges.models import adapter_for

OUT = ap.HERE / "qwen3-0.6b-attention-swap"
ARMS = {  # name: (gate on, donor of the patterns)
    "intact": (False, None),
    "gated": (True, None),
    "gated_intact_patterns": (True, "intact"),
    "intact_gated_patterns": (False, "gated"),
}


class PatternSwap:
    """Records every layer's attention weights, or replaces them with recorded ones."""

    def __init__(self):
        self.recorded: dict[int, torch.Tensor] | None = None
        self.forced: dict[int, torch.Tensor] | None = None
        original = qwen3.eager_attention_forward

        def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            if self.forced is not None:
                weights = self.forced[module.layer_idx]
                output = weights @ qwen3.repeat_kv(value, module.num_key_value_groups)
                return output.transpose(1, 2).contiguous(), weights
            output, weights = original(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
            if self.recorded is not None:
                self.recorded[module.layer_idx] = weights
            return output, weights

        qwen3.eager_attention_forward = attention

    @contextmanager
    def record(self):
        self.recorded = {}
        try:
            yield self.recorded
        finally:
            self.recorded = None

    @contextmanager
    def force(self, weights: dict[int, torch.Tensor]):
        self.forced = weights
        try:
            yield
        finally:
            self.forced = None


class Runner:
    def __init__(self):
        config = yaml.safe_load((ap.HERE / "benchmarks_open.yaml").read_text())
        self.adapter = adapter_for(Qwen3Model(**config["model"]))
        self.model, self.tokenizer = self.adapter.load("cuda")
        self.model.set_attn_implementation("eager")
        layers = list(range(self.model.config.num_hidden_layers))
        self.gate = MeanAblation(load_poles(ap.THRESHOLDS, "lo", "hi", "cuda", "replacement"), layers)
        self.swap = PatternSwap()

    def gated(self, on: bool):
        return self.gate.applied(self.model, self.adapter) if on else nullcontext()

    def forward(self, gate: bool, **inputs) -> torch.Tensor:
        with self.gated(gate):
            return self.model(**inputs).logits.float()


@torch.no_grad()
def fixed(run: Runner) -> None:
    rows, checked = [], set()
    texts = ap.benchmark_examples(run.tokenizer) + [r for r in ap.general_examples(run.tokenizer) if r["group"].endswith("_short")]
    for row in texts:
        question_end = row["answer"] if len(row["ids"]) > row["answer"] else row["question"] + 1
        inputs = dict(input_ids=torch.tensor(row["ids"], device="cuda")[None], use_cache=False, logits_to_keep=len(row["ids"]) - question_end + 1)
        with run.swap.record() as intact_patterns:
            intact = run.forward(False, **inputs)[0, :-1].log_softmax(-1)
        with run.swap.record() as gated_patterns:
            gated = run.forward(True, **inputs)[0, :-1].log_softmax(-1)
        with run.swap.force(intact_patterns):
            gated_swapped = run.forward(True, **inputs)[0, :-1].log_softmax(-1)
        with run.swap.force(gated_patterns):
            intact_swapped = run.forward(False, **inputs)[0, :-1].log_softmax(-1)
            if row["group"] not in checked:  # forcing a model's own patterns must change nothing
                checked.add(row["group"])
                same = run.forward(True, **inputs)[0, :-1].log_softmax(-1)
                assert float(position_kl(gated, same).mean()) < 1e-6
        result = dict(name=row["name"], group=row["group"])
        for name, output in [("gated", gated), ("gated_intact_patterns", gated_swapped), ("intact_gated_patterns", intact_swapped)]:
            result[name] = dict(kl=float(position_kl(intact, output).mean()), agree=float((intact.argmax(-1) == output.argmax(-1)).float().mean()))
        rows.append(result)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fixed_text.json").write_text(json.dumps(rows) + "\n")
    for group in dict.fromkeys(r["group"] for r in rows):
        mine = [r for r in rows if r["group"] == group]
        print(f"[fixed] {group} n={len(mine)}", {a: {m: round(float(np.mean([r[a][m] for r in mine])), 4) for m in ("kl", "agree")} for a in list(ARMS)[1:]}, flush=True)


@torch.no_grad()
def generate_batch(run: Runner, prompts: list[list[int]], arm: str, max_new: int, stops: list[str]) -> list[str]:
    gate, donor = ARMS[arm]
    width, pad = max(map(len, prompts)), run.tokenizer.pad_token_id
    ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device="cuda")
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device="cuda")
    own, donors = DynamicCache(), DynamicCache()
    ends = torch.tensor(gsm8k.end_token_ids(run.tokenizer), device="cuda")
    stop = gsm8k.StopOnStrings(run.tokenizer, width, stops)
    done = torch.zeros(len(prompts), dtype=torch.bool, device="cuda")
    new, positions = ids, (mask.cumsum(-1) - 1).clamp_min(0)
    for _ in range(max_new):
        inputs = dict(input_ids=new, attention_mask=mask, position_ids=positions, use_cache=True, logits_to_keep=1)
        if donor:
            with run.swap.record() as patterns:
                run.forward(donor == "gated", past_key_values=donors, **inputs)
        with run.swap.force(patterns) if donor else nullcontext():
            logits = run.forward(gate, past_key_values=own, **inputs)[:, -1]
        new = torch.where(done, pad, logits.argmax(-1))[:, None]
        ids, mask = torch.cat([ids, new], 1), torch.cat([mask, torch.ones_like(new)], 1)
        positions = positions[:, -1:] + 1
        done |= torch.isin(new[:, 0], ends) | stop(ids, None)
        if done.all():
            break
    replies = [[t for t in row if t not in ends.tolist()] for row in ids[:, width:].tolist()]
    return [gsm8k.cut_at_stop(run.tokenizer.decode(r), stops) for r in replies]


def generate(run: Runner, kind: str, arm: str, batch_size: int) -> None:
    rows = [r for r in ap.benchmark_examples(run.tokenizer) if r["group"].startswith(kind)]
    rows.sort(key=lambda r: -r["answer"])
    if kind == "gsm":
        saved = json.loads((ap.HERE / "qwen3-0.6b-open-benchmarks/gsm8k_items.json").read_text())["intact"]["samples"]
        targets = {f"gsm-{i:03d}": gsm8k.strict_answer(s) for i, s in enumerate(saved)}  # intact is right on all of these
        score = lambda name, reply: gsm8k.strict_answer(reply) == targets[name]
        max_new, stops = 256, gsm8k.STOP_STRINGS
    else:
        problems = {p["task_id"].replace("/", "-"): p for p in humaneval.load_problems(ap.CODE_PROBLEMS)}
        score = lambda name, reply: humaneval.passes(humaneval.program(problems[name], reply), 10.0)
        max_new, stops = 512, humaneval.STOP_STRINGS
    out = []
    for start in range(0, len(rows), batch_size):
        part = rows[start : start + batch_size]
        replies = generate_batch(run, [r["ids"][: r["answer"]] for r in part], arm, max_new, stops)
        out += [dict(name=r["name"], group=r["group"], right=score(r["name"], reply), reply=reply) for r, reply in zip(part, replies)]
        print(f"[{kind} {arm}] {len(out)}/{len(rows)} right {sum(o['right'] for o in out)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{kind}_{arm}.json").write_text(json.dumps(out) + "\n")
    print(f"[final] {kind} {arm}", {g: f"{sum(o['right'] for o in out if o['group'] == g)}/{sum(o['group'] == g for o in out)}" for g in (f"{kind}_lost", f"{kind}_kept")}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fixed", "generate"], required=True)
    parser.add_argument("--kind", choices=["gsm", "code"])
    parser.add_argument("--arm", choices=list(ARMS))
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    run = Runner()
    fixed(run) if args.mode == "fixed" else generate(run, args.kind, args.arm, args.batch_size)


if __name__ == "__main__":
    main()
