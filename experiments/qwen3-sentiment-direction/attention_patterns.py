"""How the learned MLP gate changes attention patterns, on questions it loses, questions it keeps, and general text.

    python experiments/qwen3-sentiment-direction/attention_patterns.py [--limit N]

- Both models read the same text. For a question: the benchmark prompt, then the correct answer the intact model wrote.
- `lost`: intact right, gated wrong. `kept`: both right. Labels come from the saved benchmark runs.
- General text: WikiText validation and held-out Python, each at two positions, to match the short code prompts
  (queries 60-260) and the long GSM8K prompts, which hold five solved examples (queries 700-900).
- Attention KL: KL(intact || gated) of one head's pattern at one query token, in nats.
- Only query tokens in the question and answer are kept, never the five solved examples.
- Writes one `.npz` per text to `runs/qwen3-0.6b-attention-patterns/`:
  - `kl` (layer, head, query), and `mass_intact` / `mass_gated` (layer, head, query, key region).
  - Key regions: first token, earlier examples, question, answer.
  - `kl_logits`, `agree` (same top next token), `intact_top_is_next`: per query.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import load_dataset
from transformers import PreTrainedModel

from ranges.ablation import MeanAblation, load_poles, position_kl
from ranges.benchmarks.gsm8k import few_shot_prefix
from ranges.benchmarks.humaneval import load_problems
from ranges.benchmarks.multiple_choice import subsample
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path("experiments/qwen3-sentiment-direction")
OUT = Path("runs/qwen3-0.6b-attention-patterns")
GATE = "open two-threshold"
THRESHOLDS = Path("runs/qwen3-0.6b-mlp-open-w4-seed0/thresholds.safetensors")
CODE_PROBLEMS = Path("experiments/qwen3-small-generation/humaneval_first92.jsonl")
PYTHON_TEXT = Path("runs/qwen3-0.6b-code-text/python_valid.jsonl")
GENERAL_TEXTS = 40


def example(name: str, group: str, parts: list[list[int]]) -> dict:
    """`parts`: token ids of [earlier examples, question, answer]. Queries run from the question's start."""
    shots, question, answer = parts
    return dict(name=name, group=group, ids=shots + question + answer, question=len(shots), answer=len(shots) + len(question))


def benchmark_examples(tokenizer) -> list[dict]:
    encode = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]
    rows = []

    def add(kind: str, index: int, name: str, shots: list[int], question: list[int], items: dict) -> None:
        metric = {"gsm": "strict", "code": "pass"}[kind]
        if items["intact"]["metrics"][metric][index]:
            outcome = "kept" if items[GATE]["metrics"][metric][index] else "lost"
            rows.append(example(name, f"{kind}_{outcome}", [shots, question, encode(items["intact"]["samples"][index])]))

    results = HERE / "qwen3-0.6b-open-benchmarks"
    code = json.loads((results / "humaneval_items.json").read_text())
    for i, problem in enumerate(load_problems(CODE_PROBLEMS)):
        add("code", i, problem["task_id"].replace("/", "-"), [], encode(problem["prompt"]), code)

    config = yaml.safe_load((HERE / "benchmarks_open.yaml").read_text())
    gsm = next(b for b in config["benchmarks"] if b["kind"] == "gsm8k")
    seed = gsm.get("seed", 0)
    math = json.loads((results / "gsm8k_items.json").read_text())
    train = list(load_dataset("openai/gsm8k", "main", split="train"))
    test = subsample(list(load_dataset("openai/gsm8k", "main", split="test")), gsm["n_items"], seed)
    prefix = few_shot_prefix(train, gsm["shots"], seed)
    for i, row in enumerate(test):
        full = encode(f"{prefix}Question: {row['question']}\nAnswer:")
        shots = encode(prefix)
        # The prefix ends in a blank line, which the tokenizer never joins to "Question".
        assert full[: len(shots)] == shots
        add("gsm", i, f"gsm-{i:03d}", shots, full[len(shots) :], math)
    return rows


def general_examples(tokenizer) -> list[dict]:
    wiki = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"])
    python = [json.loads(line)["text"] for line in PYTHON_TEXT.read_text().splitlines()]
    wiki_ids = tokenizer(wiki, add_special_tokens=False)["input_ids"]
    rows = []
    for size, first in [(260, 60), (900, 700)]:
        where = "short" if size == 260 else "long"
        step = len(wiki_ids) // GENERAL_TEXTS
        windows = {"wiki": [wiki_ids[k * step : k * step + size] for k in range(GENERAL_TEXTS)], "python": []}
        for text in python:
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if len(ids) >= size and len(windows["python"]) < GENERAL_TEXTS:
                windows["python"].append(ids[:size])
        for source, texts in windows.items():
            rows += [example(f"{source}-{where}-{i:02d}", f"{source}_{where}", [ids[:first], ids[first:], []]) for i, ids in enumerate(texts)]
    return rows


class Patterns:
    """Keeps every layer's attention weights for the query tokens of one forward pass, in half the memory."""

    def __init__(self, model: PreTrainedModel):
        self.model = model
        self.first_query = 0
        self.layers: list[torch.Tensor] = []

    def hook(self, _module, _args, output):
        self.layers.append(output[1][0, :, self.first_query :].clone())

    def run(self, ids: torch.Tensor, first_query: int):
        self.first_query, self.layers = first_query, []
        with hooks([layer.self_attn.register_forward_hook(self.hook) for layer in self.model.model.layers]):
            logits = self.model(input_ids=ids[None], use_cache=False, logits_to_keep=len(ids) - first_query).logits[0]
        return self.layers, logits.float().log_softmax(-1)


def pattern_kl(intact: torch.Tensor, gated: torch.Tensor) -> torch.Tensor:
    """(head, query). Future keys are zero in both patterns and add nothing."""
    tiny = 1e-20
    return (intact * (intact.clamp_min(tiny).log() - gated.clamp_min(tiny).log())).sum(-1)


def region_mass(pattern: torch.Tensor, row: dict) -> torch.Tensor:
    """(head, query, region): first token, rest of the earlier examples, question, answer."""
    shots_end, answer = max(row["question"], 1), row["answer"]
    return torch.stack([pattern[..., a:b].sum(-1) for a, b in [(0, 1), (1, shots_end), (shots_end, answer), (answer, None)]], -1)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="texts per group, for a quick check")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    config = yaml.safe_load((HERE / "benchmarks_open.yaml").read_text())
    adapter = adapter_for(Qwen3Model(**config["model"]))
    model, tokenizer = adapter.load(args.device)
    model.set_attn_implementation("eager")  # the only implementation that returns its weights
    gate = MeanAblation(load_poles(THRESHOLDS, "lo", "hi", args.device, "replacement"), list(range(model.config.num_hidden_layers)))
    patterns = Patterns(model)
    OUT.mkdir(parents=True, exist_ok=True)
    seen: dict[str, int] = {}
    for row in benchmark_examples(tokenizer) + general_examples(tokenizer):
        seen[row["group"]] = seen.get(row["group"], 0) + 1
        path = OUT / f"{row['name']}.npz"
        if (args.limit and seen[row["group"]] > args.limit) or path.exists():
            continue
        ids = torch.tensor(row["ids"], device=args.device)
        first = row["question"]
        intact, intact_logits = patterns.run(ids, first)
        with gate.applied(model, adapter):
            gated, gated_logits = patterns.run(ids, first)
        kl = torch.stack([pattern_kl(a, b) for a, b in zip(intact, gated)])
        top = intact_logits.argmax(-1)
        next_ids = torch.cat([ids[first + 1 :], ids.new_tensor([-1])])
        np.savez_compressed(
            path, group=row["group"], ids=row["ids"], question=first, answer=row["answer"],
            kl=kl.cpu().numpy().astype(np.float16),
            mass_intact=torch.stack([region_mass(a, row) for a in intact]).cpu().numpy().astype(np.float16),
            mass_gated=torch.stack([region_mass(a, row) for a in gated]).cpu().numpy().astype(np.float16),
            kl_logits=position_kl(intact_logits, gated_logits).cpu().numpy(),
            agree=(top == gated_logits.argmax(-1)).cpu().numpy(),
            intact_top_is_next=(top == next_ids).cpu().numpy(), gated_top=gated_logits.argmax(-1).cpu().numpy(),
        )
        print(f"[{row['group']}] {row['name']} tokens {len(ids)} attention KL {kl.mean():.4f}", flush=True)
        del intact, gated
        if args.device == "mps":
            torch.mps.empty_cache()
    print("done", seen)


if __name__ == "__main__":
    main()
