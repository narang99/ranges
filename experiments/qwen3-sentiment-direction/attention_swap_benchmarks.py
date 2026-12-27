"""Benchmarks with the attention patterns of another arm: is the gate's damage in where heads look, or in what they move?

    python experiments/qwen3-sentiment-direction/attention_swap_benchmarks.py \\
        --config experiments/qwen3-sentiment-direction/benchmarks_qwen3_8b_hard_math.yaml --arm gated_intact_patterns

- Same question and arms as `attention_swap.py` (0.6B), on whole benchmarks instead of items chosen by their result.
  Choosing items the gate had lost would favour any rerun, because some of those losses are noise.
- `gated_intact_patterns`: gate on, but every head looks where the intact model looks on the same text.
  `intact_gated_patterns`: gate off, but every head looks where the gated model looks.
- `gated_intact_prompt_patterns` swaps only while the prompt is read, `gated_intact_answer_patterns` only afterwards.
  The first answer token comes from the last prompt position, so it belongs to the prompt phase.
  If the prompt swap alone recovers most of the gain, the damage is done while reading the question, even when the first
  visible mistake comes later.
- The donor and the running model are two halves of one batch that read the same text, so both sit at the same layer at
  the same time. Each layer computes the donor half's softmax weights and uses them for both halves. Nothing is stored,
  which matters on 8B: all layers' weights for one 1,400-token prompt batch would take hundreds of GB.
- Values, MLPs and the residual stream stay each half's own. Only the running half's next token is used.
- The swap is an upper bound on what better patterns could recover: the intact patterns carry the intact model's knowledge.
- `gated` and `intact` rerun the plain arms through this same code and batch size, as the baselines to compare with.
"""

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3
import yaml
from jaxtyping import Bool, Float, Int
from safetensors.torch import load_file
from torch import Tensor
from transformers import DynamicCache

from ranges.batching import batches, longest_first, map_rows
from ranges.benchmarks import ItemScores, benchmark_for, cruxeval, evalplus, gsm8k, humaneval, math500
from ranges.config import BenchmarkRunConfig, load_run_config
from ranges.models import adapter_for

GATE_ARM = "open two-threshold"
ARMS = {  # name: (running model gated, donor gated). Donor None: own patterns.
    "intact": (False, None),
    "gated": (True, None),
    "gated_intact_patterns": (True, False),
    "intact_gated_patterns": (False, True),
    "gated_intact_prompt_patterns": (True, False),
    "gated_intact_answer_patterns": (True, False),
}
SWAP_PROMPT_ONLY, SWAP_ANSWER_ONLY = "gated_intact_prompt_patterns", "gated_intact_answer_patterns"
STOPS = {
    "gsm8k": gsm8k.STOP_STRINGS,
    "math500": math500.STOP_STRINGS,
    "humaneval_plus": humaneval.STOP_STRINGS,
    "mbpp_plus": evalplus.MBPP_STOPS,
    "cruxeval_output": cruxeval.STOP_STRINGS,
}


class SharedPatterns:
    """Eager attention where the first half of the batch (the donor) sets the weights of both halves, when switched on."""

    def __init__(self):
        self.on = False
        original = qwen3.eager_attention_forward

        def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            if not self.on:
                return original(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
            half = query.shape[0] // 2
            donor_mask = None if attention_mask is None else attention_mask[:half]
            donor, weights = original(module, query[:half], key[:half], value[:half], donor_mask, scaling, dropout, **kwargs)
            running = weights @ qwen3.repeat_kv(value[half:], module.num_key_value_groups)
            return torch.cat([donor, running.transpose(1, 2).contiguous()]), None

        qwen3.eager_attention_forward = attention


class SwapRunner:
    def __init__(self, cfg: BenchmarkRunConfig):
        self.adapter = adapter_for(cfg.model)
        self.model, self.tokenizer = self.adapter.load("cuda")
        self.model.set_attn_implementation("eager")
        self.patterns = SharedPatterns()
        band = next(b for b in cfg.bands if b.name == GATE_ARM)
        saved = load_file(band.thresholds, device="cuda")
        self.edges = {int(layer): tuple(saved[k][row].float() for k in ("lo", "hi", "replacement")) for row, layer in enumerate(saved["layers"])}

    @contextmanager
    def gated_rows(self, rows: Bool[Tensor, " batch"]) -> Iterator[None]:
        """Applies the gate to the chosen rows: values strictly between a neuron's thresholds become its median."""

        def hook_for(layer: int):
            low, high, median = self.edges[layer]

            def hook(_module, args):
                values = args[0]
                closed = (values > low) & (values < high) & rows[:, None, None]
                return (torch.where(closed, median, values),)

            return hook

        handles = [self.adapter.writer_projection(self.model, layer, "mlp").register_forward_pre_hook(hook_for(layer)) for layer in self.edges]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    @contextmanager
    def arm(self, name: str, batch: int) -> Iterator[int]:
        """Yields how many copies of the batch to run: two (donor, running) for a swap, else one."""
        running, donor = ARMS[name]
        flags = [running] * batch if donor is None else [donor] * batch + [running] * batch
        with self.gated_rows(torch.tensor(flags, device="cuda")):
            self.patterns.on = donor is not None
            try:
                yield len(flags) // batch
            finally:
                self.patterns.on = False


@torch.no_grad()
def greedy_replies(run: SwapRunner, arm: str, ids: Int[Tensor, "batch seq"], mask: Int[Tensor, "batch seq"], max_new: int, stops: list[str]) -> list[str]:
    rows, width = ids.shape
    pad = run.tokenizer.pad_token_id
    ends = torch.tensor(gsm8k.end_token_ids(run.tokenizer), device="cuda")
    stop = gsm8k.StopOnStrings(run.tokenizer, width, stops)
    done = torch.zeros(rows, dtype=torch.bool, device="cuda")
    cache, new, positions = DynamicCache(), ids, (mask.cumsum(-1) - 1).clamp_min(0)
    with run.arm(arm, rows) as copies:
        for step in range(max_new):
            reading_prompt = step == 0
            if arm in (SWAP_PROMPT_ONLY, SWAP_ANSWER_ONLY):
                run.patterns.on = reading_prompt == (arm == SWAP_PROMPT_ONLY)
            logits = run.model(
                input_ids=new.repeat(copies, 1),
                attention_mask=mask.repeat(copies, 1),
                position_ids=positions.repeat(copies, 1),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits[-rows:, -1]
            new = torch.where(done, pad, logits.argmax(-1))[:, None]
            ids, mask = torch.cat([ids, new], 1), torch.cat([mask, torch.ones_like(new)], 1)
            positions = positions[:, -1:] + 1
            done |= torch.isin(new[:, 0], ends) | stop(ids, None)
            if done.all():
                break
    replies = [[t for t in row if t not in ends.tolist()] for row in ids[:, width:].tolist()]
    return [gsm8k.cut_at_stop(run.tokenizer.decode(r), stops) for r in replies]


def scores(bench, replies: list[str]) -> ItemScores:
    if bench.name != "gsm8k":
        return bench.score(replies)
    pairs = list(zip(replies, bench.targets, strict=True))
    return ItemScores(metrics={"flexible": [gsm8k.flexible_answer(r) == t for r, t in pairs]}, samples=replies)


@torch.no_grad()
def last_logits(run: SwapRunner, arm: str, ids: Int[Tensor, "batch seq"]) -> Float[Tensor, "copies_batch vocab"]:
    with run.arm(arm, len(ids)) as copies:
        return run.model(input_ids=ids.repeat(copies, 1), use_cache=False, logits_to_keep=1).logits[:, -1].float()


def check_swap(run: SwapRunner, arms: dict) -> None:
    """The donor half must equal the plain intact model. Giving a model its own patterns must change nothing. A swap must act.

    - `own` compares the two halves of one batch, not a separate run. In float32 the gated logits depend on the batch size
      (up to 2.4 on 0.6B): rounding moves values across a threshold. In float64 the separate runs agree exactly.
    - So single gated answers can flip between runs. Compare totals.
    """
    ids = torch.tensor(run.tokenizer("Natalia sold clips to 48 friends in April, and then half as many in May. In total she sold")["input_ids"], device="cuda")[None]
    intact, gated = last_logits(run, "intact", ids), last_logits(run, "gated", ids)
    swapped = last_logits(run, "gated_intact_patterns", ids)
    arms["own"] = (True, True)
    own = last_logits(run, "own", ids)
    del arms["own"]
    distance = lambda a, b: float((a - b).abs().max())
    report = dict(donor=distance(swapped[:1], intact), own=distance(own[1:], own[:1]), swap_moves=distance(swapped[1:], gated), gate_moves=distance(intact, gated))
    print(f"[check] {report}", flush=True)
    assert report["donor"] < 1e-2 and report["own"] < 1e-2 and report["swap_moves"] > 0.1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--benchmark", nargs="+", help="Names to run, default all generation benchmarks in the config.")
    parser.add_argument("--arm", choices=list(ARMS), nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="First N items only, for a smoke test.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_run_config(BenchmarkRunConfig, ["--config", str(args.config)])
    run = SwapRunner(cfg)
    check_swap(run, ARMS)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    for spec in cfg.benchmarks:
        if spec.kind not in STOPS or (args.benchmark and spec.kind not in args.benchmark):
            continue
        bench = benchmark_for(spec)
        bench.prepare(run.tokenizer)
        prompts = bench.prompts[: args.limit]
        for arm in args.arm:
            finished = 0

            def reply(batch):
                nonlocal finished
                out = greedy_replies(run, arm, batch.input_ids, batch.attention_mask, spec.max_new_tokens, STOPS[spec.kind])
                finished += len(out)
                print(f"[{bench.name} {arm}] {finished}/{len(prompts)}", flush=True)
                return out

            batched = batches(prompts, run.tokenizer.pad_token_id, args.batch_size, "cuda", side="left", order=longest_first(prompts))
            replies = map_rows(batched, reply)
            if args.limit:
                print(replies[:2])
                continue
            result = scores(bench, replies)
            (args.out / f"{bench.name}_{arm}.json").write_text(result.model_dump_json() + "\n")
            print(f"[final] {bench.name} {arm} " + ", ".join(f"{m} {100 * sum(v) / len(v):.1f}%" for m, v in result.metrics.items()), flush=True)


if __name__ == "__main__":
    main()
