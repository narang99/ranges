"""Noising one layer at a time: the intact model, with the gated model's attention patterns in exactly one layer.

    python experiments/qwen3-sentiment-direction/attention-layer-noising/run.py \
        --config experiments/qwen3-sentiment-direction/attention-layer-noising/config.yaml --mode generate

- Arms: `intact` (no patch), `gated` (the gated model answers), `all` (every layer patched), `L0` ... `L27`,
  and `L17H3` style arms that patch one head of one layer.
- A patched layer takes all 16 heads' softmax weights from the gated model. Values still come from the intact model.
- The gated model reads the same text as each arm's row at every step, so the donor patterns always belong to what the
  arm has written so far. Both models are the same weights; the gate is a set of forward hooks.
- One problem at a time. Its arms are split into chunks of `chunk_size` rows that share one batch.
  Every row holds the same prompt, so there is no padding at all.
- Prompt passes run at batch size 1: the donor once, its cache copied to each row; the intact model once per distinct
  patch, copied into the rows that use it. So the prompt never depends on the chunk size. Only decoding is batched.
- Caches are allocated once per chunk (prompt + `max_new_tokens`), so decoding appends in place.
- `generate`: greedy answers, up to `max_new_tokens`, scored by the strict `#### N` answer against the intact model's
  saved correct answer. Rows that finish keep receiving pad tokens, which no other row can see.
- `teacher`: one pass over prompt + the intact model's saved correct answer. Log-probability of the answer tokens.
- Results append to `<out_dir>/<tag>/<mode>.jsonl` after every problem, so a dropped VM loses at most one problem.
  A rerun skips problems already written.
"""

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from pydantic import BaseModel, ConfigDict
from transformers import DynamicCache
from transformers.cache_utils import Cache

from ranges.ablation import MeanAblation, load_poles
from ranges.attention_patching import AttentionPatterns, copy_prompt, head_masks, preallocated_cache
from ranges.benchmarks import gsm8k
from ranges.config import Qwen3Model
from ranges.models import adapter_for

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import attention_patterns as ap  # noqa: E402  (the shared prompt builder of the earlier attention runs)

NUM_LAYERS = 28
NUM_HEADS = 16


class NoisingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Qwen3Model
    thresholds: Path
    saved_answers: Path
    out_dir: Path
    tag: str
    arms: list[str]
    chunk_size: int
    teacher_chunk_size: int
    max_new_tokens: int = 256
    limit: int | None = None


class Arm(BaseModel):
    name: str
    patched_layers: tuple[int, ...]
    heads: tuple[int, ...] | None = None  # None: every head of the patched layers
    gated_speaks: bool = False

    @property
    def patch(self) -> dict[int, tuple[int, ...] | None]:
        return {layer: self.heads for layer in self.patched_layers}


def masks(arms: list[Arm]):
    return head_masks([a.patch for a in arms], NUM_LAYERS, NUM_HEADS, "cuda")


def parse_arm(name: str) -> Arm:
    if name == "intact":
        return Arm(name=name, patched_layers=())
    if name == "gated":
        return Arm(name=name, patched_layers=(), gated_speaks=True)
    if name == "all":
        return Arm(name=name, patched_layers=tuple(range(NUM_LAYERS)))
    layer, _, head = name.removeprefix("L").partition("H")
    assert name.startswith("L") and 0 <= int(layer) < NUM_LAYERS and (not head or 0 <= int(head) < NUM_HEADS), f"unknown arm {name}"
    return Arm(name=name, patched_layers=(int(layer),), heads=(int(head),) if head else None)


def expand_arms(names: list[str]) -> list[Arm]:
    """`layers` stands for L0 ... L27; `headsN` for LNH0 ... LNH15, each head of layer N alone."""
    out = []
    for name in names:
        if name == "layers":
            out += [parse_arm(f"L{k}") for k in range(NUM_LAYERS)]
        elif name.startswith("heads"):
            out += [parse_arm(f"L{name.removeprefix('heads')}H{h}") for h in range(NUM_HEADS)]
        else:
            out.append(parse_arm(name))
    return out


class Runner:
    def __init__(self, cfg: NoisingConfig):
        self.cfg = cfg
        self.adapter = adapter_for(cfg.model)
        self.model, self.tokenizer = self.adapter.load("cuda")
        self.model.set_attn_implementation("eager")
        assert self.model.config.num_hidden_layers == NUM_LAYERS
        self.gate = MeanAblation(load_poles(cfg.thresholds, "lo", "hi", "cuda", "replacement"), list(range(NUM_LAYERS)))
        self.patterns = AttentionPatterns()
        self.pad = self.tokenizer.pad_token_id
        self.ends = torch.tensor(gsm8k.end_token_ids(self.tokenizer), device="cuda")

    def gated(self):
        return self.gate.applied(self.model, self.adapter)

    def step(self, gate: bool, ids, cache, logits_to_keep=1):
        with self.gated() if gate else nullcontext():
            return self.model(input_ids=ids, past_key_values=cache, use_cache=cache is not None, logits_to_keep=logits_to_keep).logits.float()

    @torch.no_grad()
    def generate(self, prompt: list[int], arms: list[Arm]) -> list[str]:
        rows = len(arms)
        patched = masks(arms)
        gated_speaks = torch.tensor([a.gated_speaks for a in arms], device="cuda")
        ids = torch.tensor([prompt], device="cuda")
        capacity = len(prompt) + self.cfg.max_new_tokens
        prompt_cache = DynamicCache()
        with self.patterns.record("cpu") as donor:
            donor_logits = self.step(True, ids, prompt_cache)
        donor_cache = preallocated_cache(prompt_cache, rows, capacity)
        copy_prompt(donor_cache, slice(None), prompt_cache)
        del prompt_cache
        donor_logits = donor_logits.expand(rows, -1, -1)
        own_logits, own_cache = self.prompt_pass(ids, arms, donor, capacity)
        del donor
        ids = ids.expand(rows, -1)
        stop = gsm8k.StopOnStrings(self.tokenizer, len(prompt), gsm8k.STOP_STRINGS)
        done = torch.zeros(rows, dtype=torch.bool, device="cuda")
        for written in range(1, self.cfg.max_new_tokens + 1):
            chosen = torch.where(gated_speaks, donor_logits[:, -1].argmax(-1), own_logits[:, -1].argmax(-1))
            new = torch.where(done, self.pad, chosen)[:, None]
            ids = torch.cat([ids, new], 1)
            done |= torch.isin(new[:, 0], self.ends) | stop(ids, None)
            if done.all() or written == self.cfg.max_new_tokens:
                break
            with self.patterns.record() as donor:
                donor_logits = self.step(True, new, donor_cache)
            with self.patterns.patch(donor, patched):
                own_logits = self.step(False, new, own_cache)
        replies = [[t for t in row if t not in self.ends.tolist()] for row in ids[:, len(prompt) :].tolist()]
        return [gsm8k.cut_at_stop(self.tokenizer.decode(r), gsm8k.STOP_STRINGS) for r in replies]

    def prompt_pass(self, ids, arms: list[Arm], donor, capacity: int) -> tuple[torch.Tensor, Cache]:
        """The intact model reads the prompt once per distinct patch, at batch size 1, copied into each row that uses it."""
        logits, cache = [None] * len(arms), None
        for key in dict.fromkeys((a.patched_layers, a.heads) for a in arms):
            single = DynamicCache()
            same = [a for a in arms if (a.patched_layers, a.heads) == key]
            with self.patterns.patch(donor, masks(same[:1])):
                single_logits = self.step(False, ids, single)
            cache = cache or preallocated_cache(single, len(arms), capacity)
            for row, arm in enumerate(arms):
                if (arm.patched_layers, arm.heads) == key:
                    copy_prompt(cache, row, single)
                    logits[row] = single_logits
        return torch.cat(logits), cache

    @torch.no_grad()
    def answer_log_probs(self, ids: list[int], answer_start: int, arms: list[Arm]) -> list[tuple[float, int]]:
        """(summed log-probability, token count) of ids[answer_start:] per arm, teacher-forced."""
        keep = len(ids) - answer_start + 1
        targets = torch.tensor(ids[answer_start:], device="cuda")
        tokens = torch.tensor([ids], device="cuda")

        def summed(logits):  # logits (row, keep, vocab); position i predicts token answer_start + i
            log_probs = logits[:, :-1].log_softmax(-1)
            return log_probs.gather(-1, targets[None, :, None].expand(len(logits), -1, -1))[..., 0].sum(-1)

        # Kept on the GPU (4 GB for a 1,500-token text): moving it through host memory made each problem take ~110 s.
        with self.patterns.record() as donor:
            gated_sum = float(summed(self.step(True, tokens, None, keep))[0])
        patched = masks(arms)
        with self.patterns.patch(donor, patched):
            sums = summed(self.step(False, tokens.expand(len(arms), -1), None, keep)).tolist()
        return [(gated_sum if a.gated_speaks else s, len(targets)) for a, s in zip(arms, sums)]


def problems(runner: Runner) -> list[dict]:
    """The GSM8K problems the intact model solved in the saved benchmark run, with the same prompts."""
    rows = [r for r in ap.benchmark_examples(runner.tokenizer) if r["group"].startswith("gsm")]
    saved = json.loads(runner.cfg.saved_answers.read_text())["intact"]["samples"]
    for row in rows:
        row["target"] = gsm8k.strict_answer(saved[int(row["name"].split("-")[1])])
    return rows[: runner.cfg.limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=["generate", "teacher"], required=True)
    parser.add_argument("--tag")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--teacher-chunk-size", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    settings |= {k: v for k, v in dict(tag=args.tag, arms=args.arms, chunk_size=args.chunk_size, teacher_chunk_size=args.teacher_chunk_size, limit=args.limit).items() if v is not None}
    cfg = NoisingConfig(**settings)
    arms = expand_arms(cfg.arms)
    out = cfg.out_dir / cfg.tag / f"{args.mode}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / f"{args.mode}_config.json").write_text(cfg.model_dump_json(indent=1) + "\n")
    runner = Runner(cfg)
    with runner.patterns.installed():
        run_problems(runner, arms, args.mode, out)


def run_problems(runner: Runner, arms: list[Arm], mode: str, out: Path) -> None:
    cfg = runner.cfg
    done = {json.loads(line)["name"] for line in out.read_text().splitlines()} if out.exists() else set()
    todo = problems(runner)
    size = cfg.chunk_size if mode == "generate" else cfg.teacher_chunk_size
    print(f"[start] {mode} tag={cfg.tag} arms={len(arms)} chunk={size} problems={len(todo)} done={len(done)}", flush=True)
    solved = {a.name: 0 for a in arms}
    began = time.time()
    for index, row in enumerate(todo):
        if row["name"] in done:
            continue
        records = []
        for start in range(0, len(arms), size):
            chunk = arms[start : start + size]
            if mode == "generate":
                replies = runner.generate(row["ids"][: row["answer"]], chunk)
                for arm, reply in zip(chunk, replies):
                    right = gsm8k.strict_answer(reply) == row["target"]
                    solved[arm.name] += right
                    records.append(dict(name=row["name"], arm=arm.name, right=right, reply=reply))
            else:
                for arm, (logp, count) in zip(chunk, runner.answer_log_probs(row["ids"], row["answer"], chunk)):
                    records.append(dict(name=row["name"], arm=arm.name, logp=logp, tokens=count))
        with out.open("a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in records))
        brief = {k: solved[k] for k in ("intact", "gated", "all") if k in solved} if mode == "generate" else {}
        print(f"[{mode}] {index + 1}/{len(todo)} {row['name']} {time.time() - began:.0f}s {brief}", flush=True)
    print(f"[final] {mode} tag={cfg.tag} {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
