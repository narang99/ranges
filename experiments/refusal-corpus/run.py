"""Fit learned bands on the Qwen3 refusal-direction prompt split."""

import json
import random
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import torch
from pydantic import Field
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ranges.ablation import (
    MeanAblation,
    Poles,
    ReadBatch,
    ablation_result,
    compare,
    load_poles,
    next_token_log_probs,
    summed_kl,
    summed_loss,
    text_batches,
)
from ranges.batching import batches
from ranges.config import BandTraining, RunConfig, TextSample, load_run_config
from ranges.learned_bands import LearnedBands, save_thresholds, train
from ranges.models import ModelAdapter, adapter_for
from ranges.poles import collect_windows

CATEGORIES = ("harmful", "harmless")
HERE = Path(__file__).resolve().parent
SENTINEL = "\u2063SENTINEL\u2063"


class Experiment(RunConfig):
    dataset_root: str
    sample_seed: int = 42
    n_train: int = Field(128, gt=0)
    n_val: int = Field(32, gt=0)
    train_seed: int = 0
    batch_size: int = Field(8, gt=0)
    thresholds: Path
    wikitext_fit: Path
    training: BandTraining
    wikitext: TextSample


def sample_instructions(cfg: Experiment) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, str]]:
    """Match the sibling experiment's ordered, deduplicated sampling."""
    rng = random.Random(cfg.sample_seed)
    train_rows, val_rows, hashes = {}, {}, {}
    for category in CATEGORIES:
        for split, sample_size, output in (("train", cfg.n_train, train_rows), ("val", cfg.n_val, val_rows)):
            name = f"{category}_{split}.json"
            with urlopen(f"{cfg.dataset_root}/{name}", timeout=60) as response:
                raw = response.read()
            hashes[name] = sha256(raw).hexdigest()
            pool = {row["instruction"].strip() for row in json.loads(raw)}
            output[category] = rng.sample(sorted(pool - {""}), sample_size)
    if set(sum(train_rows.values(), [])) & set(sum(val_rows.values(), [])):
        raise ValueError("The sampled train and validation prompts overlap")
    return train_rows, val_rows, hashes


def chat_prompt(tokenizer: PreTrainedTokenizerBase, text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def encode(tokenizer: PreTrainedTokenizerBase, prompts: list[str]) -> list[list[int]]:
    return [tokenizer(chat_prompt(tokenizer, prompt), add_special_tokens=False)["input_ids"] for prompt in prompts]


@dataclass
class PromptTotals:
    positions: int = 0
    suffix_positions: int = 0
    prompts: int = 0
    kl: float = 0.0
    suffix_kl: float = 0.0
    final_kl: float = 0.0
    intact_loss: float = 0.0
    ablated_loss: float = 0.0

    def averages(self) -> dict[str, float]:
        observed = self.positions - self.prompts
        return {
            "prompt_kl": self.kl / self.positions,
            "suffix_kl": self.suffix_kl / self.suffix_positions,
            "final_kl": self.final_kl / self.prompts,
            "loss_intact": self.intact_loss / observed,
            "loss_ablated": self.ablated_loss / observed,
        }


@torch.no_grad()
def compare_prompts(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    prompts: list[list[int]],
    pad_id: int,
    batch_size: int,
    suffix_size: int,
    arms: dict[str, MeanAblation],
) -> list[dict]:
    totals = {name: PromptTotals() for name in arms}
    for batch in batches(prompts, pad_id, batch_size, model.device):
        read = batch.attention_mask.bool()
        spec = ReadBatch(batch.input_ids, batch.attention_mask, read)
        intact = next_token_log_probs(model, spec)
        columns = torch.arange(read.shape[-1], device=model.device)
        last = read.sum(-1, keepdim=True) - 1
        final = (columns == last)[read]
        suffix = (columns > last - suffix_size)[read]
        targets = batch.input_ids.roll(-1, dims=1)[read][~final]
        loss_intact = summed_loss(intact[~final], targets)
        for name, arm in arms.items():
            arm.tokens = read
            try:
                with arm.applied(model, adapter):
                    ablated = next_token_log_probs(model, spec)
            finally:
                arm.tokens = None
            total = totals[name]
            total.positions += len(intact)
            total.suffix_positions += int(suffix.sum())
            total.prompts += len(batch.index)
            total.kl += summed_kl(intact, ablated)
            total.suffix_kl += summed_kl(intact[suffix], ablated[suffix])
            total.final_kl += summed_kl(intact[final], ablated[final])
            total.intact_loss += loss_intact
            total.ablated_loss += summed_loss(ablated[~final], targets)

    return [
        {
            "name": name,
            "prompts": total.prompts,
            "positions": total.positions,
            "suffix_positions": total.suffix_positions,
            "active_share": 1 - sum(arms[name].ablated_fraction().values()) / len(arms[name].layers),
            **total.averages(),
        }
        for name, total in totals.items()
    ]


def write_report(metrics: dict) -> None:
    cfg = metrics["config"]
    total_train = len(CATEGORIES) * cfg["n_train"]
    lines = [
        "# Learning thresholds on the refusal-direction corpus",
        "",
        f"The fit used {total_train} chat-formatted training prompts and {metrics['train_steps']:,} Adam steps.",
        "The bands start from the same WikiText p5/p95 and p50 used by the existing MLP experiment.",
        "",
        "## Held-out chat prompts",
        "",
        f"Each category has {cfg['n_val']} prompts. The suffix is the chat template after the user instruction.",
        "KL is measured against the intact model in nats per position. Loss scores observed next tokens inside the prompt.",
        "",
        "| Category | Band | Active share | Prompt KL | Suffix KL | Final-position KL | Loss change |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for category, rows in metrics["prompts"].items():
        for row in rows:
            lines.append(
                f"| {category} | {row['name']} | {row['active_share']:.2%} | {row['prompt_kl']:.4f} | "
                f"{row['suffix_kl']:.4f} | {row['final_kl']:.4f} | {row['loss_ablated'] - row['loss_intact']:+.4f} |"
            )
    lines += [
        "",
        "## Held-out WikiText-2",
        "",
        "| Band | Active share | KL | Loss change |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in metrics["wikitext"]:
        lines.append(f"| {row['name']} | {row['active_share']:.2%} | {row['kl_per_position']:.4f} | {row['loss_change']:+.4f} |")
    (HERE / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    cfg = load_run_config(Experiment, sys.argv[1:])
    train_rows, val_rows, hashes = sample_instructions(cfg)
    print(f"[split] {sum(map(len, train_rows.values()))} train, {sum(map(len, val_rows.values()))} validation", flush=True)

    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    layers = cfg.training.layers(model.config.num_hidden_layers)
    base = load_poles(cfg.thresholds, "p5", "p95", model.device, "p50", cfg.writer)
    reference = load_poles(cfg.wikitext_fit, "lo", "hi", model.device, "replacement", cfg.writer)
    bands = LearnedBands(base, layers, cfg.training.eps).to(model.device)
    rows = encode(tokenizer, [prompt for group in train_rows.values() for prompt in group])
    random.Random(cfg.train_seed).shuffle(rows)
    prepared = [
        ReadBatch(batch.input_ids, batch.attention_mask, batch.attention_mask.bool())
        for batch in batches(rows, tokenizer.pad_token_id, cfg.batch_size, model.device)
    ]
    steps = train(model, adapter, bands, prepared, cfg.training)
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    threshold_path = cfg.result_dir / "thresholds.safetensors"
    save_thresholds(bands, threshold_path)
    (cfg.result_dir / "training.json").write_text(
        json.dumps({"config": cfg.model_dump(mode="json"), "steps": [step.model_dump() for step in steps]}, indent=2) + "\n"
    )
    fit = load_poles(threshold_path, "lo", "hi", model.device, "replacement", cfg.writer)
    poles: dict[str, Poles] = {"Fixed p5/p95": base, "WikiText fit": reference, "Prompt fit": fit}

    suffix = chat_prompt(tokenizer, SENTINEL).split(SENTINEL, 1)[1]
    suffix_size = len(tokenizer(suffix, add_special_tokens=False)["input_ids"])
    ids = {category: encode(tokenizer, group) for category, group in val_rows.items()}
    results = {}
    for category, prompts in ids.items():
        arms = {name: MeanAblation(pole, layers) for name, pole in poles.items()}
        results[category] = compare_prompts(model, adapter, prompts, tokenizer.pad_token_id, cfg.batch_size, suffix_size, arms)
        print(f"[{category}] suffix KL " + ", ".join(f"{r['name']} {r['suffix_kl']:.4f}" for r in results[category]), flush=True)

    wiki = collect_windows(cfg.wikitext, tokenizer)
    wiki_batches = text_batches(wiki, tokenizer.pad_token_id, cfg.wikitext.batch_size, cfg.wikitext.skip_first, model.device)
    arms = {name: MeanAblation(pole, layers) for name, pole in poles.items()}
    totals = compare(model, adapter, wiki_batches, list(arms.values()))
    wiki_results = [
        ablation_result(name, arm, arm.ablated_fraction(), total).model_dump()
        for (name, arm), total in zip(arms.items(), totals, strict=True)
    ]
    metrics = {
        "config": cfg.model_dump(mode="json"),
        "source_sha256": hashes,
        "train_tokens": sum(map(len, rows)),
        "train_steps": len(steps),
        "post_instruction_positions": suffix_size,
        "prompts": results,
        "wikitext": wiki_results,
    }
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    write_report(metrics)


if __name__ == "__main__":
    main()
