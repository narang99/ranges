"""Fit all-layer MLP bands on harmful and harmless prompts independently."""

import json
import random
import runpy
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ranges.ablation import MeanAblation, ReadBatch, ablation_result, compare, load_poles, text_batches
from ranges.batching import batches
from ranges.config import load_run_config
from ranges.learned_bands import LearnedBands, save_thresholds, train
from ranges.models import adapter_for
from ranges.poles import collect_windows

HERE = Path(__file__).resolve().parent
PROMPTS = runpy.run_path(str(HERE.parent / "refusal-corpus/run.py"))
CATEGORIES = PROMPTS["CATEGORIES"]
FIT_NAMES = {"harmful": "Harmful fit", "harmless": "Harmless fit"}


class SplitExperiment(PROMPTS["Experiment"]):
    wikitext_fit: Path | None = None
    evaluate_only: bool = False


def sample_prompts(cfg: SplitExperiment):
    """Fetch the pinned splits in parallel, then reuse the exact sampler."""
    names = [f"{category}_{split}.json" for category in CATEGORIES for split in ("train", "val")]
    with TemporaryDirectory(prefix="ranges-splits-") as directory:
        cache = Path(directory)

        def fetch(name):
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "2",
                    "--max-time",
                    "30",
                    f"{cfg.dataset_root}/{name}",
                    "-o",
                    str(cache / name),
                ],
                check=True,
            )

        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            list(pool.map(fetch, names))
        return PROMPTS["sample_instructions"](cfg.model_copy(update={"dataset_root": cache.as_uri()}))


def fit_category(cfg, category, model, adapter, tokenizer, base, layers, texts):
    print(f"[fit] {category}, {len(texts)} prompts, layers {layers[0]}–{layers[-1]}", flush=True)
    bands = LearnedBands(base, layers, cfg.training.eps).to(model.device)
    inputs = PROMPTS["encode"](tokenizer, texts)
    random.Random(cfg.train_seed).shuffle(inputs)
    prepared = [
        ReadBatch(batch.input_ids, batch.attention_mask, batch.attention_mask.bool())
        for batch in batches(inputs, tokenizer.pad_token_id, cfg.batch_size, model.device)
    ]
    steps = train(model, adapter, bands, prepared, cfg.training)
    out = cfg.result_dir / category
    out.mkdir(parents=True, exist_ok=True)
    save_thresholds(bands, out / "thresholds.safetensors")
    trace = {
        "category": category,
        "layers": layers,
        "training": cfg.training.model_dump(),
        "train_tokens": sum(map(len, inputs)),
        "steps": [step.model_dump() for step in steps],
    }
    (out / "training.json").write_text(json.dumps(trace, indent=2) + "\n")
    print(f"[saved] {out / 'thresholds.safetensors'}", flush=True)


def write_report(out: dict) -> None:
    cfg = out["config"]
    lines = [
        "# Separate harmful and harmless prompt fits",
        "",
        f"Both fits use Qwen3-8B MLP inputs to `down_proj` across layers {out['layers'][0]}–{out['layers'][-1]}.",
        f"Each fit uses {cfg['n_train']} prompts from one category for {cfg['training']['epochs']} epochs.",
        "Both start with the same WikiText-calibrated p5/p95 bands and fixed medians.",
        "",
        "## Held-out prompts",
        "",
        "KL is measured against the intact model in nats per position.",
        "",
        "| Prompt category | Band | Active share | Prompt KL | Suffix KL | Final-position KL |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for category, rows in out["prompts"].items():
        for row in rows:
            lines.append(
                f"| {category} | {row['name']} | {row['active_share']:.2%} | "
                f"{row['prompt_kl']:.4f} | {row['suffix_kl']:.4f} | {row['final_kl']:.4f} |"
            )
    lines += [
        "",
        "## Held-out WikiText-2",
        "",
        "| Band | Active share | KL | Loss change |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in out["wikitext"]:
        lines.append(f"| {row['name']} | {row['active_share']:.2%} | {row['kl_per_position']:.4f} | {row['loss_change']:+.4f} |")
    (HERE / "report.md").write_text("\n".join(lines) + "\n")


def main():
    torch.set_num_threads(2)
    cfg = load_run_config(SplitExperiment, sys.argv[1:])
    train_rows, val_rows, hashes = sample_prompts(cfg)
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    layers = cfg.training.layers(model.config.num_hidden_layers)
    base = load_poles(cfg.thresholds, "p5", "p95", model.device, "p50", cfg.writer)
    poles = {"Fixed p5/p95": base}
    weights = {}
    for category in CATEGORIES:
        if not cfg.evaluate_only:
            fit_category(cfg, category, model, adapter, tokenizer, base, layers, train_rows[category])
        path = cfg.result_dir / category / "thresholds.safetensors"
        weights[category] = path
        poles[FIT_NAMES[category]] = load_poles(path, "lo", "hi", model.device, "replacement", cfg.writer)

    suffix = PROMPTS["chat_prompt"](tokenizer, PROMPTS["SENTINEL"]).split(PROMPTS["SENTINEL"], 1)[1]
    suffix_size = len(tokenizer(suffix, add_special_tokens=False)["input_ids"])
    prompt_metrics = {}
    for category, texts in val_rows.items():
        ids = PROMPTS["encode"](tokenizer, texts)
        arms = {name: MeanAblation(pole, layers) for name, pole in poles.items()}
        prompt_metrics[category] = PROMPTS["compare_prompts"](
            model, adapter, ids, tokenizer.pad_token_id, cfg.batch_size, suffix_size, arms
        )
        print(f"[{category}] " + ", ".join(f"{r['name']} KL {r['prompt_kl']:.4f}" for r in prompt_metrics[category]), flush=True)

    wiki = collect_windows(cfg.wikitext, tokenizer)
    wiki_batches = text_batches(wiki, tokenizer.pad_token_id, cfg.wikitext.batch_size, cfg.wikitext.skip_first, model.device)
    arms = {name: MeanAblation(pole, layers) for name, pole in poles.items()}
    totals = compare(model, adapter, wiki_batches, list(arms.values()))
    metrics = {
        "config": cfg.model_dump(mode="json"),
        "layers": layers,
        "source_sha256": hashes,
        "prompts": prompt_metrics,
        "wikitext": [
            ablation_result(name, arm, arm.ablated_fraction(), total).model_dump()
            for (name, arm), total in zip(arms.items(), totals, strict=True)
        ],
    }
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    write_report(metrics)

    from slices import analyze

    analyze(HERE, cfg, model, adapter, tokenizer, weights, train_rows, val_rows, wiki, PROMPTS)


if __name__ == "__main__":
    main()
