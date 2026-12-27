"""Held-out KL(intact || gated) and loss change of each arm, per corpus. GPU.

    python experiments/qwen3-sentiment-direction/heldout_kl.py

- `--joint`, `--mlp`, `--tag`: see `gates.run_arguments`.
- Arms: `gates.default_arms()` (p5/p95 on both writers; the joint learned gate on MLP only, attention only, both).
- Corpora: WikiText-2 validation (24k tokens) and IMDB test reviews (`prepare_text.py`, 10k tokens). Neither was used
  for calibration or training.
- Per arm and corpus: KL per position, next-token loss change, and the replaced share of cells per writer.
- Writes `heldout_kl.json` and `heldout_kl.md`.
"""

import json
from pathlib import Path

import torch

from gates import JointAblation, default_arms, run_arguments
from ranges.ablation import next_token_log_probs, summed_kl, summed_loss, text_batches
from ranges.config import CorpusConfig, Qwen3Model, TextSample
from ranges.models import adapter_for
from ranges.poles import collect_windows

HERE = Path(__file__).parent
CORPORA = {
    "wikitext validation": CorpusConfig(name="wikitext", path="Salesforce/wikitext", config="wikitext-2-raw-v1",
                                        revision="b08601e04326c79dfdd32d625aee71d232d685c3", split="validation", tokens=24000),
    "imdb test": CorpusConfig(name="imdb", path="json", data_files="runs/qwen3-0.6b-sentiment-text/imdb_test.jsonl", tokens=10000),
}
MIX_CORPORA = {
    "wikitext validation": CORPORA["wikitext validation"],
    "python valid": CorpusConfig(name="python", path="json", data_files="runs/qwen3-0.6b-code-text/python_valid.jsonl", tokens=8000),
    "math valid": CorpusConfig(name="open-web-math", path="json", data_files="runs/qwen3-8b-mix-text/math_valid.jsonl", tokens=8000),
}
"""The held-out sets of the Qwen3-8B mix run (see heldout_{wikitext,python,math}_qwen3_8b.yaml)."""


@torch.no_grad()
def evaluate(model, adapter, tokenizer, arms: list[JointAblation], corpora: dict[str, CorpusConfig] = CORPORA) -> dict:
    """Per corpus and arm: KL per position, loss change and replaced share per writer. Intact predictions are shared.

    The replaced share is the mean over the layers the arm gates.
    """
    results = {}
    for corpus_name, corpus in corpora.items():
        sample = TextSample(corpora=[corpus], batch_size=8)
        windows = collect_windows(sample, tokenizer)
        totals = {arm.name: {"positions": 0, "kl": 0.0, "loss_intact": 0.0, "loss_gated": 0.0} for arm in arms}
        for batch in text_batches(windows, tokenizer.pad_token_id, sample.batch_size, 0, model.device):
            intact = next_token_log_probs(model, batch)
            targets = batch.input_ids.roll(-1, dims=1)[batch.read]
            loss_intact = summed_loss(intact, targets)
            for arm in arms:
                arm.set_tokens(batch.attention_mask.bool())
                with arm.applied(model, adapter):
                    gated = next_token_log_probs(model, batch)
                arm.set_tokens(None)
                t = totals[arm.name]
                t["positions"] += len(targets)
                t["kl"] += summed_kl(intact, gated)
                t["loss_intact"] += loss_intact
                t["loss_gated"] += summed_loss(gated, targets)
        results[corpus_name] = {}
        for arm in arms:
            t = totals[arm.name]
            replaced = {}
            for writer, part in arm.parts.items():
                per_layer = part.ablated_fraction()
                replaced[writer] = sum(per_layer.values()) / len(per_layer)
            results[corpus_name][arm.name] = {
                "positions": t["positions"], "kl_per_position": t["kl"] / t["positions"],
                "loss_intact": t["loss_intact"] / t["positions"], "loss_change": (t["loss_gated"] - t["loss_intact"]) / t["positions"],
                "replaced_share": replaced,
            }
            for part in arm.parts.values():  # reset the counts for the next corpus
                part.ablated = {k: 0 for k in part.ablated}
                part.cells = {k: 0 for k in part.cells}
            print(f"[kl] {corpus_name} / {arm.name}: {results[corpus_name][arm.name]}", flush=True)
    return results


def main() -> None:
    args = run_arguments()
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    layers = list(range(model.config.num_hidden_layers))
    arms = [JointAblation(arm, layers, model.device) for arm in default_arms(args.joint, args.mlp)]
    results = evaluate(model, adapter, tokenizer, arms)

    lines = [f"# Held-out KL of each gate (Qwen3-0.6B-Base, every layer; joint {args.joint}, MLP-only {args.mlp})", "",
             "| corpus | arm | KL / position | loss change (nats) | replaced share: MLP | replaced share: attention |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for corpus_name, arms_result in results.items():
        for name, r in arms_result.items():
            share = r["replaced_share"]
            lines.append(f"| {corpus_name} | {name} | {r['kl_per_position']:.4f} | {r['loss_change']:+.4f} | "
                         f"{share.get('mlp', float('nan')):.3f} | {share.get('attention', float('nan')):.3f} |")
    (HERE / f"heldout_kl{args.tag}.json").write_text(json.dumps(results, indent=1) + "\n")
    (HERE / f"heldout_kl{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
