"""Replacement score of each arm's attribution graphs on short held-out prompts, next to its share kept, FVU and KL.

- `metrics.json` has those three on the prompts themselves and on all of the held-out `heldout` text.
- `scores.jsonl` has the scores.

Runs in an environment that has `circuit-tracer`. Each finished graph is written at once, and a rerun skips it.
"""

import json
import sys
import time
from typing import Literal

import torch
from pydantic import Field, model_validator
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ranges.ablation import MeanAblation, ReadBatch, configured_ablations, text_batches
from ranges.arm_metrics import arm_metrics
from ranges.config import AblationRunConfig, TextSample, load_run_config
from ranges.corpus import corpus_windows
from ranges.models import ModelAdapter, adapter_for
from ranges.neuron_graphs import ablation_transcoders, full_graph_score, graph_score, limited_graph


class ReplacementScoreConfig(AblationRunConfig):
    """`text.window` is the prompt length. The graph explains the token after the prompt."""

    prompts_per_corpus: int = Field(gt=0)
    max_nodes: list[int | Literal["all"]] = Field(min_length=1, description="all: every kept neuron, see `full_graph_score`.")
    heldout: TextSample = Field(description="The longer held-out text for share kept, FVU and KL.")
    attribution_batch: int = Field(64, gt=0, description="Nodes whose incoming edges are found in one backward pass.")

    @model_validator(mode="after")
    def check_whole_model(self) -> "ReplacementScoreConfig":
        if self.layers.start != 0 or self.layers.stop is not None:
            raise ValueError("A replacement score needs a gate on every layer")
        return self


def prompts(text: TextSample, tokenizer: PreTrainedTokenizerBase, per_corpus: int) -> list[tuple[str, int, list[int]]]:
    """(corpus, document, tokens): the first window of each document, so no two prompts share a document."""
    chosen = []
    for corpus in text.corpora:
        by_document: dict[int, list[int]] = {}
        for document, tokens in corpus_windows(corpus, tokenizer, text.window, text.window, text.seed):
            by_document.setdefault(document, tokens)
            if len(by_document) == per_corpus:
                break
        if len(by_document) < per_corpus:
            raise ValueError(f"{corpus.name}: only {len(by_document)} documents within {corpus.tokens} tokens")
        chosen += [(corpus.name, document, tokens) for document, tokens in by_document.items()]
    return chosen


def measured(
    cfg: ReplacementScoreConfig,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    adapter: ModelAdapter,
    arms: dict[str, MeanAblation],
    chosen: list[tuple[str, int, list[int]]],
) -> dict[str, dict]:
    """Share kept, FVU and KL per arm and corpus. The prompts start with the special token that the graphs also add."""
    found = {}
    for corpus in cfg.heldout.corpora:
        ids = torch.tensor([[tokenizer.eos_token_id, *tokens] for name, _, tokens in chosen if name == corpus.name])
        read = torch.ones_like(ids, dtype=torch.bool)
        read[:, 0] = False
        on_prompts = [ReadBatch(ids.to(model.device), torch.ones_like(ids).to(model.device), read.to(model.device))]
        windows = [
            tokens
            for _, tokens in corpus_windows(corpus, tokenizer, cfg.heldout.window, cfg.heldout.min_window, cfg.heldout.seed)
        ]
        on_heldout = text_batches(windows, tokenizer.pad_token_id, cfg.heldout.batch_size, cfg.heldout.skip_first, model.device)
        for place, batches in {"prompts": on_prompts, "heldout": on_heldout}.items():
            for name, metrics in arm_metrics(model, adapter, arms, batches).items():
                found[f"{place} | {corpus.name} | {name}"] = metrics.model_dump()
                print(f"[metrics] {place} {corpus.name} {name}: kept {metrics.kept:.4f}, KL {metrics.kl:.4f}, "
                      f"local FVU {metrics.local_fvu:.4f}, in-context FVU {metrics.in_context_fvu:.4f}", flush=True)
    return found


def main() -> None:
    cfg = load_run_config(ReplacementScoreConfig, sys.argv[1:])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    model.requires_grad_(False)
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    (cfg.result_dir / "config.json").write_text(json.dumps(cfg.model_dump(mode="json"), indent=2) + "\n")
    path = cfg.result_dir / "scores.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {(row["arm"], row["corpus"], row["document"], row["max_nodes"]) for row in rows}
    ablations = configured_ablations(cfg, model)
    chosen = prompts(cfg.text, tokenizer, cfg.prompts_per_corpus)
    metrics = measured(cfg, model, tokenizer, adapter, ablations, chosen)
    (cfg.result_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    arms = {name: ablation_transcoders(model, arm) for name, arm in ablations.items()}

    for corpus, document, tokens in chosen:
        for max_nodes in cfg.max_nodes:
            for name, transcoders in arms.items():
                if (name, corpus, document, max_nodes) in done:
                    continue
                started = time.time()
                ids = torch.tensor(tokens, device=model.device)
                if max_nodes == "all":
                    score = full_graph_score(model, tokenizer, transcoders, ids, cfg.attribution_batch)
                else:
                    graph, active = limited_graph(model, tokenizer, transcoders, ids, max_nodes, cfg.attribution_batch)
                    score = graph_score(graph, active)
                row = {"arm": name, "corpus": corpus, "document": document, "max_nodes": max_nodes, **score.model_dump(),
                       "seconds": round(time.time() - started, 1), "prompt": tokenizer.decode(tokens)}
                with path.open("a") as file:
                    file.write(json.dumps(row) + "\n")
                print(f"[{corpus} {document}] {name}, {max_nodes} nodes: replacement {score.replacement:.3f}, "
                      f"completeness {score.completeness:.3f}, {score.active} active, {row['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
