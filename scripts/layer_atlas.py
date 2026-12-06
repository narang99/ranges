"""Every neuron of one layer on general text and code, intact model: full activations and examples per gate range. GPU.

    python scripts/layer_atlas.py --config experiments/qwen3-small-generation/atlas/layer27.yaml

Writes to runs/<run_id>/:
- `rows.jsonl`: every text the model read, one per line: row, source (`wikitext` or a HumanEval task id), the full
  text, and its token ids. Sentences around any token are rebuilt from here.
- `tokens.safetensors`: per token (flattened over rows, real tokens only) its `row` and `position` in the row.
- `activations.safetensors`: `values` [token, neuron] in float16, the writer input of the layer (MLP: the
  down-projection input). About 0.7 GB for 115k tokens and 3072 neurons.
- `atlas.safetensors`, small, per neuron and per range of the gate (`below` lo, `between`, `above` hi):
  - `<range>_extreme` [neuron, examples]: token indices of the most extreme values (lowest below, highest above, and
    nearest the median between); `<range>_random` [neuron, examples]: random token indices; -1 pads a short range.
  - `count` [source, range, neuron]: tokens per range, source 0 general text and 1 code.
  - `hist` [source, neuron, bin]: tokens per percentile bin (0.5-point bins over p0 to p100 of the calibration grid).
  - `lo_pct`, `hi_pct` [neuron]: the gate's thresholds as percentiles; `lo`, `hi` raw.
"""

import json
import sys

import torch
from safetensors.torch import load_file, save_file

from ranges.ablation import load_poles
from ranges.batching import batches
from ranges.benchmarks.humaneval import load_problems
from ranges.config import LayerAtlasConfig, load_run_config
from ranges.intervals import percentile_from_grid
from ranges.models import adapter_for, hooks
from ranges.poles import collect_windows

RANGES = ("below", "between", "above")


def text_rows(cfg: LayerAtlasConfig, tokenizer) -> list[dict]:
    rows = [{"source": "wikitext", "ids": w} for w in collect_windows(cfg.text, tokenizer)]
    completions = json.loads(cfg.completions.read_text())["intact"]["samples"]
    for problem, completion in zip(load_problems(cfg.problems), completions, strict=True):
        ids = tokenizer(problem["prompt"] + completion, add_special_tokens=False)["input_ids"]
        rows.append({"source": problem["task_id"], "ids": ids})
    for i, row in enumerate(rows):
        row["row"] = i
        row["text"] = tokenizer.decode(row["ids"])
    return rows


@torch.no_grad()
def layer_values(model, adapter, rows: list[dict], cfg: LayerAtlasConfig, pad_id: int) -> torch.Tensor:
    """[token, neuron] float16 on CPU, rows in order, real tokens only."""
    out: list[torch.Tensor | None] = [None] * len(rows)
    captured = {}

    def keep(_module, args):
        captured["a"] = args[0]

    projection = adapter.writer_projection(model, cfg.layer, cfg.writer)
    with hooks([projection.register_forward_pre_hook(keep)]):
        for batch in batches([r["ids"] for r in rows], pad_id, cfg.batch_size, model.device):
            model(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
            mask = batch.attention_mask.bool()
            for j, row in enumerate(batch.index):
                out[row] = captured["a"][j][mask[j]].half().cpu()
    return torch.cat(out)


def extreme_and_random(score: torch.Tensor, member: torch.Tensor, k: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Per neuron: indices of the k highest `score` among members, and k random members. -1 pads."""
    n_tokens, n_neurons = member.shape
    masked = torch.where(member, score, torch.tensor(float("-inf")))
    top_values, top = masked.topk(min(k, n_tokens), dim=0)
    top = torch.where(torch.isfinite(top_values), top, -1).T
    noise = torch.where(member, torch.rand(member.shape, generator=generator), torch.tensor(-1.0))
    rand_values, rand = noise.topk(min(k, n_tokens), dim=0)
    rand = torch.where(rand_values >= 0, rand, -1).T
    return top.contiguous(), rand.contiguous()


def main() -> None:
    cfg = load_run_config(LayerAtlasConfig, sys.argv[1:])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    rows = text_rows(cfg, tokenizer)
    values = layer_values(model, adapter, rows, cfg, tokenizer.pad_token_id)  # [token, neuron]
    row_of = torch.cat([torch.full((len(r["ids"]),), r["row"]) for r in rows])
    position = torch.cat([torch.arange(len(r["ids"])) for r in rows])
    is_code = torch.cat([torch.full((len(r["ids"]),), r["source"] != "wikitext") for r in rows])
    print(f"[atlas] {len(rows)} rows, {len(values)} tokens ({int(is_code.sum())} code), {values.shape[1]} neurons", flush=True)

    gate = load_poles(cfg.gate.thresholds, cfg.gate.low, cfg.gate.high, "cpu", cfg.gate.replacement, cfg.writer)
    row = gate.row(cfg.layer)
    lo, hi, median = gate.low[row].float(), gate.high[row].float(), gate.replacement[row].float()
    grid_file = load_file(str(cfg.grid))
    levels, curve = grid_file["levels"].float(), grid_file["values"][:, grid_file["layers"].tolist().index(cfg.layer)].float()
    generator = torch.Generator().manual_seed(0)
    atlas = {}
    counts = []
    for name in RANGES:
        v = values.float()
        if name == "below":
            member, score = v < lo, -v
        elif name == "between":
            member, score = (v > lo) & (v < hi), -(v - median).abs()
        else:
            member, score = v > hi, v
        del v
        atlas[f"{name}_extreme"], atlas[f"{name}_random"] = extreme_and_random(score, member, cfg.examples, generator)
        counts.append(torch.stack([(member & (is_code == c)[:, None]).sum(0) for c in (False, True)]))
        del member, score
    atlas["count"] = torch.stack(counts, dim=1)  # [source, range, neuron]
    hist = torch.zeros(2, values.shape[1], 200, dtype=torch.int32)
    for start in range(0, len(values), 4096):
        chunk = values[start : start + 4096].float()
        bins = (percentile_from_grid(levels, curve, chunk) / 0.5).long().clamp(0, 199).T  # [neuron, token]
        for c in (0, 1):
            sel = bins[:, is_code[start : start + 4096] == bool(c)]
            hist[c].scatter_add_(1, sel.contiguous(), torch.ones_like(sel, dtype=torch.int32))
    atlas["hist"] = hist
    atlas["lo"], atlas["hi"] = lo, hi
    atlas["lo_pct"], atlas["hi_pct"] = (percentile_from_grid(levels, curve, t[None])[0] for t in (lo, hi))

    out = cfg.result_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / "rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({"row": r["row"], "source": r["source"], "text": r["text"], "ids": r["ids"]}) + "\n")
    save_file({"row": row_of, "position": position, "is_code": is_code}, out / "tokens.safetensors")
    save_file({"values": values.contiguous()}, out / "activations.safetensors")
    save_file({k: t.contiguous() for k, t in atlas.items()}, out / "atlas.safetensors", metadata={"layer": str(cfg.layer), "gate": cfg.gate.name})
    (out / "meta.json").write_text(cfg.model_dump_json(indent=2) + "\n")
    print(f"[saved] {out}: activations {tuple(values.shape)}, atlas {', '.join(f'{k} {tuple(t.shape)}' for k, t in atlas.items())}")


if __name__ == "__main__":
    main()
