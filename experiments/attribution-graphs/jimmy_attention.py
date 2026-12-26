"""Step 3, attention: how the gate changes the attention patterns at the Jimmy divergence token.

The graphs freeze each forward pass's own attention patterns, so the gated-forward graph uses the gated patterns and the
other two use the intact ones. This compares the two sets of patterns directly.

Usage, from the repository root:
  python experiments/attribution-graphs/jimmy_attention.py --config experiments/attribution-graphs/config.yaml

- Per head: total variation distance between the intact and gated attention of the last query (the token whose next
  token diverges), 0.5 * sum over keys of |intact - gated|.
- On two contexts: the graph prompt (shortest reproducing shot subset) and the benchmark's 5-shot prompt.
Writes jimmy_attention.json to the experiment folder and the patterns to <result_dir>/attention/.
"""

import json
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from einops import reduce
from jaxtyping import Float
from safetensors.torch import save_file
from torch import Tensor

sys.path.insert(0, "scripts")
from attribution_graphs import AttributionGraphsConfig  # noqa: E402

from ranges.ablation import load_poles  # noqa: E402
from ranges.attribution_graphs import gated_forward  # noqa: E402
from ranges.config import load_run_config  # noqa: E402
from ranges.models import adapter_for  # noqa: E402

HERE = Path(__file__).parent
Patterns = Float[Tensor, "layer head query key"]


@torch.no_grad()
def attention_patterns(model, ids: list[int]) -> Patterns:
    out = model(input_ids=torch.tensor([ids], device=model.device), output_attentions=True)
    return torch.stack([layer[0] for layer in out.attentions]).float().cpu()


def head_changes(intact: Patterns, gated: Patterns, tokens: list[str], top: int = 12) -> list[dict]:
    """Heads ranked by how much their last-query attention moved, with the keys that gained or lost the most."""
    last_intact, last_gated = intact[:, :, -1], gated[:, :, -1]
    distance = reduce((last_intact - last_gated).abs(), "layer head key -> layer head", "sum") / 2
    order = distance.flatten().argsort(descending=True)[:top]
    rows = []
    for flat in order.tolist():
        layer, head = divmod(flat, distance.shape[1])
        change = last_gated[layer, head] - last_intact[layer, head]
        moved = change.abs().argsort(descending=True)[:4].tolist()
        rows.append({
            "layer": layer, "head": head, "total_variation": round(float(distance[layer, head]), 4),
            "intact_top_keys": top_keys(last_intact[layer, head], tokens),
            "gated_top_keys": top_keys(last_gated[layer, head], tokens),
            "largest_changes": [[key, repr(tokens[key]), round(float(change[key]), 4)] for key in moved],
        })
    return rows


def top_keys(row: Float[Tensor, " key"], tokens: list[str], count: int = 3) -> list:
    weights, keys = row.topk(count)
    return [[key, repr(tokens[key]), round(weight, 3)] for weight, key in zip(weights.tolist(), keys.tolist())]


def main() -> None:
    cfg = load_run_config(AttributionGraphsConfig, sys.argv[1:])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    model.set_attn_implementation("eager")
    poles = load_poles(cfg.gate.thresholds, cfg.gate.low, cfg.gate.high, model.device, cfg.gate.replacement)
    divergence = json.loads((HERE / "jimmy_divergence.json").read_text())
    contexts = {
        "graph prompt": divergence["shots"][str(divergence["graph_shots"])]["graph_tokens"],
        "5-shot prompt": divergence["shots"][divergence["full_shots"]]["graph_tokens"],
    }
    folder = cfg.result_dir / "attention"
    folder.mkdir(parents=True, exist_ok=True)
    found = {}
    for name, ids in contexts.items():
        tokens = [tokenizer.decode([token]) for token in ids]
        patterns = {}
        for arm in ("intact", "gated"):
            with gated_forward(model, adapter, poles) if arm == "gated" else nullcontext():
                patterns[arm] = attention_patterns(model, ids)
        distance = reduce((patterns["intact"][:, :, -1] - patterns["gated"][:, :, -1]).abs(), "layer head key -> layer head", "sum") / 2
        found[name] = {
            "tokens": len(ids),
            "mean_total_variation": round(float(distance.mean()), 4),
            "mean_total_variation_by_layer": [round(value, 4) for value in distance.mean(1).tolist()],
            "heads": head_changes(patterns["intact"], patterns["gated"], tokens),
        }
        slug = name.replace(" ", "_").replace("-", "")
        keep_full = len(ids) <= 200  # the whole pattern of the short prompt; only the last query of the long one
        save_file({arm: (pattern if keep_full else pattern[:, :, -1:]).contiguous() for arm, pattern in patterns.items()}
                  | {"input_ids": torch.tensor(ids)}, folder / f"{slug}.safetensors")
        print(f"[attention] {name}: {len(ids)} tokens, mean TV {found[name]['mean_total_variation']}, top heads "
              f"{[(h['layer'], h['head'], h['total_variation']) for h in found[name]['heads'][:5]]}", flush=True)
    (HERE / "jimmy_attention.json").write_text(json.dumps(found, indent=2) + "\n")
    print("attention done", flush=True)


if __name__ == "__main__":
    main()
