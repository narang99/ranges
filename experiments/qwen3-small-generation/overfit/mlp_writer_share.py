"""What drives a kept neuron's input in the intact model: upstream MLP neurons the gate replaces vs keeps. GPU.

    python experiments/qwen3-small-generation/overfit/mlp_writer_share.py

- Intact model only, HumanEval/2 prompt plus intact completion; tokens ` return` and ` number`.
- Targets: MLP neurons whose intact value at the token is outside their learned band (the learned gate keeps them):
  937, 915, 1663 of layer 27, plus random out-of-band neurons of layer 27 and of layer 14 at each token.
- A target's gate (or up) input is w_hat . x / r (x the residual stream into its MLP, r its rms; see
  `neuron_input_change.md`). Each upstream MLP neuron m of layer j < target layer writes a_m * W_down_j[:, m], so it adds
  a_m * reach_m, reach_m = w_hat . W_down_j[:, m] / r. Exact; embedding and attention are the remaining rows.
- Each upstream neuron is labelled by its own learned band at that token: `replaced` (strictly inside) or `kept`.
- Two views per group: `raw` (a_m * reach_m) and `deviation` ((a_m - median_m) * reach_m), what replacement would
  remove; the median part is kept by any gate. Also the share of |deviation| mass and of neuron count.
- Writes `mlp_writer_share_HumanEval-2.md`.
"""

import json
from pathlib import Path

import torch

from capture_neurons import ARMS, target_positions
from ranges.ablation import load_poles
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path(__file__).parent
NAMED = [(27, 937), (27, 915), (27, 1663)]
RANDOM = {27: 20, 14: 20}
SEED = 0


@torch.no_grad()
def capture(model, adapter, input_ids: torch.Tensor, positions: list[int]) -> dict[str, torch.Tensor]:
    """MLP values [layer, position, neuron]; per layer the stream into the MLP norm, attention output, and embedding."""
    n_layers = model.config.num_hidden_layers
    store = {"mlp": [None] * n_layers, "stream": [None] * n_layers, "attn": [None] * n_layers}
    single = {}

    def keep_input(kind: str, layer: int):
        def hook(_module, args):
            store[kind][layer] = args[0][0, positions].float()

        return hook

    def keep_attn(layer: int):
        def hook(_module, _args, output):
            store["attn"][layer] = output[0][0, positions].float()

        return hook

    def keep_embed(_module, _args, output):
        single["embed"] = output[0, positions].float()

    blocks = model.model.layers
    handles = [adapter.writer_projection(model, k, "mlp").register_forward_pre_hook(keep_input("mlp", k)) for k in range(n_layers)]
    handles += [blocks[k].post_attention_layernorm.register_forward_pre_hook(keep_input("stream", k)) for k in range(n_layers)]
    handles += [blocks[k].self_attn.register_forward_hook(keep_attn(k)) for k in range(n_layers)]
    handles.append(model.model.embed_tokens.register_forward_hook(keep_embed))
    with hooks(handles):
        model(input_ids=input_ids)
    out = {k: torch.stack(v) for k, v in store.items()}
    out["embed"] = single["embed"]
    return out


def main() -> None:
    problem = next(p for p in load_problems(Path("experiments/qwen3-small-generation/humaneval_first92.jsonl")) if p["task_id"] == "HumanEval/2")
    completion = json.loads((HERE / "check_HumanEval-2.json").read_text())["intact"]["completion"]
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    prompt_ids = tokenizer(problem["prompt"], add_special_tokens=False)["input_ids"]
    ids = prompt_ids + tokenizer(completion, add_special_tokens=False)["input_ids"]
    tokens = [tokenizer.decode([t]) for t in ids]
    named_positions = target_positions(tokens, len(prompt_ids))
    positions = list(named_positions.values())
    input_ids = torch.tensor([ids[: max(positions) + 1]], device=model.device)
    layers = list(range(model.config.num_hidden_layers))

    path, low, high, replacement = ARMS["learned"]
    gate = load_poles(path, low, high, model.device, replacement)
    assert gate.layers == layers
    c = capture(model, adapter, input_ids, positions)
    replaced = (c["mlp"] > gate.low[:, None]) & (c["mlp"] < gate.high[:, None])  # [layer, position, neuron]
    w_down = [adapter.writer_projection(model, j, "mlp").weight.float() for j in layers]  # [hidden, neuron] each

    generator = torch.Generator().manual_seed(SEED)
    rows = []
    for p, (position_name, at) in enumerate(named_positions.items()):
        targets = [(layer, n, "named") for layer, n in NAMED if not replaced[layer, p, n]]
        for layer, count in RANDOM.items():
            kept = (~replaced[layer, p]).nonzero()[:, 0].cpu()
            picks = kept[torch.randperm(len(kept), generator=generator)[:count]].tolist()
            targets += [(layer, n, "random") for n in picks]
        for layer, n, kind in targets:
            block = model.model.layers[layer]
            norm = block.post_attention_layernorm
            stream = c["stream"][layer, p]
            r = float(torch.sqrt(stream.pow(2).mean() + norm.variance_epsilon))
            rebuilt = c["embed"][p] + c["attn"][: layer + 1, p].sum(0) + sum(w_down[j] @ c["mlp"][j, p] for j in range(layer))
            assert float((rebuilt - stream).abs().max()) < 1e-2 * float(stream.abs().max()), "pieces do not rebuild the stream"
            for half, projection in (("gate", block.mlp.gate_proj), ("up", block.mlp.up_proj)):
                w_hat = norm.weight.float() * projection.weight[n].float()
                reach = torch.stack([w_hat @ w_down[j] for j in range(layer)]) / r  # [upstream layer, neuron]
                values = c["mlp"][:layer, p]
                median = gate.replacement[:layer]
                rep = replaced[:layer, p]
                raw, dev = values * reach, (values - median) * reach
                total = float(w_hat @ stream) / r
                mlp_raw = float(raw.sum())
                rows.append({
                    "position": position_name, "layer": layer, "neuron": n, "kind": kind, "half": half,
                    "input": total, "mlp_raw": mlp_raw, "other": total - mlp_raw,
                    "raw_replaced": float(raw[rep].sum()), "raw_kept": float(raw[~rep].sum()),
                    "dev_replaced": float(dev[rep].sum()), "dev_kept": float(dev[~rep].sum()),
                    "dev_mass_replaced": float(dev[rep].abs().sum() / dev.abs().sum()),
                    "count_replaced": float(rep.float().mean()),
                })

    lines = ["# MLP writers of kept neurons in the intact model, by the learned gate's decision on the writers (HumanEval/2)", "",
             "Target: a neuron outside its learned band at the token. Rows: its gate or up input, split into upstream MLP "
             "neurons the learned gate would replace vs keep. `raw` = a * reach; `dev` = (a - median) * reach, what "
             "replacement would remove. `other` = embedding + attention. Shares: replaced writers' share of |dev| mass "
             "and of neuron count.", "",
             "## Named neurons", "",
             "| token | neuron | half | input | other | MLP raw: replaced / kept | MLP dev: replaced / kept | replaced share of \\|dev\\| | of count |",
             "| --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: |"]
    for row in rows:
        if row["kind"] == "named":
            lines.append(f"| {row['position']} | {row['layer']}.{row['neuron']} | {row['half']} | {row['input']:+.3f} | {row['other']:+.3f} | "
                         f"{row['raw_replaced']:+.3f} / {row['raw_kept']:+.3f} | {row['dev_replaced']:+.3f} / {row['dev_kept']:+.3f} | "
                         f"{row['dev_mass_replaced']:.2f} | {row['count_replaced']:.2f} |")
    lines += ["", "## Random kept neurons (median over targets, [p10, p90])", "",
              "| token | layer | half | n | replaced share of \\|dev\\| | of count | dev replaced | dev kept | "
              "\\|dev replaced\\| > \\|dev kept\\| |", "| --- | ---: | --- | ---: | --- | --- | --- | --- | ---: |"]

    def summary(values: list[float]) -> str:
        t = torch.tensor(values)
        return f"{t.median():.2f} [{t.quantile(0.1):.2f}, {t.quantile(0.9):.2f}]"

    for position_name in named_positions:
        for layer in RANDOM:
            for half in ("gate", "up"):
                group = [r for r in rows if r["kind"] == "random" and r["position"] == position_name and r["layer"] == layer and r["half"] == half]
                bigger = sum(abs(r["dev_replaced"]) > abs(r["dev_kept"]) for r in group)
                lines.append(f"| {position_name} | {layer} | {half} | {len(group)} | {summary([r['dev_mass_replaced'] for r in group])} | "
                             f"{summary([r['count_replaced'] for r in group])} | {summary([r['dev_replaced'] for r in group])} | "
                             f"{summary([r['dev_kept'] for r in group])} | {bigger}/{len(group)} |")
    out = HERE / "mlp_writer_share_HumanEval-2.md"
    out.write_text("\n".join(lines) + "\n")
    (HERE / "mlp_writer_share_HumanEval-2.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
