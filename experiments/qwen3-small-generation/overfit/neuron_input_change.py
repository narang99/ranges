"""Which upstream pieces changed one MLP neuron's gate and up inputs between two models, at HumanEval/2 ` return`. GPU.

    python experiments/qwen3-small-generation/overfit/neuron_input_change.py --layer 27 --neuron 937 --model learned

- The derivation is in `neuron_input_change.md` next to this script. In short: the MLP input is RMSNorm of the residual
  stream x = embed + attention outputs (layers <= `layer`) + MLP outputs (layers < `layer`). The change in the
  neuron's gate (or up) input between intact and `--model` splits exactly into one row per piece,
  w_hat . (piece_model - piece_intact) / r, plus one row for the change of the norm scale r.
- Three splits, all exact: scaling the pieces by the model's r, by the intact r, and their average (symmetric).
- Every model reads the prompt plus the intact completion. Gated models apply their gates at every layer, so a gated
  MLP's piece is its output after the gate.
- Checks that the stream rebuilt from the pieces matches the MLP input, and that each split adds up to the change.
- Writes `neuron_input_change_HumanEval-2_L<layer>_<neuron>_<model>.json` and prints the largest rows.
"""

import argparse
import json
from pathlib import Path

import torch

from capture_neurons import ARMS, target_positions
from ranges.ablation import MeanAblation, load_poles
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path(__file__).parent
TOP = 12


@torch.no_grad()
def pieces(model, adapter, input_ids: torch.Tensor, layer: int, position: int, gate: MeanAblation | None) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """The residual-stream pieces entering `layer`'s MLP at `position`, and that MLP's input before its norm."""
    store: dict[str, torch.Tensor] = {}

    def keep_output(name: str, first: bool):
        def hook(_module, _args, output):
            store[name] = (output[0] if first else output)[0, position].float()

        return hook

    def keep_stream(_module, args):
        store["stream"] = args[0][0, position].float()

    blocks = model.model.layers
    handles = [model.model.embed_tokens.register_forward_hook(keep_output("embed", False))]
    handles += [blocks[j].self_attn.register_forward_hook(keep_output(f"attn {j}", True)) for j in range(layer + 1)]
    handles += [blocks[j].mlp.register_forward_hook(keep_output(f"mlp {j}", False)) for j in range(layer)]
    handles.append(blocks[layer].post_attention_layernorm.register_forward_pre_hook(keep_stream))
    with hooks(handles):
        if gate is None:
            model(input_ids=input_ids)
        else:
            with gate.applied(model, adapter):
                model(input_ids=input_ids)
    stream = store.pop("stream")
    rebuilt = sum(store.values())
    gap = float((rebuilt - stream).abs().max())
    assert gap < 1e-3 * float(stream.abs().max()), f"pieces do not add up to the MLP input: {gap}"
    return store, stream


def split(w_hat: torch.Tensor, pieces_i: dict, pieces_m: dict, x_i: torch.Tensor, x_m: torch.Tensor, r_i: float, r_m: float) -> dict:
    """Rows of the change in w_hat . x / r between intact (i) and the other model (m), three ways (see the .md)."""
    g_i, g_m = float(w_hat @ x_i) / r_i, float(w_hat @ x_m) / r_m
    moved = {name: float(w_hat @ (pieces_m[name] - pieces_i[name])) for name in pieces_i}
    splits = {
        "scaled by model r": ({k: v / r_m for k, v in moved.items()}, g_i * (r_i / r_m - 1)),
        "scaled by intact r": ({k: v / r_i for k, v in moved.items()}, g_m * (1 - r_m / r_i)),
    }
    scale = 0.5 * (1 / r_m + 1 / r_i)
    splits["symmetric"] = ({k: v * scale for k, v in moved.items()}, 0.5 * (splits["scaled by model r"][1] + splits["scaled by intact r"][1]))
    out = {"intact": g_i, "model": g_m, "change": g_m - g_i, "splits": {}}
    for name, (rows, norm_row) in splits.items():
        total = sum(rows.values()) + norm_row
        assert abs(total - (g_m - g_i)) < 1e-3 * max(1.0, abs(g_m - g_i)), (name, total, g_m - g_i)
        out["splits"][name] = {"rows": rows, "norm": norm_row}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--neuron", type=int, default=937)
    parser.add_argument("--model", choices=list(ARMS), default="learned")
    args = parser.parse_args()
    problem = next(p for p in load_problems(Path("experiments/qwen3-small-generation/humaneval_first92.jsonl")) if p["task_id"] == "HumanEval/2")
    completion = json.loads((HERE / "check_HumanEval-2.json").read_text())["intact"]["completion"]
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    prompt_ids = tokenizer(problem["prompt"], add_special_tokens=False)["input_ids"]
    ids = prompt_ids + tokenizer(completion, add_special_tokens=False)["input_ids"]
    tokens = [tokenizer.decode([t]) for t in ids]
    position = target_positions(tokens, len(prompt_ids))["return"]
    input_ids = torch.tensor([ids[: position + 1]], device=model.device)
    layers = list(range(model.config.num_hidden_layers))

    pieces_i, x_i = pieces(model, adapter, input_ids, args.layer, position, None)
    path, low, high, replacement = ARMS[args.model]
    gate = MeanAblation(load_poles(path, low, high, model.device, replacement), layers)
    pieces_m, x_m = pieces(model, adapter, input_ids, args.layer, position, gate)

    norm = model.model.layers[args.layer].post_attention_layernorm
    mlp = model.model.layers[args.layer].mlp
    rms = lambda x: float(torch.sqrt(x.pow(2).mean() + norm.variance_epsilon))
    r_i, r_m = rms(x_i), rms(x_m)
    result = {"layer": args.layer, "neuron": args.neuron, "model": args.model, "position": position,
              "rms_intact": r_i, "rms_model": r_m, "halves": {}}
    for half, projection in (("gate", mlp.gate_proj), ("up", mlp.up_proj)):
        w_hat = norm.weight.float() * projection.weight[args.neuron].float()
        result["halves"][half] = split(w_hat, pieces_i, pieces_m, x_i, x_m, r_i, r_m)
        h = result["halves"][half]
        sym = h["splits"]["symmetric"]
        print(f"[{half}] intact {h['intact']:+.3f} -> {args.model} {h['model']:+.3f} (change {h['change']:+.3f}); "
              f"rms {r_i:.2f} -> {r_m:.2f}; norm row: " + ", ".join(f"{k} {v['norm']:+.3f}" for k, v in h["splits"].items()))
        ranked = sorted(sym["rows"].items(), key=lambda kv: -abs(kv[1]))[:TOP]
        print("   " + "; ".join(f"{k} {v:+.3f} ({h['splits']['scaled by model r']['rows'][k]:+.3f} / "
                                f"{h['splits']['scaled by intact r']['rows'][k]:+.3f})" for k, v in ranked))
    out = HERE / f"neuron_input_change_HumanEval-2_L{args.layer}_{args.neuron}_{args.model.replace('/', '-')}.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"[saved] {out.name}")


if __name__ == "__main__":
    main()
