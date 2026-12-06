"""Direct logit attribution of every MLP neuron at HumanEval/2 ` return`, in each model. GPU.

    python experiments/qwen3-small-generation/overfit/logit_attribution.py

- Every model reads the prompt plus the intact completion (teacher forcing). At ` return` the intact model predicts
  ` number` (the winning token); the p5/p95 model predicts something else (`rival`).
- The residual stream entering the final norm is a sum: embedding + every attention output + every MLP output. With
  the final norm's scale `rms` held fixed, the logit of token t splits exactly into those parts:
      logit_t = (gamma * W_U[t]) . x / rms,   neuron n of layer l adds a_ln * w_ln / rms,
      w_ln = W_down_l[:, n] . (gamma * W_U[t])
  `a_ln` is the down-projection input after any gate. Signs: `w` is fixed by the weights, `a` by the input; a positive
  product raises the logit.
- This is only the direct path at this token. A neuron also acts by changing what later layers compute; DLA ignores
  that, and the further back the layer the more it misses.
- Saves for each model `[layer, neuron]` activations after and before the gate, `rms`, the attention and embedding
  parts, and the logits; plus `w_target` and `w_rival` ([layer, neuron]). `dla_report.py` builds the tables.
- Prints the check: the parts add up to each model's logit.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from capture_neurons import ARMS, target_positions
from ranges.ablation import MeanAblation, load_poles
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path(__file__).parent


@torch.no_grad()
def run(model, adapter, input_ids: torch.Tensor, position: int, gate: MeanAblation | None) -> dict[str, torch.Tensor]:
    """At one token: every layer's down-projection input after and before any gate, every attention output, the
    embedding, the final-norm input, and the logits."""
    n_layers = model.config.num_hidden_layers
    store: dict[str, list] = {"mlp": [None] * n_layers, "mlp_pre": [None] * n_layers, "attn": [None] * n_layers}
    single: dict[str, torch.Tensor] = {}

    def keep_input(name: str, layer: int):
        def hook(_module, args):
            store[name][layer] = args[0][0, position].float()

        return hook

    def keep_attention(layer: int):
        def hook(_module, _args, output):
            store["attn"][layer] = output[0][0, position].float()

        return hook

    def keep_single(name: str, is_input: bool):
        def pre_hook(_module, args):
            single[name] = args[0][0, position].float()

        def post_hook(_module, _args, output):
            single[name] = output[0, position].float()

        return pre_hook if is_input else post_hook

    projections = [adapter.writer_projection(model, k, "mlp") for k in range(n_layers)]
    before = [projections[k].register_forward_pre_hook(keep_input("mlp_pre", k)) for k in range(n_layers)]
    watch = [model.model.layers[k].self_attn.register_forward_hook(keep_attention(k)) for k in range(n_layers)]
    watch.append(model.model.norm.register_forward_pre_hook(keep_single("final", True)))
    watch.append(model.model.embed_tokens.register_forward_hook(keep_single("embed", False)))
    with hooks(before + watch):
        if gate is None:
            logits = model(input_ids=input_ids).logits[0, position].float()
            store["mlp"] = store["mlp_pre"]
        else:
            with gate.applied(model, adapter):
                with hooks([projections[k].register_forward_pre_hook(keep_input("mlp", k)) for k in range(n_layers)]):
                    logits = model(input_ids=input_ids).logits[0, position].float()
    return {"mlp": torch.stack(store["mlp"]), "mlp_pre": torch.stack(store["mlp_pre"]), "attn": torch.stack(store["attn"]),
            "embed": single["embed"], "final": single["final"], "logits": logits}


@torch.no_grad()
def main() -> None:
    problem = next(p for p in load_problems(Path("experiments/qwen3-small-generation/humaneval_first92.jsonl")) if p["task_id"] == "HumanEval/2")
    completion = json.loads((HERE / "check_HumanEval-2.json").read_text())["intact"]["completion"]
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    prompt_ids = tokenizer(problem["prompt"], add_special_tokens=False)["input_ids"]
    ids = prompt_ids + tokenizer(completion, add_special_tokens=False)["input_ids"]
    tokens = [tokenizer.decode([t]) for t in ids]
    position = target_positions(tokens, len(prompt_ids))["return"]
    target = ids[position + 1]
    input_ids = torch.tensor([ids], device=model.device)
    layers = list(range(model.config.num_hidden_layers))

    results = {"intact": run(model, adapter, input_ids, position, None)}
    for name, (path, low, high, replacement) in ARMS.items():
        gate = MeanAblation(load_poles(path, low, high, model.device, replacement), layers)
        results[name] = run(model, adapter, input_ids, position, gate)
    rival = int(results["p5/p95"]["logits"].argmax())
    assert rival != target, "p5/p95 predicts the intact token here"

    norm = model.model.norm
    readout = {"target": norm.weight.float() * model.lm_head.weight[target].float(),
               "rival": norm.weight.float() * model.lm_head.weight[rival].float()}  # [hidden]
    w_down = torch.stack([adapter.writer_projection(model, k, "mlp").weight.float() for k in layers])  # [layer, hidden, neuron]
    out = {f"w_{t}": torch.einsum("h,lhn->ln", r, w_down).cpu() for t, r in readout.items()}

    summary = {"position": position, "token": tokens[position], "target": tokenizer.decode([target]),
               "rival": tokenizer.decode([rival]), "models": {}}
    for name, r in results.items():
        x = r["final"]
        rms = torch.sqrt(x.pow(2).mean() + norm.variance_epsilon)
        mlp_out = torch.einsum("lhn,ln->lh", w_down, r["mlp"])
        residual_gap = float((r["embed"] + r["attn"].sum(0) + mlp_out.sum(0) - x).abs().max())
        record = {"top": tokenizer.decode([int(r["logits"].argmax())]), "rms": float(rms), "residual_gap": residual_gap}
        for t, token_id in (("target", target), ("rival", rival)):
            parts = {"embed": float(readout[t] @ r["embed"] / rms),
                     "attention": float((r["attn"] @ readout[t]).sum() / rms),
                     "mlp": float((mlp_out @ readout[t]).sum() / rms)}
            record[t] = {"logit": float(r["logits"][token_id]), "rebuilt": sum(parts.values()), **parts}
            out[f"{name}.attn_{t}"] = (r["attn"] @ readout[t] / rms).cpu()
        summary["models"][name] = record
        out[f"{name}.activation"] = r["mlp"].cpu()
        out[f"{name}.activation_pre"] = r["mlp_pre"].cpu()
        out[f"{name}.rms"] = rms[None].cpu()
        print(f"[{name}] top {record['top']!r}; residual gap {residual_gap:.2e}; " + "; ".join(
            f"{t} logit {record[t]['logit']:+.3f} rebuilt {record[t]['rebuilt']:+.3f} "
            f"(embed {record[t]['embed']:+.3f}, attention {record[t]['attention']:+.3f}, MLP {record[t]['mlp']:+.3f})"
            for t in ("target", "rival")))
    save_file({k.replace("/", "-"): v.contiguous() for k, v in out.items()}, HERE / "logit_attribution_HumanEval-2.safetensors")
    (HERE / "logit_attribution_HumanEval-2.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[saved] {tokens[position]!r} at {position}: winning {summary['target']!r}, rival {summary['rival']!r}")


if __name__ == "__main__":
    main()
