"""Direct logit attribution of every attention head at HumanEval/2 ` return`, in the three models. GPU.

    python experiments/qwen3-small-generation/overfit/head_dla.py

- Every model reads the prompt plus the intact completion. At ` return` (position 81) the intact model predicts
  ` number`; the p5/p95 model predicts ` `.
- A layer's attention output is `o_proj(z)` with z the 16 heads' outputs side by side (128 each) and no bias, so it
  splits exactly into one term per head: `W_O[:, head] @ z_head`. Each term reaches the logits through the final norm
  (scale `rms` held fixed, as in `logit_attribution.py`).
- Two readouts:
  - `diff`: ` number` minus ` `: exact and additive.
  - `logprob`: ` number` minus the probability-weighted mean of all tokens, the first-order change in the log-probability
    of ` number`. Uses the intact model's probabilities for all three models, so the direction is the same.
- Saves per model [layer, head] contributions for both readouts, and checks that each layer's head terms add up to
  the attention output the model actually wrote.
- Writes `head_dla_HumanEval-2.safetensors` and prints totals.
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
    """At one token: each layer's o_proj input (heads side by side) and output, the final-norm input, and the logits."""
    n_layers = model.config.num_hidden_layers
    z, written = [None] * n_layers, [None] * n_layers
    single = {}

    def keep_heads(layer: int):
        def hook(_module, args, output):
            z[layer] = args[0][0, position].float()
            written[layer] = output[0, position].float()

        return hook

    def keep_final(_module, args):
        single["final"] = args[0][0, position].float()

    handles = [adapter.writer_projection(model, k, "attention").register_forward_hook(keep_heads(k)) for k in range(n_layers)]
    handles.append(model.model.norm.register_forward_pre_hook(keep_final))
    with hooks(handles):
        if gate is None:
            logits = model(input_ids=input_ids).logits[0, position].float()
        else:
            with gate.applied(model, adapter):
                logits = model(input_ids=input_ids).logits[0, position].float()
    return {"z": torch.stack(z), "written": torch.stack(written), "final": single["final"], "logits": logits}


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
    rival = tokenizer(" ", add_special_tokens=False)["input_ids"]
    assert len(rival) == 1
    rival = rival[0]
    input_ids = torch.tensor([ids], device=model.device)
    layers = list(range(model.config.num_hidden_layers))
    n_heads, head_dim = model.config.num_attention_heads, model.config.head_dim

    results = {"intact": run(model, adapter, input_ids, position, None)}
    for name, (path, low, high, replacement) in ARMS.items():
        gate = MeanAblation(load_poles(path, low, high, model.device, replacement), layers)
        results[name] = run(model, adapter, input_ids, position, gate)
    assert int(results["p5/p95"]["logits"].argmax()) == rival

    gamma = model.model.norm.weight.float()
    unembed = model.lm_head.weight.float()
    probs = torch.softmax(results["intact"]["logits"], -1)
    readouts = {"diff": gamma * (unembed[target] - unembed[rival]),
                "logprob": gamma * (unembed[target] - probs @ unembed)}  # [hidden]
    w_o = torch.stack([adapter.writer_projection(model, k, "attention").weight.float() for k in layers])  # [layer, hidden, heads*dim]
    w_o = w_o.view(len(layers), w_o.shape[1], n_heads, head_dim)

    out = {}
    for name, r in results.items():
        z = r["z"].view(len(layers), n_heads, head_dim)
        per_head = torch.einsum("lxhd,lhd->lhx", w_o, z)  # [layer, head, hidden]: each head's write
        gap = float((per_head.sum(1) - r["written"]).abs().max())
        assert gap < 1e-3, f"head terms do not add up to the attention output: {gap}"
        rms = torch.sqrt(r["final"].pow(2).mean() + model.model.norm.variance_epsilon)
        for readout, direction in readouts.items():
            out[f"{name.replace('/', '-')}.{readout}"] = (per_head @ direction / rms).cpu()
        logits = r["logits"]
        print(f"[{name}] head sum gap {gap:.1e}; all heads: diff {out[name.replace('/', '-') + '.diff'].sum():+.3f}, "
              f"logprob {out[name.replace('/', '-') + '.logprob'].sum():+.3f}; actual diff {logits[target] - logits[rival]:+.3f}, "
              f"log p(number) {torch.log_softmax(logits, -1)[target]:+.3f}")
    save_file({k: v.contiguous() for k, v in out.items()}, HERE / "head_dla_HumanEval-2.safetensors")
    print("[saved] head_dla_HumanEval-2.safetensors")


if __name__ == "__main__":
    main()
