"""The two halves of chosen MLP neurons at HumanEval/2 ` return`, in the three models. GPU.

    python experiments/qwen3-small-generation/overfit/gate_up.py --layer 27 --neurons 937

- A Qwen3 MLP neuron's value (the down-projection input) is `SiLU(gate) * up`, where `gate` and `up` are two linear
  projections of the same normalized MLP input. Reports both halves, SiLU(gate), and their product, per model.
- The product is the value before any gate; checked against the down-projection input captured before the gate.
- Every model reads the prompt plus the intact completion; the gated models apply their gates at every layer.
- Writes `gate_up_HumanEval-2_L<layer>.json`.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from capture_neurons import ARMS, target_positions
from ranges.ablation import MeanAblation, load_poles
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path(__file__).parent


@torch.no_grad()
def halves(model, adapter, input_ids: torch.Tensor, layer: int, position: int, neurons: list[int],
           gate: MeanAblation | None) -> dict[str, list[float]]:
    store = {}
    mlp = model.model.layers[layer].mlp

    def keep(name: str):
        def hook(_module, _args, output):
            store[name] = output[0, position, neurons].float().cpu()

        return hook

    def keep_input(_module, args):
        store["value_before_gate"] = args[0][0, position, neurons].float().cpu()

    handles = [mlp.gate_proj.register_forward_hook(keep("gate")), mlp.up_proj.register_forward_hook(keep("up")),
               mlp.down_proj.register_forward_pre_hook(keep_input)]
    with hooks(handles):  # registered before the gate's hook, so the down-projection input is seen before the gate
        if gate is None:
            model(input_ids=input_ids)
        else:
            with gate.applied(model, adapter):
                model(input_ids=input_ids)
    store["silu_gate"] = F.silu(store["gate"])
    store["product"] = store["silu_gate"] * store["up"]
    assert torch.allclose(store["product"], store["value_before_gate"], atol=1e-4), (store["product"], store["value_before_gate"])
    return {k: v.tolist() for k, v in store.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--neurons", type=int, nargs="+", default=[937])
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

    result = {"layer": args.layer, "neurons": args.neurons, "position": position, "models": {}}
    result["models"]["intact"] = halves(model, adapter, input_ids, args.layer, position, args.neurons, None)
    for name, (path, low, high, replacement) in ARMS.items():
        gate = MeanAblation(load_poles(path, low, high, model.device, replacement), layers)
        result["models"][name] = halves(model, adapter, input_ids, args.layer, position, args.neurons, gate)
    for i, n in enumerate(args.neurons):
        for name, h in result["models"].items():
            print(f"[{args.layer}.{n} {name}] gate {h['gate'][i]:+.3f}  SiLU(gate) {h['silu_gate'][i]:+.3f}  "
                  f"up {h['up'][i]:+.3f}  value {h['product'][i]:+.3f}")
    (HERE / f"gate_up_HumanEval-2_L{args.layer}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
