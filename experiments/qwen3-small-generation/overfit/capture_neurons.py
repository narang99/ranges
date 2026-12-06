"""Capture every layer's MLP neurons at chosen tokens, intact and under each band arm. GPU.

    python experiments/qwen3-small-generation/overfit/capture_neurons.py

- Text: HumanEval/2's prompt followed by the intact completion `    return number - int(number)`. Every model reads
  this same text (teacher forcing), so differences come only from the ablation.
- Positions: the token ` return` (where the next token ` number` is predicted; p5/p95 predicts something else) and
  the first completion token ` number`.
- Per layer: the input of the MLP down projection, 3072 neurons, the values the gates act on. Under a gate this is
  after the gate, i.e. what the down projection actually receives. Attention is never gated and is not captured.
- Writes `neurons_HumanEval-2.safetensors` next to this script: `<model>.mlp` as [position, layer, neuron] in
  float32, and `positions` (token indices). Token strings go to the JSON beside it.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from ranges.ablation import MeanAblation, load_poles
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path(__file__).parent
ARMS = {
    "p5/p95": (Path("runs/qwen3-0.6b-poles/thresholds.safetensors"), "p5", "p95", "p50"),
    "learned": (Path("runs/qwen3-0.6b-two-tail-overfit-humaneval2/thresholds.safetensors"), "lo", "hi", "replacement"),
}


def target_positions(tokens: list[str], completion_start: int) -> dict[str, int]:
    first_number = next(i for i in range(completion_start, len(tokens)) if tokens[i].strip() == "number")
    assert tokens[first_number - 1].strip() == "return", tokens[first_number - 1]
    return {"return": first_number - 1, "number": first_number}


@torch.no_grad()
def capture(model, adapter, input_ids: torch.Tensor, positions: list[int]) -> dict[str, torch.Tensor]:
    """Registered after any gate hook, so a pre-hook on down_proj sees the gated input."""
    layers = range(model.config.num_hidden_layers)
    store: dict[str, list] = {"mlp": [None] * len(layers)}

    def keep(kind: str, layer: int):
        def hook(_module, args):
            store[kind][layer] = args[0][0, positions].float().cpu()

        return hook

    handles = [adapter.writer_projection(model, k, "mlp").register_forward_pre_hook(keep("mlp", k)) for k in layers]
    with hooks(handles):
        model(input_ids=input_ids)
    return {kind: torch.stack(values, dim=1) for kind, values in store.items()}  # [position, layer, channel]


def main() -> None:
    problem = next(p for p in load_problems(Path("experiments/qwen3-small-generation/humaneval_first92.jsonl")) if p["task_id"] == "HumanEval/2")
    completion = json.loads((HERE / "check_HumanEval-2.json").read_text())["intact"]["completion"]
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    prompt_ids = tokenizer(problem["prompt"], add_special_tokens=False)["input_ids"]
    ids = prompt_ids + tokenizer(completion, add_special_tokens=False)["input_ids"]
    tokens = [tokenizer.decode([t]) for t in ids]
    named = target_positions(tokens, len(prompt_ids))
    positions = list(named.values())
    input_ids = torch.tensor([ids], device=model.device)
    layers = list(range(model.config.num_hidden_layers))

    out = {f"intact.{kind}": v for kind, v in capture(model, adapter, input_ids, positions).items()}
    for name, (path, low, high, replacement) in ARMS.items():
        with MeanAblation(load_poles(path, low, high, model.device, replacement), layers).applied(model, adapter):
            out.update({f"{name}.{kind}": v for kind, v in capture(model, adapter, input_ids, positions).items()})
    out["positions"] = torch.tensor(positions)
    save_file({k.replace("/", "-"): v.contiguous() for k, v in out.items()}, HERE / "neurons_HumanEval-2.safetensors")
    (HERE / "neurons_HumanEval-2.json").write_text(json.dumps({"positions": named, "tokens": tokens}, indent=1) + "\n")
    print(f"[saved] positions {named}: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in out.items()))


if __name__ == "__main__":
    main()
