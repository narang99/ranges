"""Per-writer detail for one kept target neuron in the intact model, at one HumanEval/2 token. GPU.

    python experiments/qwen3-small-generation/overfit/writer_detail.py --layer 27 --neuron 937 --token return

- Same decomposition as `mlp_writer_share.py`: upstream MLP neuron m of layer j < `layer` adds a_m * reach_m to the
  target's gate (or up) input, reach_m = w_hat . W_down_j[:, m] / r.
- Saves, per upstream neuron [layer, neuron]: the intact value a, reach for gate and up, and the target's inputs, so
  the spread of contributions can be studied without a GPU (percentiles, bands, binning in `writer_spread.py`).
- Writes `writer_detail_HumanEval-2_L<layer>_<neuron>_<token>.safetensors`.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from capture_neurons import target_positions
from mlp_writer_share import capture
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for

HERE = Path(__file__).parent


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--neuron", type=int, default=937)
    parser.add_argument("--token", choices=["return", "number"], default="return")
    args = parser.parse_args()
    problem = next(p for p in load_problems(Path("experiments/qwen3-small-generation/humaneval_first92.jsonl")) if p["task_id"] == "HumanEval/2")
    completion = json.loads((HERE / "check_HumanEval-2.json").read_text())["intact"]["completion"]
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    prompt_ids = tokenizer(problem["prompt"], add_special_tokens=False)["input_ids"]
    ids = prompt_ids + tokenizer(completion, add_special_tokens=False)["input_ids"]
    tokens = [tokenizer.decode([t]) for t in ids]
    at = target_positions(tokens, len(prompt_ids))[args.token]
    c = capture(model, adapter, torch.tensor([ids[: at + 1]], device=model.device), [at])

    block = model.model.layers[args.layer]
    norm = block.post_attention_layernorm
    stream = c["stream"][args.layer, 0]
    r = torch.sqrt(stream.pow(2).mean() + norm.variance_epsilon)
    w_down = torch.stack([adapter.writer_projection(model, j, "mlp").weight.float() for j in range(args.layer)])
    out = {"value": c["mlp"][: args.layer, 0].cpu(), "target_value": c["mlp"][args.layer, 0, args.neuron].cpu()[None]}
    for half, projection in (("gate", block.mlp.gate_proj), ("up", block.mlp.up_proj)):
        w_hat = norm.weight.float() * projection.weight[args.neuron].float()
        out[f"reach_{half}"] = (torch.einsum("h,lhn->ln", w_hat, w_down) / r).cpu()
        out[f"input_{half}"] = (w_hat @ stream / r).cpu()[None]
    name = f"writer_detail_HumanEval-2_L{args.layer}_{args.neuron}_{args.token}.safetensors"
    save_file({k: v.contiguous() for k, v in out.items()}, HERE / name)
    print(f"[saved] {name}: target value {float(out['target_value'][0]):+.3f}, gate input {float(out['input_gate'][0]):+.3f}, "
          f"up input {float(out['input_up'][0]):+.3f}")


if __name__ == "__main__":
    main()
