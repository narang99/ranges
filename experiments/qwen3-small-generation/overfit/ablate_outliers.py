"""Intact model with every replaced-set outlier set to the median: top-10 logits at HumanEval/2 ` return`. GPU.

    python experiments/qwen3-small-generation/overfit/ablate_outliers.py

- Intact model, no gate. Text: prompt plus intact completion up to ` return` (position 81), which predicts ` number`;
  logits at a token depend only on the tokens up to it.
- Ablated set, per token and neuron, from the intact model's own values: the learned gate would replace it (strictly
  between its `lo` and `hi`) and it is an outlier of its calibration distribution (below p10 or above p90). These are
  the replaced neurons where replacing by the median is a real move.
- The mask is fixed from the intact values; ablated neurons are set to the learned gate's replacement value (median).
  Upstream changes do not re-decide the mask.
- Runs: intact; ablation at ` return` only; ablation at every token up to ` return`.
- Prints and writes the top-10 next tokens of each run (logit and probability) to `ablate_outliers_HumanEval-2.md`.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from capture_neurons import ARMS, target_positions
from ranges.artifacts import qwen3_0_6b_poles
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path(__file__).parent
TOP = 10


def capture_all(model, adapter, input_ids: torch.Tensor) -> torch.Tensor:
    """Every layer's down-projection input at every token: [layer, token, neuron]."""
    n_layers = model.config.num_hidden_layers
    store = [None] * n_layers

    def keep(layer: int):
        def hook(_module, args):
            store[layer] = args[0][0].float()

        return hook

    with torch.no_grad(), hooks([adapter.writer_projection(model, k, "mlp").register_forward_pre_hook(keep(k)) for k in range(n_layers)]):
        model(input_ids=input_ids)
    return torch.stack(store)


def logits_with_mask(model, adapter, input_ids: torch.Tensor, mask: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Last-token logits with `mask` [layer, token, neuron] entries set to `values` [layer, neuron]."""

    def replace(layer: int):
        def hook(_module, args):
            x = args[0].clone()
            m = mask[layer]
            x[0][m] = values[layer].expand_as(m)[m].to(x.dtype)
            return (x,) + args[1:]

        return hook

    n_layers = model.config.num_hidden_layers
    with torch.no_grad(), hooks([adapter.writer_projection(model, k, "mlp").register_forward_pre_hook(replace(k)) for k in range(n_layers)]):
        return model(input_ids=input_ids, logits_to_keep=1).logits[0, -1].float()


def top_table(tokenizer, logits: torch.Tensor) -> list[tuple[str, float, float]]:
    probs = torch.softmax(logits, -1)
    best = logits.topk(TOP).indices.tolist()
    return [(tokenizer.decode([t]), float(logits[t]), float(probs[t])) for t in best]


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
    input_ids = torch.tensor([ids[: position + 1]], device=model.device)

    activation = capture_all(model, adapter, input_ids)  # [layer, token, neuron]
    path, low, high, replacement = ARMS["learned"]
    gate = {k: v.float().to(model.device) for k, v in load_file(str(path)).items()}
    grid = load_file(str(qwen3_0_6b_poles() / "percentiles.safetensors"))
    levels = grid["levels"].tolist()
    assert gate["layers"].tolist() == grid["layers"].tolist() == list(range(activation.shape[0]))
    p10 = grid["values"][levels.index(10.0)].float().to(model.device)[:, None]  # [layer, 1, neuron]
    p90 = grid["values"][levels.index(90.0)].float().to(model.device)[:, None]
    replaced = (activation > gate[low][:, None]) & (activation < gate[high][:, None])
    outlier = (activation < p10) | (activation > p90)
    every_token = replaced & outlier
    this_token = torch.zeros_like(every_token)
    this_token[:, position] = every_token[:, position]

    no_mask = torch.zeros_like(every_token)
    runs = {
        "intact": no_mask,
        f"ablate at ' return' only ({int(this_token.sum())} neuron values)": this_token,
        f"ablate at every token ({int(every_token.sum())} neuron values over {position + 1} tokens)": every_token,
    }
    tables = {}
    for name, mask in runs.items():
        logits = logits_with_mask(model, adapter, input_ids, mask, gate[replacement])
        tables[name] = top_table(tokenizer, logits)
        print(f"[{name}] top {tables[name][0][0]!r}; ' number' logit {logits[target]:+.3f} "
              f"prob {torch.softmax(logits, -1)[target]:.4f}")

    lines = [f"# Replaced-set outliers set to the median, intact model, HumanEval/2 {tokens[position]!r} (token {position})", "",
             "Ablated: neurons the learned gate would replace at that token (between its lo and hi) whose intact value is "
             "below p10 or above p90, set to the gate's replacement value (median). Mask fixed from intact values.", ""]
    names = list(tables)
    lines.append("| rank | " + " | ".join(names) + " |")
    lines.append("| ---: | " + " | ".join("---" for _ in names) + " |")
    for rank in range(TOP):
        cells = [f"{tables[n][rank][0]!r} {tables[n][rank][1]:+.2f} ({tables[n][rank][2]:.3f})" for n in names]
        lines.append(f"| {rank + 1} | " + " | ".join(cells) + " |")
    out = HERE / "ablate_outliers_HumanEval-2.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
