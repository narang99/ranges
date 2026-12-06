"""Is the learned gate pruning or compensating? Tests 1 and 2 on its gate-specific replacements, at HumanEval/2. GPU.

    python experiments/qwen3-small-generation/overfit/gate_specific.py

- S, the gate-specific replacements: cells (token, layer, neuron) the learned gate replaces while they sit in a p5/p95
  tail (below p5 or above p95). The p5/p95 gate would keep them; the learned gate's wider band removes them.
- Test 1, necessity (intact model): set only S to the learned replacement (median), with S taken from the intact
  values and fixed. If the output does not move, S does not matter here (pruning). If it moves, the learned model must
  make up for its loss somehow.
- Test 2, add-back (learned model): run the learned gate but leave S alone. Replace only where the value lies inside
  both the learned band and p5-p95, i.e. in (max(lo, p5), min(hi, p95)). If the output gets closer to intact, removing
  S was a loss nothing made up for. If it gets worse, the learned model relies on S being gone: compensation.
- Metric, all on the same text (prompt plus intact completion, teacher forcing): KL(intact || model) of the next-token
  distribution at each completion position (from ` return` on), the log-probability of the intact completion, and
  the top 10 at ` return`.
- Runs: intact; learned; learned with S added back; p5/p95; intact with S ablated.
- Writes `gate_specific_HumanEval-2.md`.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from capture_neurons import ARMS, target_positions
from ranges.ablation import MeanAblation, Poles, load_poles
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path(__file__).parent
TOP = 10


@torch.no_grad()
def logits_of(model, adapter, input_ids: torch.Tensor, gate: MeanAblation | None = None, fixed=None) -> torch.Tensor:
    """Next-token logits at every position: [token, vocab]. `fixed` = (mask [layer, token, neuron], values [layer, neuron])."""
    handles = []
    if fixed is not None:
        mask, values = fixed

        def replace(layer: int):
            def hook(_module, args):
                x = args[0].clone()
                m = mask[layer]
                x[0][m] = values[layer].expand_as(m)[m].to(x.dtype)
                return (x,) + args[1:]

            return hook

        handles = [adapter.writer_projection(model, k, "mlp").register_forward_pre_hook(replace(k)) for k in range(mask.shape[0])]
    with hooks(handles):
        if gate is None:
            return model(input_ids=input_ids).logits[0].float()
        with gate.applied(model, adapter):
            return model(input_ids=input_ids).logits[0].float()


@torch.no_grad()
def capture_all(model, adapter, input_ids: torch.Tensor) -> torch.Tensor:
    n_layers = model.config.num_hidden_layers
    store = [None] * n_layers

    def keep(layer: int):
        def hook(_module, args):
            store[layer] = args[0][0].float()

        return hook

    with hooks([adapter.writer_projection(model, k, "mlp").register_forward_pre_hook(keep(k)) for k in range(n_layers)]):
        model(input_ids=input_ids)
    return torch.stack(store)  # [layer, token, neuron]


def main() -> None:
    problem = next(p for p in load_problems(Path("experiments/qwen3-small-generation/humaneval_first92.jsonl")) if p["task_id"] == "HumanEval/2")
    completion = json.loads((HERE / "check_HumanEval-2.json").read_text())["intact"]["completion"]
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    prompt_ids = tokenizer(problem["prompt"], add_special_tokens=False)["input_ids"]
    ids = prompt_ids + tokenizer(completion, add_special_tokens=False)["input_ids"]
    tokens = [tokenizer.decode([t]) for t in ids]
    position = target_positions(tokens, len(prompt_ids))["return"]
    input_ids = torch.tensor([ids], device=model.device)
    layers = list(range(model.config.num_hidden_layers))
    device = model.device

    learned_path, low, high, replacement = ARMS["learned"]
    learned = load_poles(learned_path, low, high, device, replacement)
    poles = load_poles(ARMS["p5/p95"][0], "p5", "p95", device, "p50")
    assert learned.layers == poles.layers == layers
    add_back = Poles(layers, torch.maximum(learned.low, poles.low), torch.minimum(learned.high, poles.high), learned.replacement)

    activation = capture_all(model, adapter, input_ids)
    in_learned_band = (activation > learned.low[:, None]) & (activation < learned.high[:, None])
    in_tail = (activation < poles.low[:, None]) | (activation > poles.high[:, None])
    gate_specific = in_learned_band & in_tail  # S, from intact values

    runs = {
        "intact": logits_of(model, adapter, input_ids),
        "learned": logits_of(model, adapter, input_ids, MeanAblation(learned, layers)),
        "learned, S added back": logits_of(model, adapter, input_ids, MeanAblation(add_back, layers)),
        "p5/p95": logits_of(model, adapter, input_ids, MeanAblation(poles, layers)),
        "intact, S ablated": logits_of(model, adapter, input_ids, fixed=(gate_specific, learned.replacement)),
    }
    # Predictions for the completion: positions from ' return' (predicts its next token) to the second-to-last token.
    span = list(range(position, len(ids) - 1))
    targets = torch.tensor(ids[position + 1 :], device=device)
    reference = torch.log_softmax(runs["intact"][span], -1)
    lines = [f"# Gate-specific replacements S at HumanEval/2: necessity (test 1) and add-back (test 2)", "",
             f"S: cells the learned gate replaces while they sit below p5 or above p95. In the intact model S has "
             f"{int(gate_specific.sum())} cells over {len(ids)} tokens ({int(gate_specific[:, position].sum())} at "
             f"' return'). Every model reads the prompt plus the intact completion.", "",
             "| run | mean KL(intact \\|\\| run) over the completion | KL at ' return' | log p(intact completion) | "
             "top at ' return' | p(' number') |", "| --- | ---: | ---: | ---: | --- | ---: |"]
    tops = {}
    for name, logits in runs.items():
        logp = torch.log_softmax(logits[span], -1)
        kl = (reference.exp() * (reference - logp)).sum(-1)
        completion_logp = float(logp.gather(-1, targets[:, None]).sum())
        at = torch.softmax(logits[position], -1)
        tops[name] = [(tokenizer.decode([t]), float(logits[position, t]), float(at[t])) for t in logits[position].topk(TOP).indices.tolist()]
        lines.append(f"| {name} | {kl.mean():.4f} | {kl[0]:.4f} | {completion_logp:+.3f} | {tops[name][0][0]!r} | "
                     f"{at[ids[position + 1]]:.3f} |")
    lines += ["", "## Top 10 at ' return' (logit, probability)", "",
              "| rank | " + " | ".join(tops) + " |", "| ---: | " + " | ".join("---" for _ in tops) + " |"]
    for rank in range(TOP):
        lines.append(f"| {rank + 1} | " + " | ".join(f"{t[rank][0]!r} {t[rank][1]:+.2f} ({t[rank][2]:.3f})" for t in tops.values()) + " |")
    out = HERE / "gate_specific_HumanEval-2.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
