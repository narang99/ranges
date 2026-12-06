"""Random group ablations (1, 10, 100 neurons) in the intact model at HumanEval/2 ` return`: replaced set vs kept set of the learned gate. GPU.

    python experiments/qwen3-small-generation/overfit/ablate_random.py --samples 500 --groups 1 10 100

- Intact model only, no gate. Text: prompt plus intact completion (teacher forcing); token ` return` (position 81),
  which predicts ` number`.
- Sets, from the learned gate's thresholds applied to the intact model's own values at this token:
  `replaced` (strictly between lo and hi: the gate would set it to its replacement value) and `kept` (in a tail).
- For each group size in `--groups` (1, 10, 100), draws `--samples` groups of distinct neurons uniformly from each set
  (any layer). Each ablation sets the group's down-projection inputs to the gate's replacement value (the median) at
  this token only, then runs the model on. The change includes the effect through later layers at this token; earlier
  tokens are untouched.
- Batched: one row per group plus an unablated row 0 as the baseline, all rows the same text.
- Saves per group size (`g<k>.` prefix) and sample: layers and neurons [sample, group], set, activation, replacement
  value, and the change in the ` number` logit, in the ` number` minus ` ` logit difference, and in the log-probability of ` number`. Writes
  `ablate_random_HumanEval-2.safetensors` and prints the comparison.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from capture_neurons import ARMS, target_positions
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path(__file__).parent


def ablation_hook(layer: int, position: int, layers: torch.Tensor, neurons: torch.Tensor, values: torch.Tensor):
    """Row b sets neurons `neurons[b, j]` to `values[b, j]` at `position`, for the entries whose layer is this one.
    `layers` is [row, group]; -1 marks no ablation (the baseline row)."""
    rows, slots = (layers == layer).nonzero(as_tuple=True)

    def hook(_module, args):
        if rows.numel() == 0:
            return None
        x = args[0].clone()
        x[rows, position, neurons[rows, slots]] = values[rows, slots].to(x.dtype)
        return (x,) + args[1:]

    return hook


@torch.no_grad()
def ablate(model, adapter, input_ids: torch.Tensor, position: int, layers: torch.Tensor, neurons: torch.Tensor,
           values: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Logits at `position` for each group ablation ([sample, group] tensors), the unablated logits first:
    [1 + samples, vocab]. Each batch carries an unablated row 0, checked equal across batches."""
    out = []
    n_layers = model.config.num_hidden_layers
    projections = [adapter.writer_projection(model, k, "mlp") for k in range(n_layers)]
    for start in range(0, len(layers), batch_size):
        chunk = slice(start, start + batch_size)
        size = len(layers[chunk])
        batch_layers = torch.cat([layers.new_full((1, layers.shape[1]), -1), layers[chunk]])
        batch_neurons = torch.cat([neurons.new_zeros(1, neurons.shape[1]), neurons[chunk]])
        batch_values = torch.cat([values.new_zeros(1, values.shape[1]), values[chunk]])
        handles = [projections[k].register_forward_pre_hook(
            ablation_hook(k, position, batch_layers, batch_neurons, batch_values)) for k in range(n_layers)]
        with hooks(handles):
            logits = model(input_ids=input_ids.expand(size + 1, -1), logits_to_keep=1).logits[:, -1].float()
        if start == 0:
            out.append(logits[:1])
        else:
            assert torch.allclose(logits[0], out[0][0], atol=1e-3), "baseline row changed between batches"
        out.append(logits[1:])
    return torch.cat(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=500, help="per set and group size")
    parser.add_argument("--groups", type=int, nargs="+", default=[1, 10, 100], help="neurons ablated together")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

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
    assert len(rival) == 1, rival
    rival = rival[0]
    # The logit at `position` depends only on tokens up to it (causal), so the text ends there; the last logit is it.
    input_ids = torch.tensor([ids[: position + 1]], device=model.device)
    n_layers = model.config.num_hidden_layers

    activation = torch.zeros(n_layers, model.config.intermediate_size, device=model.device)

    def keep(layer: int):
        def hook(_module, hook_args):
            activation[layer] = hook_args[0][0, position].float()

        return hook

    with hooks([adapter.writer_projection(model, k, "mlp").register_forward_pre_hook(keep(k)) for k in range(n_layers)]):
        model(input_ids=input_ids)

    path, low, high, replacement = ARMS["learned"]
    gate = {k: v.float().to(model.device) for k, v in load_file(str(path)).items()}
    assert gate["layers"].tolist() == list(range(n_layers))
    in_band = (activation > gate[low]) & (activation < gate[high])

    generator = torch.Generator().manual_seed(args.seed)
    members = {"replaced": in_band.flatten().nonzero()[:, 0].cpu(), "kept": (~in_band).flatten().nonzero()[:, 0].cpu()}
    out: dict[str, torch.Tensor] = {}
    print(f"[sets] replaced {len(members['replaced'])}, kept {len(members['kept'])}")
    for group in args.groups:
        picks = {name: torch.stack([flat[torch.randperm(len(flat), generator=generator)[:group]]
                                    for _ in range(args.samples)]) for name, flat in members.items()}
        chosen = torch.cat(list(picks.values())).to(model.device)  # [sample, group]
        layers, neurons = chosen // activation.shape[1], chosen % activation.shape[1]
        values = gate[replacement][layers, neurons]
        logits = ablate(model, adapter, input_ids, position, layers, neurons, values, args.batch_size)
        if group == 1:  # check: one ablation run alone gives the same logits as in the batch
            single = ablate(model, adapter, input_ids, position, layers[:1], neurons[:1], values[:1], 1)
            assert torch.allclose(single[1], logits[1], atol=1e-3), float((single[1] - logits[1]).abs().max())
        base = logits[0]
        logprob = torch.log_softmax(logits, dim=-1)[:, target]
        is_kept = torch.cat([torch.zeros(args.samples), torch.ones(args.samples)]).bool()
        result = {
            "layer": layers.cpu(), "neuron": neurons.cpu(), "kept": is_kept,
            "activation": activation[layers, neurons].cpu(), "replacement": values.cpu(),
            "delta_logit": (logits[1:, target] - base[target]).cpu(),
            "delta_diff": ((logits[1:, target] - logits[1:, rival]) - (base[target] - base[rival])).cpu(),
            "delta_logprob": (logprob[1:] - logprob[0]).cpu(),
            "flips": (logits[1:].argmax(-1) != target).cpu(),
        }
        out.update({f"g{group}.{k}": v for k, v in result.items()})
        if group == args.groups[0]:
            print(f"[base] {tokens[position]!r} -> {tokenizer.decode([target])!r}: logit {base[target]:+.3f}, "
                  f"diff vs ' ' {base[target] - base[rival]:+.3f}, logprob {logprob[0]:+.4f}")
        for name, mask in (("replaced", ~is_kept), ("kept", is_kept)):
            d = result["delta_logit"][mask]
            print(f"[{group} neurons, {name}] n {int(mask.sum())}: |d logit| median {d.abs().median():.4f} "
                  f"mean {d.abs().mean():.4f} p90 {d.abs().quantile(0.9):.4f} max {d.abs().max():.4f}; "
                  f"mean d logit {d.mean():+.4f}; flips {int(result['flips'][mask].sum())}")
    save_file({k: v.contiguous() for k, v in out.items()}, HERE / "ablate_random_HumanEval-2.safetensors")
    print("[saved] ablate_random_HumanEval-2.safetensors")


if __name__ == "__main__":
    main()
