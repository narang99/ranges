"""Direct logit attribution of the last layer's MLP neurons at HumanEval/2 ` return`, in each model. GPU.

    python experiments/qwen3-small-generation/overfit/logit_attribution.py

- Every model reads the prompt plus the intact completion (teacher forcing). At ` return` the intact model predicts
  ` number`; the p5/p95 model predicts something else (its `rival`). The metric is the logit difference
  ` number` minus rival, the same token pair for all three models.
- Layer 27 is the last layer, so neuron n's output reaches the logits only through the final RMSNorm:
      contribution_n = a_n * w_n / rms,   w_n = W_down[:, n] . (gamma * (W_U[number] - W_U[rival]))
  `a_n` is the down-projection input after any gate; `rms` is the final norm's scale at this position, held fixed.
  With `rms` fixed the contributions add up exactly to the layer-27 MLP's share of the logit difference.
- Sign: `w_n` is fixed by the weights (which way the neuron's output vector points, toward ` number` or the rival);
  `a_n` carries the input's sign. Positive contribution favours ` number`.
- Also saves the median (p50) of each neuron, so a report can give the contribution relative to the gate's
  replacement: (a_n - p50_n) * w_n / rms, which is what replacing the neuron by the median would remove.
- Writes `logit_attribution_HumanEval-2.safetensors` ([model, neuron] tensors) and the `.json` beside it, and prints
  the checks: the decomposition reproduces each model's logit difference.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from capture_neurons import ARMS, target_positions
from ranges.ablation import MeanAblation, load_poles
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path(__file__).parent
LAYER = 27


@torch.no_grad()
def run(model, adapter, input_ids: torch.Tensor, position: int, gate: MeanAblation | None) -> dict[str, torch.Tensor]:
    """Layer-27 down-projection input (after and before any gate), the final-norm input, and the logits, at one token."""
    store: dict[str, torch.Tensor] = {}

    def keep(name: str):
        def hook(_module, args):
            store[name] = args[0][0, position].float()

        return hook

    projection = adapter.writer_projection(model, LAYER, "mlp")
    with hooks([projection.register_forward_pre_hook(keep("mlp_pre"))]):
        if gate is None:
            with hooks([model.model.norm.register_forward_pre_hook(keep("final"))]):
                logits = model(input_ids=input_ids).logits[0, position].float()
            store["mlp"] = store["mlp_pre"]
        else:
            with gate.applied(model, adapter):
                with hooks([projection.register_forward_pre_hook(keep("mlp")),
                            model.model.norm.register_forward_pre_hook(keep("final"))]):
                    logits = model(input_ids=input_ids).logits[0, position].float()
    store["logits"] = logits
    return store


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
    gamma = norm.weight.float()
    unembed = model.lm_head.weight.float()
    direction = gamma * (unembed[target] - unembed[rival])  # [hidden]
    w_down = adapter.writer_projection(model, LAYER, "mlp").weight.float()  # [hidden, neuron]
    w = direction @ w_down  # [neuron]: the logit-difference write per unit of activation, before the norm scale
    median = load_file(str(ARMS["p5/p95"][0]))["p50"][LAYER].float().to(w.device)

    out, summary = {}, {"position": position, "token": tokens[position], "target": tokenizer.decode([target]),
                         "rival": tokenizer.decode([rival]), "target_id": target, "rival_id": rival, "models": {}}
    for name, r in results.items():
        x = r["final"]
        rms = torch.sqrt(x.pow(2).mean() + norm.variance_epsilon)
        contribution = r["mlp"] * w / rms
        mlp_out = w_down @ r["mlp"]
        diff = float(r["logits"][target] - r["logits"][rival])
        rebuilt = float(direction @ x / rms)
        summary["models"][name] = {
            "logit_target": float(r["logits"][target]), "logit_rival": float(r["logits"][rival]),
            "top": tokenizer.decode([int(r["logits"].argmax())]), "logit_diff": diff, "logit_diff_rebuilt": rebuilt,
            "layer27_mlp": float(contribution.sum()), "everything_else": float(direction @ (x - mlp_out) / rms),
            "rms": float(rms)}
        out[f"{name}.contribution"] = contribution.cpu()
        out[f"{name}.activation"] = r["mlp"].cpu()
        out[f"{name}.activation_pre"] = r["mlp_pre"].cpu()
        out[f"{name}.rms"] = rms[None].cpu()
        print(f"[{name}] top {summary['models'][name]['top']!r}; diff {diff:+.3f} (rebuilt {rebuilt:+.3f}); "
              f"layer-27 MLP {contribution.sum():+.3f}, rest {summary['models'][name]['everything_else']:+.3f}")
    out["w"] = w.cpu()
    out["median"] = median.cpu()
    save_file({k.replace("/", "-"): v.contiguous() for k, v in out.items()}, HERE / "logit_attribution_HumanEval-2.safetensors")
    (HERE / "logit_attribution_HumanEval-2.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[saved] {tokens[position]!r} at {position}: {summary['target']!r} vs rival {summary['rival']!r}")


if __name__ == "__main__":
    main()
