"""What in the learned model supplies the push that S used to give? At HumanEval/2's completion tokens. GPU.

    python experiments/qwen3-small-generation/overfit/s_compensation.py

Background: `gate_specific.py` and `gate_specific_restore.py`. S (cells the learned gate replaces while below p5 or
above p95, taken from intact values) is optional in the intact model but hurts the learned model when added back, even
at its intact values. So something else in the learned model must already supply S's push, and S on top doubles it.

- Every model reads the prompt plus the intact completion. At each completion token (from ` return` on), the change
  of the final residual stream, learned minus intact, is a sum of pieces: each MLP cell's change (value times its
  down-projection column) and each attention layer's change. The script checks the pieces add up.
- Pieces are grouped:
  - `S`: the S cells (their change is about median minus intact value);
  - `other replaced`: cells the learned gate replaces and would also replace on intact values, not in S;
  - `pushed into band`: replaced in the learned model, but outside the learned band on intact values;
  - `pushed out of band`: inside the band on intact values, kept in the learned model;
  - `kept drift`: kept in both, so their change is drift from upstream;
  - `attention`: every attention layer's change.
- Each group's change is read as a change of logits through the final norm (intact model's scale at that token).
  Inner products use the intact model's next-token distribution p, centred: <a, b>_p = E_p[a b] - E_p[a] E_p[b]. This
  is the metric of KL: KL(intact || intact + d) is about <d, d>_p / 2.
- `s` = minus the S group's change: the push S gave in the intact model that the learned model lost. For each other
  group g: coefficient <g, s>_p / <s, s>_p (how much of s it supplies; +1 restores it fully) and the cosine.
- Writes `s_compensation_HumanEval-2.md`.
"""

import json
from pathlib import Path

import torch

from capture_neurons import ARMS, target_positions
from ranges.ablation import MeanAblation, load_poles
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path(__file__).parent
GROUPS = ["S", "other replaced", "pushed into band", "pushed out of band", "kept drift", "attention"]


@torch.no_grad()
def capture(model, adapter, input_ids: torch.Tensor, span: list[int], gate: MeanAblation | None) -> dict[str, torch.Tensor]:
    """At the `span` tokens: MLP values before and after any gate [layer, token, neuron], attention outputs
    [layer, token, hidden], the embedding and the final-norm input [token, hidden]."""
    n_layers = model.config.num_hidden_layers
    store = {"pre": [None] * n_layers, "post": [None] * n_layers, "attn": [None] * n_layers}
    single = {}

    def keep_input(kind: str, layer: int):
        def hook(_module, args):
            store[kind][layer] = args[0][0, span].float()

        return hook

    def keep_attn(layer: int):
        def hook(_module, _args, output):
            store["attn"][layer] = output[0][0, span].float()

        return hook

    def keep_embed(_module, _args, output):
        single["embed"] = output[0, span].float()

    def keep_final(_module, args):
        single["final"] = args[0][0, span].float()

    projections = [adapter.writer_projection(model, k, "mlp") for k in range(n_layers)]
    first = [projections[k].register_forward_pre_hook(keep_input("pre", k)) for k in range(n_layers)]
    first += [model.model.layers[k].self_attn.register_forward_hook(keep_attn(k)) for k in range(n_layers)]
    first += [model.model.embed_tokens.register_forward_hook(keep_embed), model.model.norm.register_forward_pre_hook(keep_final)]
    with hooks(first):
        if gate is None:
            model(input_ids=input_ids)
            store["post"] = store["pre"]
        else:
            with gate.applied(model, adapter):  # registered after `first`, so `pre` sees the value before the gate
                with hooks([projections[k].register_forward_pre_hook(keep_input("post", k)) for k in range(n_layers)]):
                    model(input_ids=input_ids)
    out = {k: torch.stack(v) for k, v in store.items()}
    out.update(single)
    return out


def main() -> None:
    problem = next(p for p in load_problems(Path("experiments/qwen3-small-generation/humaneval_first92.jsonl")) if p["task_id"] == "HumanEval/2")
    completion = json.loads((HERE / "check_HumanEval-2.json").read_text())["intact"]["completion"]
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    prompt_ids = tokenizer(problem["prompt"], add_special_tokens=False)["input_ids"]
    ids = prompt_ids + tokenizer(completion, add_special_tokens=False)["input_ids"]
    tokens = [tokenizer.decode([t]) for t in ids]
    position = target_positions(tokens, len(prompt_ids))["return"]
    span = list(range(position, len(ids) - 1))
    input_ids = torch.tensor([ids], device=model.device)
    layers = list(range(model.config.num_hidden_layers))
    device = model.device

    learned_path, low, high, replacement = ARMS["learned"]
    learned = load_poles(learned_path, low, high, device, replacement)
    poles = load_poles(ARMS["p5/p95"][0], "p5", "p95", device, "p50")
    intact = capture(model, adapter, input_ids, span, None)
    gated = capture(model, adapter, input_ids, span, MeanAblation(learned, layers))
    with torch.no_grad():
        intact_logits = model(input_ids=input_ids).logits[0, span].float()

    lo, hi = learned.low[:, None], learned.high[:, None]
    band_intact = (intact["pre"] > lo) & (intact["pre"] < hi)
    band_learned = (gated["pre"] > lo) & (gated["pre"] < hi)  # what the learned gate actually replaced
    in_tail = (intact["pre"] < poles.low[:, None]) | (intact["pre"] > poles.high[:, None])
    s_cells = band_intact & in_tail
    masks = {
        "S": s_cells,
        "other replaced": band_intact & band_learned & ~s_cells,
        "pushed into band": ~band_intact & band_learned,
        "pushed out of band": band_intact & ~band_learned & ~s_cells,
        "kept drift": ~band_intact & ~band_learned,
    }
    cover = sum(m.int() for m in masks.values())
    assert bool((cover == 1).all()), "groups must split the cells exactly"

    w_down = torch.stack([adapter.writer_projection(model, k, "mlp").weight.float() for k in layers])  # [layer, hidden, neuron]
    change = gated["post"] - intact["post"]  # [layer, token, neuron]
    vectors = {name: torch.einsum("lhn,ltn->th", w_down, change * m) for name, m in masks.items()}  # [token, hidden]
    vectors["attention"] = (gated["attn"] - intact["attn"]).sum(0)
    total = gated["final"] - intact["final"]
    gap = float((sum(vectors.values()) + (gated["embed"] - intact["embed"]) - total).abs().max())
    assert gap < 1e-2, f"pieces do not add up to the change of the final residual: {gap}"

    norm = model.model.norm
    rms = torch.sqrt(intact["final"].pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)  # [token, 1]
    readout = model.lm_head.weight.float() * norm.weight.float()  # [vocab, hidden]
    p = torch.softmax(intact_logits, -1)  # [token, vocab]

    def logits_of(v: torch.Tensor) -> torch.Tensor:
        return (v / rms) @ readout.T  # [token, vocab]

    def inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # per token, KL metric under p
        return (p * a * b).sum(-1) - (p * a).sum(-1) * (p * b).sum(-1)

    logit_change = {name: logits_of(v) for name, v in vectors.items()}
    s = -logit_change["S"]
    ss = inner(s, s)
    rest = sum(logit_change[g] for g in GROUPS[1:])
    lines = ["# What supplies S's push in the learned model (HumanEval/2 completion tokens)", "",
             f"S has {int(s_cells.sum())} cells at these {len(span)} tokens. s = the push S gave in the intact model "
             "that the learned model lost (minus the S cells' change), read as logits. Coefficient: how much of s a "
             "group supplies (+1 restores it fully). Inner products in the KL metric of the intact distribution. "
             "Pieces add up to the change of the final residual (max gap {:.1e}).".format(gap), "",
             "| token | <s,s>/2 (KL S alone would cost) | " + " | ".join(GROUPS[1:]) + " | all others | "
             "KL-size of learned minus intact |", "| --- | ---: | " + " | ".join("---:" for _ in GROUPS) + " | ---: |"]
    for t, at in enumerate(span):
        coef = [float(inner(logit_change[g], s)[t] / ss[t]) for g in GROUPS[1:]]
        whole = sum(logit_change.values())
        lines.append(f"| {tokens[at]!r} -> {tokens[at + 1]!r} | {ss[t] / 2:.4f} | " + " | ".join(f"{c:+.2f}" for c in coef)
                     + f" | {float(inner(rest, s)[t] / ss[t]):+.2f} | {inner(whole, whole)[t] / 2:.4f} |")
    lines += ["", "Cosine with s (direction only, same metric):", "",
              "| token | " + " | ".join(GROUPS[1:]) + " |", "| --- | " + " | ".join("---:" for _ in GROUPS[1:]) + " |"]
    for t, at in enumerate(span):
        cos = [float(inner(logit_change[g], s)[t] / torch.sqrt(inner(logit_change[g], logit_change[g])[t] * ss[t]).clamp_min(1e-12)) for g in GROUPS[1:]]
        lines.append(f"| {tokens[at]!r} | " + " | ".join(f"{c:+.2f}" for c in cos) + " |")
    out = HERE / "s_compensation_HumanEval-2.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
