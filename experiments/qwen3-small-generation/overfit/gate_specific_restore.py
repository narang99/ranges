"""Test 2b: does S hurt the learned model because of its drifted values? Plus a random-undo control. GPU.

    python experiments/qwen3-small-generation/overfit/gate_specific_restore.py

Follows `gate_specific.py` (tests 1 and 2). S: cells the learned gate replaces while they sit below p5 or above p95.
In test 2, leaving S alone in the learned model (S keeps its own, drifted values) raised the completion KL to intact
from 0.024 to 0.142. Here, every run is the learned gate with some of its replacements undone, and the undone cells get
either their own value in this run (`own`) or their value in the intact model (`intact`):

- `S (runtime), own`: test 2 again. S decided on this run's values (inside the learned band, outside p5-p95).
- `S (runtime), intact`: test 2b. Same cells, set to their intact values.
- `S (fixed from intact), intact`: S as in test 1 (decided on intact values, fixed), set to intact values.
- `random, own` / `random, intact`: control. Undo a random share of the learned gate's replacements, per layer the
  same share as S has of the learned band in the intact model, 3 draws. Says whether undoing *any* part of an
  optimized gate costs this much.

Metric as in `gate_specific.py`: mean KL(intact || run) over the completion, KL and p(' number') at ' return'.
Writes `gate_specific_restore_HumanEval-2.md`.
"""

import json
from pathlib import Path

import torch

from capture_neurons import ARMS, target_positions
from gate_specific import capture_all
from ranges.ablation import load_poles
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path(__file__).parent
DRAWS = 3


def gated_logits(model, adapter, input_ids, learned, poles, intact_values, undo: str, source: str,
                 fixed_mask=None, share=None, generator=None) -> torch.Tensor:
    """Learned gate at every layer, with the cells chosen by `undo` not replaced; they get `source` values."""
    n_layers = model.config.num_hidden_layers

    def hook_for(layer: int):
        low, high, replacement = learned.low[layer], learned.high[layer], learned.replacement[layer]
        p5, p95 = poles.low[layer], poles.high[layer]
        noise = None
        if undo == "random":
            noise = torch.rand(intact_values.shape[1:], generator=generator).to(intact_values.device)

        def hook(_module, args):
            a = args[0]
            replaced = (a > low) & (a < high)
            if undo == "runtime":
                undone = replaced & ((a < p5) | (a > p95))
            elif undo == "fixed":
                undone = fixed_mask[layer][None]
            elif undo == "random":
                undone = replaced & (noise[None] < share[layer])
            else:
                undone = torch.zeros_like(replaced)
            out = torch.where(replaced & ~undone, replacement.to(a.dtype), a)
            if source == "intact":
                out = torch.where(undone, intact_values[layer][None].to(a.dtype), out)
            return (out,) + args[1:]

        return hook

    handles = [adapter.writer_projection(model, k, "mlp").register_forward_pre_hook(hook_for(k)) for k in range(n_layers)]
    with torch.no_grad(), hooks(handles):
        return model(input_ids=input_ids).logits[0].float()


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
    device = model.device

    learned_path, low, high, replacement = ARMS["learned"]
    learned = load_poles(learned_path, low, high, device, replacement)
    poles = load_poles(ARMS["p5/p95"][0], "p5", "p95", device, "p50")
    intact_values = capture_all(model, adapter, input_ids)  # [layer, token, neuron]
    in_band = (intact_values > learned.low[:, None]) & (intact_values < learned.high[:, None])
    in_tail = (intact_values < poles.low[:, None]) | (intact_values > poles.high[:, None])
    fixed_s = in_band & in_tail
    share = (fixed_s.sum((1, 2)).float() / in_band.sum((1, 2)).clamp_min(1).float()).tolist()

    with torch.no_grad():
        intact_logits = model(input_ids=input_ids).logits[0].float()
    span = list(range(position, len(ids) - 1))
    reference = torch.log_softmax(intact_logits[span], -1)
    target = ids[position + 1]

    def score(logits: torch.Tensor) -> tuple[float, float, float, str]:
        logp = torch.log_softmax(logits[span], -1)
        kl = (reference.exp() * (reference - logp)).sum(-1)
        at = torch.softmax(logits[position], -1)
        return float(kl.mean()), float(kl[0]), float(at[target]), tokenizer.decode([int(logits[position].argmax())])

    common = dict(model=model, adapter=adapter, input_ids=input_ids, learned=learned, poles=poles, intact_values=intact_values)
    rows = {
        "learned (nothing undone)": [score(gated_logits(**common, undo="none", source="own"))],
        "S (runtime), own values: test 2": [score(gated_logits(**common, undo="runtime", source="own"))],
        "S (runtime), intact values: test 2b": [score(gated_logits(**common, undo="runtime", source="intact"))],
        "S (fixed from intact), intact values": [score(gated_logits(**common, undo="fixed", source="intact", fixed_mask=fixed_s))],
    }
    for source in ("own", "intact"):
        draws = []
        for seed in range(DRAWS):
            generator = torch.Generator().manual_seed(seed)
            draws.append(score(gated_logits(**common, undo="random", source=source, share=share, generator=generator)))
        rows[f"random, {source} values ({DRAWS} draws)"] = draws

    lines = ["# Test 2b and random-undo control at HumanEval/2", "",
             f"S in the intact model: {int(fixed_s.sum())} cells; share of the learned band per layer "
             f"{min(share):.3f} to {max(share):.3f}. Every run is the learned gate with some replacements undone.", "",
             "| run | mean KL(intact \\|\\| run) over the completion | KL at ' return' | p(' number') | top at ' return' |",
             "| --- | ---: | ---: | ---: | --- |"]
    for name, scores in rows.items():
        cells = [" / ".join(f"{s[i]:.4f}" if i < 2 else f"{s[i]:.3f}" for s in scores) for i in range(3)]
        lines.append(f"| {name} | {cells[0]} | {cells[1]} | {cells[2]} | {' / '.join(repr(s[3]) for s in scores)} |")
    out = HERE / "gate_specific_restore_HumanEval-2.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
