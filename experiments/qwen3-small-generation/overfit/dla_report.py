"""Direct logit attribution of the ` number` logit at HumanEval/2 ` return`, split by what each gate replaces. No GPU.

    uv run python experiments/qwen3-small-generation/overfit/dla_report.py

- Reads `logit_attribution_HumanEval-2.*` (from `logit_attribution.py`) and both gates' thresholds.
- Neuron (layer l, n) adds `a * w / rms` to the logit: `w` from its down-projection column, the final norm weight and
  the unembedding row; `rms` the final norm's scale at this token in that model.
- A gate replaces a neuron when its value before the gate is strictly between the gate's `lo` and `hi`.
  - In the intact model: which neurons each gate *would* replace (applied to intact values), what they contribute,
    and what replacing them with the gate's value would remove ((a - replacement) * w / rms, direct path only).
  - In each gated model: the neurons it actually replaced, now contributing `replacement * w / rms`.
- Writes `dla_HumanEval-2.md` next to this script.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).parent
GATES = {
    "learned": ("runs/qwen3-0.6b-two-tail-overfit-humaneval2/thresholds.safetensors", "lo", "hi", "replacement"),
    "p5-p95": ("runs/qwen3-0.6b-poles/thresholds.safetensors", "p5", "p95", "p50"),
}


def load_gate(name: str) -> dict[str, torch.Tensor]:
    path, low, high, replacement = GATES[name]
    t = load_file(path)
    assert t["layers"].tolist() == list(range(28))
    return {"lo": t[low].float(), "hi": t[high].float(), "replacement": t[replacement].float()}


def main() -> None:
    d = load_file(str(HERE / "logit_attribution_HumanEval-2.safetensors"))
    meta = json.loads((HERE / "logit_attribution_HumanEval-2.json").read_text())
    w = d["w_target"]  # [layer, neuron]
    gates = {name: load_gate(name) for name in GATES}

    def dla(model: str) -> torch.Tensor:
        return d[f"{model}.activation"] * w / d[f"{model}.rms"]

    def replaced(model: str, gate: str) -> torch.Tensor:
        pre = d[f"{model}.activation_pre"]
        return (pre > gates[gate]["lo"]) & (pre < gates[gate]["hi"])

    lines = [f"# Direct logit attribution: {meta['target']!r} logit at HumanEval/2 {meta['token']!r} (token {meta['position']})", "",
             "Direct path only, final-norm scale held fixed. Parts add up exactly to each model's logit "
             "(embedding + attention + MLP neurons). Units are logits.", "",
             "## Whole logit, by part", "",
             "| model | top token | ` number` logit | embedding | attention | MLP neurons |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for model, r in meta["models"].items():
        t = r["target"]
        lines.append(f"| {model} | {r['top']!r} | {t['logit']:+.2f} | {t['embed']:+.2f} | {t['attention']:+.2f} | {t['mlp']:+.2f} |")

    intact = dla("intact")
    lines += ["", "## Intact model: neurons each gate would replace", "",
              "`removed` is what replacing them by the gate's value would take off the logit, direct path only.", "",
              "| gate | neurons replaced | their DLA | removed by replacing | neurons kept | kept DLA |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for gate in GATES:
        mask = replaced("intact", gate)
        removed = ((d["intact.activation"] - gates[gate]["replacement"]) * w / d["intact.rms"])[mask].sum()
        lines.append(f"| {gate} | {int(mask.sum())} | {intact[mask].sum():+.2f} | {removed:+.2f} | "
                     f"{int((~mask).sum())} | {intact[~mask].sum():+.2f} |")

    lines += ["", "## Gated models: what the replaced neurons contribute now", "",
              "| model | neurons replaced | their DLA at the replacement value | same neurons in intact | kept DLA |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for model in GATES:
        mask = replaced(model, model)
        now = dla(model)
        lines.append(f"| {model} | {int(mask.sum())} | {now[mask].sum():+.2f} | {intact[mask].sum():+.2f} | {now[~mask].sum():+.2f} |")

    learned_in_intact = replaced("intact", "learned")
    lines += ["", "## Per layer, intact model, learned gate", "",
              "| layer | replaced | their DLA | removed | kept DLA | learned model: replaced DLA | learned model: kept DLA |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    learned_now, learned_mask = dla("learned"), replaced("learned", "learned")
    removed_all = (d["intact.activation"] - gates["learned"]["replacement"]) * w / d["intact.rms"]
    for layer in range(28):
        m, lm = learned_in_intact[layer], learned_mask[layer]
        lines.append(f"| {layer} | {int(m.sum())} | {intact[layer][m].sum():+.3f} | {removed_all[layer][m].sum():+.3f} | "
                     f"{intact[layer][~m].sum():+.3f} | {learned_now[layer][lm].sum():+.3f} | {learned_now[layer][~lm].sum():+.3f} |")

    flat = intact.flatten()
    top = flat.abs().argsort(descending=True)[:20].tolist()
    lines += ["", "## Top 20 intact neurons by |DLA|", "",
              "| layer | neuron | intact DLA | learned gate replaces it in intact? | learned model DLA | p5/p95 model DLA |",
              "| ---: | ---: | ---: | --- | ---: | ---: |"]
    p5p95_now = dla("p5-p95")
    for i in top:
        layer, n = divmod(i, w.shape[1])
        lines.append(f"| {layer} | {n} | {flat[i]:+.3f} | {'yes' if learned_in_intact[layer, n] else 'no'} | "
                     f"{learned_now[layer, n]:+.3f} | {p5p95_now[layer, n]:+.3f} |")
    out = HERE / "dla_HumanEval-2.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
