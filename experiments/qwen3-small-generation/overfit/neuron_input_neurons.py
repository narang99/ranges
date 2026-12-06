"""Which upstream MLP neurons moved one neuron's gate and up inputs, intact vs learned, at HumanEval/2 ` return`. GPU.

    python experiments/qwen3-small-generation/overfit/neuron_input_neurons.py --layer 27 --neuron 937

- Extends `neuron_input_change.py` (derivation in `neuron_input_change.md`) from layers to neurons. An MLP layer's
  output is W_down @ a, so its row splits into one row per neuron:
      row(j, n) = w_hat . W_down_j[:, n] * (a_learned - a_intact) * s,   s = (1/r_learned + 1/r_intact) / 2
  (the symmetric split). The rows of a layer add up exactly to that layer's row.
- Each neuron's change splits again, using the learned model's values before and after its gate:
  - `gate`: after minus before the gate, the learned gate's own replacement (zero for kept neurons);
  - `drift`: before the gate minus intact, from changes further upstream.
- A neuron is `replaced` if the learned gate replaced it at this token (its value before the gate lies strictly
  between the gate's lo and hi), else `kept`.
- Reads `neurons_HumanEval-2.safetensors` (from `capture_neurons.py`) and the rms values in
  `neuron_input_change_HumanEval-2_L<layer>_<neuron>_learned.json`. Writes
  `neuron_input_neurons_HumanEval-2_L<layer>_<neuron>.safetensors` ([half, layer, neuron] rows) and prints summaries.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from capture_neurons import ARMS
from ranges.config import Qwen3Model
from ranges.models import adapter_for

HERE = Path(__file__).parent
POSITION = 0  # index of ' return' in the saved [position, layer, neuron] tensors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--neuron", type=int, default=937)
    args = parser.parse_args()
    meta = json.loads((HERE / "neurons_HumanEval-2.json").read_text())
    assert list(meta["positions"])[POSITION] == "return"
    saved = load_file(str(HERE / "neurons_HumanEval-2.safetensors"))
    layer_change = json.loads((HERE / f"neuron_input_change_HumanEval-2_L{args.layer}_{args.neuron}_learned.json").read_text())
    upstream = list(range(args.layer))
    intact = saved["intact.mlp"][POSITION, upstream]  # [layer, neuron]
    after = saved["learned.mlp"][POSITION, upstream]
    before = saved["learned.mlp_pre"][POSITION, upstream]
    thresholds = load_file(str(ARMS["learned"][0]))
    replaced = (before > thresholds["lo"][upstream]) & (before < thresholds["hi"][upstream])

    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, _ = adapter.load("cuda")
    scale = 0.5 * (1 / layer_change["rms_model"] + 1 / layer_change["rms_intact"])
    target = model.model.layers[args.layer]
    gamma = target.post_attention_layernorm.weight.float().cpu()
    w_down = torch.stack([adapter.writer_projection(model, j, "mlp").weight.float().cpu() for j in upstream])  # [layer, hidden, neuron]

    out = {"replaced": replaced}
    for half, projection in (("gate", target.mlp.gate_proj), ("up", target.mlp.up_proj)):
        w_hat = gamma * projection.weight[args.neuron].float().cpu()
        reach = torch.einsum("h,lhn->ln", w_hat, w_down) * scale  # [layer, neuron]: input change per unit of value change
        rows = reach * (after - intact)
        for j in upstream:
            expected = layer_change["halves"][half]["splits"]["symmetric"]["rows"][f"mlp {j}"]
            assert abs(float(rows[j].sum()) - expected) < 1e-3, (half, j, float(rows[j].sum()), expected)
        out[f"{half}.row"] = rows
        out[f"{half}.gate_part"] = reach * (after - before)
        out[f"{half}.drift_part"] = reach * (before - intact)
        total = float(rows.sum())
        print(f"[{half}] all upstream MLP neurons {total:+.3f} = learned gate's replacements "
              f"{out[f'{half}.gate_part'].sum():+.3f} + drift {out[f'{half}.drift_part'].sum():+.3f}")
    save_file({k: v.contiguous() for k, v in out.items()}, HERE / f"neuron_input_neurons_HumanEval-2_L{args.layer}_{args.neuron}.safetensors")
    print("[saved]")


if __name__ == "__main__":
    main()
