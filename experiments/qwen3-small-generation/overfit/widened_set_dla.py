"""Direct effect on the ` number` logit of the values only the learned gate replaces, at HumanEval/2 ` return`. No GPU.

    uv run python experiments/qwen3-small-generation/overfit/widened_set_dla.py

- Widened set: values the learned gate replaces although they sit below p5 or above p95 (S in `gate_specific.py`).
- Intact model, direct path only, final-norm scale held fixed. Inputs as `dla_report.py`.
- `at own value`: the group's contribution to the logit. `removed`: what setting the group to the median takes away.
- `total size`: the sum of |removed| over single neurons, so a small net with a large total size means the parts offset.
- Writes `widened_set_dla_HumanEval-2.md`.
"""

from pathlib import Path

import torch
from dla_report import load_gate
from safetensors.torch import load_file

HERE = Path(__file__).parent


def main() -> None:
    captured = load_file(str(HERE / "logit_attribution_HumanEval-2.safetensors"))
    learned, fixed = load_gate("learned"), load_gate("p5-p95")
    value, scale = captured["intact.activation_pre"], captured["w_target"] / captured["intact.rms"]

    replaced = (value > learned["lo"]) & (value < learned["hi"])
    in_tail = (value < fixed["lo"]) | (value > fixed["hi"])
    contribution = value * scale
    removed = (value - learned["replacement"]) * scale
    groups = {
        "replaced, widened set (beyond p5/p95)": replaced & in_tail,
        "replaced, inside p5-p95": replaced & ~in_tail,
        "kept": ~replaced,
    }

    lines = [
        "# Direct effect on the ' number' logit by group (intact model, HumanEval/2 ' return')",
        "",
        "| group | neurons | at own value | removed by the median | total size of the single effects |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, mask in groups.items():
        lines.append(
            f"| {name} | {int(mask.sum())} | {contribution[mask].sum():+.3f} | {removed[mask].sum():+.3f} | "
            f"{removed[mask].abs().sum():.2f} |"
        )
    wider_low, wider_high = learned["lo"] < fixed["lo"], learned["hi"] > fixed["hi"]
    def share(mask: torch.Tensor) -> str:
        return f"{float(mask.float().mean()):.1%}"

    lines += [
        "",
        f"Neurons whose learned band is wider than p5-p95: {share(wider_low | wider_high)} on at least one side, "
        f"{share(wider_low & wider_high)} on both.",
    ]
    (HERE / "widened_set_dla_HumanEval-2.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
