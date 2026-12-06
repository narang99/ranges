"""KL divergence of attention patterns, p5/p95 and learned models against intact, at HumanEval/2. GPU.

    python experiments/qwen3-small-generation/overfit/attention_kl.py

- Every model reads the prompt plus the intact completion (teacher forcing), so attention is compared on the same
  text. Gates act on the MLPs only; attention changes come from what the MLPs wrote upstream.
- For each layer, head and query token, the attention pattern is a distribution over the keys up to that token.
  Saves KL(intact || model) per [layer, head, query] for the p5/p95 and learned models. Intact is the reference.
- Uses eager attention so the weights are returned; it computes the same softmax as the default kernel.
- Writes `attention_kl_HumanEval-2.safetensors` (`p5-p95`, `learned`: [layer, head, query]) and `.json` (tokens,
  position of ` return`), and prints the means. `plot_attention_kl.py` draws the heatmaps.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from capture_neurons import ARMS, target_positions
from ranges.ablation import MeanAblation, load_poles
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for

HERE = Path(__file__).parent


@torch.no_grad()
def attention(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Attention weights of every layer: [layer, head, query, key], float32."""
    out = model(input_ids=input_ids, output_attentions=True)
    return torch.stack([a[0].float() for a in out.attentions])


def kl(reference: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """KL(reference || other) over the last axis (keys). Masked keys have weight 0 in both and add nothing."""
    tiny = torch.finfo(torch.float32).tiny
    terms = reference * (reference.clamp_min(tiny).log() - other.clamp_min(tiny).log())
    return terms.sum(-1)


def main() -> None:
    problem = next(p for p in load_problems(Path("experiments/qwen3-small-generation/humaneval_first92.jsonl")) if p["task_id"] == "HumanEval/2")
    completion = json.loads((HERE / "check_HumanEval-2.json").read_text())["intact"]["completion"]
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    model.set_attn_implementation("eager")
    prompt_ids = tokenizer(problem["prompt"], add_special_tokens=False)["input_ids"]
    ids = prompt_ids + tokenizer(completion, add_special_tokens=False)["input_ids"]
    tokens = [tokenizer.decode([t]) for t in ids]
    position = target_positions(tokens, len(prompt_ids))["return"]
    input_ids = torch.tensor([ids], device=model.device)
    layers = list(range(model.config.num_hidden_layers))

    intact = attention(model, input_ids)
    rows = intact.sum(-1)
    assert torch.allclose(rows, torch.ones_like(rows), atol=1e-4), "attention rows do not sum to 1"
    out = {}
    for name, (path, low, high, replacement) in ARMS.items():
        gate = MeanAblation(load_poles(path, low, high, model.device, replacement), layers)
        with gate.applied(model, adapter):
            gated = attention(model, input_ids)
        divergence = kl(intact, gated)  # [layer, head, query]
        out[name.replace("/", "-")] = divergence.cpu()
        print(f"[{name}] mean KL {divergence.mean():.4f}; at ' return' {divergence[:, :, position].mean():.4f}; "
              f"max {divergence.max():.3f}; per layer (mean over heads and tokens): "
              + " ".join(f"{v:.3f}" for v in divergence.mean((1, 2)).tolist()))
    save_file({k: v.contiguous() for k, v in out.items()}, HERE / "attention_kl_HumanEval-2.safetensors")
    (HERE / "attention_kl_HumanEval-2.json").write_text(json.dumps({"tokens": tokens, "return_position": position,
                                                                     "prompt_tokens": len(prompt_ids)}, indent=1) + "\n")
    print(f"[saved] {len(tokens)} tokens, ' return' at {position}")


if __name__ == "__main__":
    main()
