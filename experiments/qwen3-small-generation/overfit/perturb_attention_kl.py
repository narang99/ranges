"""Baseline for attention KL: the intact model on harmless one-word edits of the HumanEval/2 prompt. GPU.

    python experiments/qwen3-small-generation/overfit/perturb_attention_kl.py

- How much do attention patterns move when the text changes in a way that should not matter? Edits must keep the
  token count, so every query and key stays at the same position as in the original (adding a space usually changes
  the tokenization and shifts everything after it).
- Each edit swaps one word for another single token, and the script checks that exactly one token differs:
  ` Given` -> ` For`, ` can` -> ` may`, ` and` -> ` an` (fixes the prompt's "and integer part"), ` Return` -> ` Compute`.
- Intact model on original vs edited text (prompt plus intact completion): KL(original || edited) per layer, head and
  query, the same quantity as `attention_kl.py`. Queries before the edit cannot change (causal attention), so the
  edit's position is saved too.
- Writes `perturb_attention_kl_HumanEval-2.safetensors` (`<edit>`: [layer, head, query], `<edit>.position`) and prints
  each edit's mean KL, its mean over the queries after the edit, and the prediction at ` return`.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from attention_kl import attention, kl
from capture_neurons import target_positions
from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for

HERE = Path(__file__).parent
EDITS = {"Given-For": (" Given a", " For a"), "can-may": (" can be", " may be"),
         "and-an": ("    and integer", "    an integer"), "Return-Compute": (" Return the", " Compute the")}


def main() -> None:
    problem = next(p for p in load_problems(Path("experiments/qwen3-small-generation/humaneval_first92.jsonl")) if p["task_id"] == "HumanEval/2")
    completion = json.loads((HERE / "check_HumanEval-2.json").read_text())["intact"]["completion"]
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    model.set_attn_implementation("eager")

    def encode(prompt: str) -> list[int]:
        return tokenizer(prompt, add_special_tokens=False)["input_ids"] + tokenizer(completion, add_special_tokens=False)["input_ids"]

    ids = encode(problem["prompt"])
    tokens = [tokenizer.decode([t]) for t in ids]
    assert tokens == json.loads((HERE / "attention_kl_HumanEval-2.json").read_text())["tokens"]
    position = target_positions(tokens, len(tokenizer(problem["prompt"], add_special_tokens=False)["input_ids"]))["return"]
    target = ids[position + 1]
    original = attention(model, torch.tensor([ids], device=model.device))

    out = {}
    for name, (old, new) in EDITS.items():
        assert problem["prompt"].count(old) == 1, name
        edited = encode(problem["prompt"].replace(old, new))
        changed = [i for i, (a, b) in enumerate(zip(ids, edited)) if a != b]
        assert len(edited) == len(ids) and len(changed) == 1, (name, len(edited), changed)
        input_ids = torch.tensor([edited], device=model.device)
        divergence = kl(original, attention(model, input_ids))
        with torch.no_grad():
            probs = torch.softmax(model(input_ids=input_ids).logits[0, position].float(), -1)
        at = changed[0]
        out[name] = divergence.cpu()
        out[f"{name}.position"] = torch.tensor([at])
        print(f"[{name}] token {at} {tokens[at]!r} -> {tokenizer.decode([edited[at]])!r}: mean KL {divergence.mean():.4f}, "
              f"after the edit {divergence[:, :, at:].mean():.4f}, at ' return' {divergence[:, :, position].mean():.4f}; "
              f"top {tokenizer.decode([int(probs.argmax())])!r}, ' number' prob {probs[target]:.3f}")
    save_file({k: v.contiguous() for k, v in out.items()}, HERE / "perturb_attention_kl_HumanEval-2.safetensors")
    print("[saved] perturb_attention_kl_HumanEval-2.safetensors")


if __name__ == "__main__":
    main()
