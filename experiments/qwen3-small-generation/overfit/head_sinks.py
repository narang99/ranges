"""Which attention heads of the intact model are sinks, at HumanEval/2. GPU.

    python experiments/qwen3-small-generation/overfit/head_sinks.py

- Intact model, prompt plus intact completion. Eager attention so the weights are returned.
- Per layer and head, over query tokens from `SKIP` on (early queries have few keys and trivially low entropy):
  - `entropy`: mean entropy of the attention over keys, divided by log(number of keys): 0 is one key, 1 is uniform.
  - `first`: mean weight on token 0.
  - `peak_key`: the key most often holding the largest weight; `peak_share`: the share of queries whose peak it is;
    `peak_weight`: the mean weight on that key.
- A sink sends most queries to the same key with most of their weight: `peak_share >= 0.8` and `peak_weight >= 0.5`.
  A head whose peak moves with the query (previous token, a matching name) is not a sink however low its entropy.
- Writes `head_sinks_HumanEval-2.safetensors` ([layer, head] tensors and `sink`) and prints the sink heads.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from ranges.benchmarks.humaneval import load_problems
from ranges.config import Qwen3Model
from ranges.models import adapter_for

HERE = Path(__file__).parent
SKIP = 5
PEAK_SHARE, PEAK_WEIGHT = 0.8, 0.5


@torch.no_grad()
def main() -> None:
    problem = next(p for p in load_problems(Path("experiments/qwen3-small-generation/humaneval_first92.jsonl")) if p["task_id"] == "HumanEval/2")
    completion = json.loads((HERE / "check_HumanEval-2.json").read_text())["intact"]["completion"]
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    model.set_attn_implementation("eager")
    ids = tokenizer(problem["prompt"] + completion, add_special_tokens=False)["input_ids"]
    expected = json.loads((HERE / "attention_kl_HumanEval-2.json").read_text())["tokens"]
    if [tokenizer.decode([t]) for t in ids] != expected:  # tokenize the same way as attention_kl.py
        ids = tokenizer(problem["prompt"], add_special_tokens=False)["input_ids"] + tokenizer(completion, add_special_tokens=False)["input_ids"]
    assert [tokenizer.decode([t]) for t in ids] == expected
    out = model(input_ids=torch.tensor([ids], device=model.device), output_attentions=True)
    weights = torch.stack([a[0].float() for a in out.attentions])[:, :, SKIP:]  # [layer, head, query, key]

    keys = torch.arange(SKIP, len(ids), device=weights.device) + 1  # keys visible to each query
    tiny = torch.finfo(torch.float32).tiny
    entropy = -(weights * weights.clamp_min(tiny).log()).sum(-1) / keys.log()
    peaks = weights.argmax(-1)  # [layer, head, query]
    peak_key = peaks.mode(-1).values
    peak_share = (peaks == peak_key[..., None]).float().mean(-1)
    peak_weight = weights.gather(-1, peak_key[..., None, None].expand(*peak_key.shape, weights.shape[2], 1))[..., 0].mean(-1)
    result = {"entropy": entropy.mean(-1), "first": weights[..., 0].mean(-1), "peak_key": peak_key,
              "peak_share": peak_share, "peak_weight": peak_weight}
    result["sink"] = (peak_share >= PEAK_SHARE) & (peak_weight >= PEAK_WEIGHT)
    save_file({k: v.cpu().contiguous() for k, v in result.items()}, HERE / "head_sinks_HumanEval-2.safetensors")

    tokens = expected
    sink = result["sink"]
    print(f"[sinks] {int(sink.sum())} of {sink.numel()} heads; per layer: " + " ".join(str(int(v)) for v in sink.sum(1)))
    keys_used = peak_key[sink].tolist()
    print("[sink keys] " + ", ".join(f"{k} {tokens[k]!r}: {keys_used.count(k)}" for k in sorted(set(keys_used))))
    print(f"[all heads] entropy median {entropy.mean(-1).median():.3f}; weight on token 0 median {result['first'].median():.3f}")


if __name__ == "__main__":
    main()
