"""Do a gate's own mistakes build up while it writes? KL by distance into the text. No training. GPU.

    python experiments/qwen3-sentiment-direction/rollout_kl.py

- The gated and the intact model each continue the same held-out prompts (128 tokens) for 256 tokens.
- KL(intact || gated) is read on both texts. If mistakes build up, the KL on the gated model's own text rises above the KL
  on the intact model's text as the text gets longer.
- Intervals: 1.96 x SEM over prompts, of the paired difference.
"""

import json
from pathlib import Path

import torch
from datasets import load_dataset

from ranges.ablation import MeanAblation, load_poles, position_kl
from ranges.config import Qwen3Model
from ranges.learned_bands import micro_batches
from ranges.models import adapter_for
from ranges.rollouts import continue_bands, rollout_batch, write_rollouts

GATE = Path("runs/qwen3-0.6b-mlp-open-w4-seed0/thresholds.safetensors")
POLES = Path("runs/qwen3-0.6b-start-bands/mlp.safetensors")
PYTHON = Path("runs/qwen3-0.6b-code-text/python_valid.jsonl")
OUT = Path("experiments/qwen3-sentiment-direction/qwen3-0.6b-rollout-kl.json")
PROMPT, TOKENS, PER_SOURCE = 128, 256, 48
SPANS = [(0, 32), (32, 64), (64, 128), (128, 256)]


@torch.no_grad()
def main() -> None:
    torch.manual_seed(0)
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    end, layers = tokenizer.eos_token_id, list(range(model.config.num_hidden_layers))
    trained = load_poles(GATE, "lo", "hi", "cuda", "replacement")
    bands = continue_bands(load_poles(POLES, "p5", "p95", "cuda", "p50"), trained, layers, 0.05).to("cuda")
    gate = MeanAblation(trained, layers)

    wiki = tokenizer("".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"]))["input_ids"]
    python = [tokenizer(json.loads(line)["text"])["input_ids"] for line in PYTHON.read_text().splitlines()]
    step = len(wiki) // PER_SOURCE
    sources = {
        "wikitext": [wiki[i * step : i * step + PROMPT] for i in range(PER_SOURCE)],
        "python": [ids[:PROMPT] for ids in python if len(ids) >= PROMPT][:PER_SOURCE],
    }

    def kl_table(prompts: torch.Tensor, own: bool, greedy: bool) -> torch.Tensor:
        """(prompt, generated token); NaN after an end token."""
        rows = []
        for part in prompts.split(16):
            text = write_rollouts(model, adapter, bands if own else None, part, TOKENS, len(part) if greedy else 0, end)
            for chunk in micro_batches(rollout_batch(text, PROMPT, end), 4):
                intact = model(input_ids=chunk.input_ids, logits_to_keep=TOKENS + 1).logits[:, :-1].float().log_softmax(-1)
                with gate.applied(model, adapter):
                    gated = model(input_ids=chunk.input_ids, logits_to_keep=TOKENS + 1).logits[:, :-1].float().log_softmax(-1)
                kl = torch.stack([position_kl(a, b) for a, b in zip(intact, gated)])
                rows.append(kl.masked_fill(~chunk.read[:, PROMPT - 1 : -1], float("nan")).cpu())
        return torch.cat(rows)

    out = []
    for source, windows in sources.items():
        prompts = torch.tensor(windows, device="cuda")
        for greedy in (True, False):
            own, intact = (kl_table(prompts, writer, greedy) for writer in (True, False))
            for a, b in SPANS:
                x, y = own[:, a:b].nanmean(1), intact[:, a:b].nanmean(1)
                d = (x - y)[~(x - y).isnan()]
                row = dict(source=source, greedy=greedy, tokens=f"{a + 1}-{b}", own_text=float(x.nanmean()),
                           intact_text=float(y.nanmean()), difference=float(d.mean()), interval=float(1.96 * d.std() / len(d) ** 0.5), n=len(d))
                out.append(row)
                print("[rollout-kl]", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
