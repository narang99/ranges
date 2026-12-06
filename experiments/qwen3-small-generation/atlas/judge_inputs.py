"""Inputs for Haiku judges of one neuron's tails: explanation examples and a held-out detection test. No GPU.

    uv run --with matplotlib python experiments/qwen3-small-generation/atlas/judge_inputs.py --neuron 1940

Standard auto-interp detection scoring, per tail of the gate (`below` lo, `above` hi):
- Explain: the atlas's most extreme and random examples in the tail, with values, token in ⟦ ⟧.
- Score: held-out tokens, shuffled, without values: `--held-out` random tail tokens not shown to the explainer and as
  many random tokens from the replaced middle. A judge who reads only the explanation marks which ones fire.
- Writes `judge/<n>_<tail>_explain.md`, `judge/<n>_<tail>_score.md` and the hidden key `judge/<n>_<tail>_key.json`
  (example number -> in the tail or not). `judge_score.py` grades the judge's answer against the key.
"""

import argparse
import json
import random

import torch
from neuron_report import HERE, RUN, context
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer

TAILS = {"below": "low tail (strongly negative values)", "above": "high tail (strongly positive values)"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--neuron", type=int, required=True)
    parser.add_argument("--explain", type=int, default=15, help="extreme and random examples each")
    parser.add_argument("--held-out", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    n, rng = args.neuron, random.Random(args.seed)

    atlas = load_file(str(RUN / "atlas.safetensors"))
    tokens = load_file(str(RUN / "tokens.safetensors"))
    rows = [json.loads(line) for line in (RUN / "rows.jsonl").read_text().splitlines()]
    tokenizer = AutoTokenizer.from_pretrained(json.loads((RUN / "meta.json").read_text())["model"]["name"])
    with safe_open(str(RUN / "activations.safetensors"), "pt") as f:
        column = f.get_slice("values")[:, n : n + 1].float()[:, 0]
    lo, hi = float(atlas["lo"][n]), float(atlas["hi"][n])
    member = {"below": column < lo, "between": (column > lo) & (column < hi), "above": column > hi}
    pieces: dict[int, list[str]] = {}

    def text(index: int) -> str:
        row, position = int(tokens["row"][index]), int(tokens["position"][index])
        if row not in pieces:
            pieces[row] = [tokenizer.decode([t]) for t in rows[row]["ids"]]
        source = "code" if rows[row]["source"] != "wikitext" else "prose"
        return f"[{source}] " + context(pieces[row], position, source == "code").replace("\n", " ⏎ ")

    out_dir = HERE / "judge"
    out_dir.mkdir(exist_ok=True)
    for tail, description in TAILS.items():
        shown = [int(i) for kind in ("extreme", "random") for i in atlas[f"{tail}_{kind}"][n][: args.explain].tolist() if i >= 0]
        explain = [f"# Neuron examples: {description}", "",
                   "Each line is one token (in ⟦ ⟧) where the neuron fires in this tail, with its activation. "
                   "The first group are the most extreme values, the second are random tokens from the tail.", ""]
        explain += [f"- {column[i]:+.3f}  {text(i)}" for i in shown]
        (out_dir / f"{n}_{tail}_explain.md").write_text("\n".join(explain) + "\n")

        pool_in = sorted(set(torch.nonzero(member[tail])[:, 0].tolist()) - set(shown))
        pool_out = torch.nonzero(member["between"])[:, 0].tolist()
        test = [(i, True) for i in rng.sample(pool_in, args.held_out)] + [(i, False) for i in rng.sample(pool_out, args.held_out)]
        rng.shuffle(test)
        score = ["# Held-out tokens", "", "Each numbered line is one token in ⟦ ⟧ with its context.", ""]
        score += [f"{k}. {text(i)}" for k, (i, _) in enumerate(test, 1)]
        (out_dir / f"{n}_{tail}_score.md").write_text("\n".join(score) + "\n")
        key = {str(k): {"in_tail": fires, "token": i, "value": float(column[i])} for k, (i, fires) in enumerate(test, 1)}
        (out_dir / f"{n}_{tail}_key.json").write_text(json.dumps(key, indent=1) + "\n")
        print(f"[saved] {tail}: {len(shown)} explain examples, {len(test)} held-out ({args.held_out} in the tail)")


if __name__ == "__main__":
    main()
