"""Random tail tokens of one neuron for a single judge to group by similarity, blind to values. No GPU.

    uv run --with matplotlib python experiments/qwen3-small-generation/atlas/cluster_inputs.py --neuron 1940

- Tails are the neuron's calibration p5 and p95 (WikiText-2 grid): `below` p5 and `above` p95.
- Samples `--samples` tokens uniformly from each tail over general text and code together. Uniform over tokens is
  uniform over percentile, so every part of the tail (p0 to p5, p95 to p100) is covered.
- Skips the first token of every text: it has no context and some neurons take a fixed value there (1663 reads about
  +1.29, p99.0, on every WikiText window start; 24 of its first 200 high-tail samples were window starts).
- Writes `cluster/<n>_<tail>_items.md` (numbered contexts, token in ⟦ ⟧, no values) and the hidden
  `cluster/<n>_<tail>_key.json` (number -> token index, raw value, percentile, source).
"""

import argparse
import json
import random

from neuron_report import HERE, RUN, context
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer

from ranges.artifacts import qwen3_0_6b_poles
from ranges.intervals import percentile_from_grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--neuron", type=int, required=True)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    n, rng = args.neuron, random.Random(args.seed)

    tokens = load_file(str(RUN / "tokens.safetensors"))
    rows = [json.loads(line) for line in (RUN / "rows.jsonl").read_text().splitlines()]
    meta = json.loads((RUN / "meta.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(meta["model"]["name"])
    with safe_open(str(RUN / "activations.safetensors"), "pt") as f:
        column = f.get_slice("values")[:, n : n + 1].float()[:, 0]
    grid = load_file(str(qwen3_0_6b_poles() / "percentiles.safetensors"))
    curve = grid["values"][:, grid["layers"].tolist().index(meta["layer"]), n : n + 1].float()
    pct = percentile_from_grid(grid["levels"].float(), curve, column[:, None])[:, 0]
    pieces: dict[int, list[str]] = {}

    def text(index: int) -> tuple[str, str]:
        row, position = int(tokens["row"][index]), int(tokens["position"][index])
        if row not in pieces:
            pieces[row] = [tokenizer.decode([t]) for t in rows[row]["ids"]]
        source = "code" if rows[row]["source"] != "wikitext" else "prose"
        return source, context(pieces[row], position, source == "code", limit=200).replace("\n", " ⏎ ")

    out_dir = HERE / "cluster"
    out_dir.mkdir(exist_ok=True)
    for tail, member in (("below", pct < 5), ("above", pct > 95)):
        pool = (member & (tokens["position"] > 0)).nonzero()[:, 0].tolist()
        picks = rng.sample(pool, args.samples)
        items, key = [], {}
        for k, i in enumerate(picks, 1):
            source, line = text(i)
            items.append(f"{k}. [{source}] {line}")
            key[str(k)] = {"token": i, "value": float(column[i]), "percentile": float(pct[i]), "source": source}
        (out_dir / f"{n}_{tail}_items.md").write_text("\n".join(items) + "\n")
        (out_dir / f"{n}_{tail}_key.json").write_text(json.dumps(key, indent=1) + "\n")
        print(f"[saved] {tail}: {len(picks)} of {len(pool)} tail tokens; "
              f"code {sum(v['source'] == 'code' for v in key.values())}")


if __name__ == "__main__":
    main()
