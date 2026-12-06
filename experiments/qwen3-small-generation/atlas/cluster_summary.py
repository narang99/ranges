"""Attach values to a judge's blind grouping of tail tokens. No GPU.

    uv run python experiments/qwen3-small-generation/atlas/cluster_summary.py --neuron 1940 --tail above

- Reads `cluster/<n>_<tail>_groups.json` (the judge's reply) and the hidden `cluster/<n>_<tail>_key.json`.
- Per group: size, percentile median and p10/p90 within the group, share of code, and how many members sit in each
  `--band` (default: the HumanEval/2 ` number` values of neuron 1940: intact p3.5 and learned p1.0 below, p5/p95 model
  p99.1 above). A band is `label=low:high` in percentiles; give the ones for this tail.
- Writes `cluster/<n>_<tail>_summary.md` with each group's rule and three example lines.
"""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent / "cluster"
BANDS = {"below": {"intact p3.5 (p2.5-4.5)": (2.5, 4.5), "learned p1.0 (p0.5-1.5)": (0.5, 1.5)},
         "above": {"p5/p95 model p99.1 (p98.5-99.7)": (98.5, 99.7)}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--neuron", type=int, required=True)
    parser.add_argument("--tail", choices=["below", "above"], required=True)
    parser.add_argument("--band", action="append", default=[], help="label=low:high in percentiles; repeatable")
    args = parser.parse_args()
    stem = f"{args.neuron}_{args.tail}"
    key = json.loads((HERE / f"{stem}_key.json").read_text())
    groups = [g for g in json.loads((HERE / f"{stem}_groups.json").read_text())["groups"] if g["items"]]
    lines = {line.split(". ", 1)[0]: line for line in (HERE / f"{stem}_items.md").read_text().splitlines()}

    placed = [str(i) for g in groups for i in g["items"]]
    missing, repeated = set(key) - set(placed), {i for i in placed if placed.count(i) > 1}
    bands = {b.split("=")[0]: tuple(float(x) for x in b.split("=")[1].split(":")) for b in args.band} or BANDS[args.tail]
    out = [f"# Neuron {args.neuron}, {args.tail} tail: blind grouping by one Haiku judge", "",
           f"{len(key)} random tail tokens; {len(missing)} left unplaced, {len(repeated)} placed twice.", "",
           "| group | n | percentile median [p10, p90] | code | " + " | ".join(bands) + " |",
           "| --- | ---: | --- | ---: | " + " | ".join("---:" for _ in bands) + " |"]
    for g in sorted(groups, key=lambda g: -len(g["items"])):
        members = [key[str(i)] for i in g["items"] if str(i) in key]
        p = np.array([m["percentile"] for m in members])
        code = sum(m["source"] == "code" for m in members)
        in_band = [sum(lo <= m["percentile"] <= hi for m in members) for lo, hi in bands.values()]
        out.append(f"| {g['name']} | {len(members)} | p{np.median(p):.1f} [p{np.percentile(p, 10):.1f}, p{np.percentile(p, 90):.1f}] | "
                   f"{code} | " + " | ".join(map(str, in_band)) + " |")
    total = [sum(lo <= v["percentile"] <= hi for v in key.values()) for lo, hi in bands.values()]
    out.append(f"| all | {len(key)} | | {sum(v['source'] == 'code' for v in key.values())} | " + " | ".join(map(str, total)) + " |")
    for g in sorted(groups, key=lambda g: -len(g["items"])):
        out += ["", f"## {g['name']} ({len(g['items'])})", "", g["description"], ""]
        for i in g["items"][:3]:
            m = key[str(i)]
            out.append(f"- p{m['percentile']:.1f} ({m['value']:+.3f}) {lines[str(i)].split('. ', 1)[1]}")
    (HERE / f"{stem}_summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[: 7 + len(groups)]))


if __name__ == "__main__":
    main()
