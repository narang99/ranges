"""Tables, noise check and plot for the layer-wise attention noising runs. Reads only saved results; loads no model.

    python experiments/qwen3-sentiment-direction/attention-layer-noising/analyze.py

- Solved: problems whose strict answer matches the intact model's saved answer, out of the 132.
- Paired change against the `intact` arm of the same run: percentage points ± 1.96 paired SEM, and an exact two-sided
  McNemar p-value on the discordant problems.
- Answer log-probability: per problem, summed log-probability of the intact model's correct answer over its token
  count; then the mean over problems.
- Share of the all-layer drop: (logp_L - logp_intact) / (logp_all - logp_intact), from the means over problems.
  The 95% interval resamples problems (2,000 bootstrap draws, seed 0).
"""

import json
import math
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from ranges.benchmarks.stats import paired_change

HERE = Path(__file__).resolve().parent
RUNS = Path("runs/attention-layer-noising")
LAYERS = [f"L{k}" for k in range(28)]


def load(tag: str, mode: str) -> list[dict]:
    path = RUNS / tag / f"{mode}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def by_arm(records: list[dict], field: str) -> dict[str, dict[str, float]]:
    table = defaultdict(dict)
    for r in records:
        table[r["arm"]][r["name"]] = r[field] / r["tokens"] if field == "logp" else r[field]
    return table


def mcnemar_p(intact: list[bool], arm: list[bool]) -> float:
    lost = sum(i and not a for i, a in zip(intact, arm))
    gained = sum(a and not i for i, a in zip(intact, arm))
    n = lost + gained
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(lost, gained) + 1)) / 2**n
    return min(1.0, 2 * tail)


def drop_share(logp: dict[str, dict[str, float]], arm: str, names: list[str]) -> float:
    def mean(arm_name: str) -> float:
        return sum(logp[arm_name][n] for n in names) / len(names)

    return (mean(arm) - mean("intact")) / (mean("all") - mean("intact"))


def bootstrap_share(logp, arm: str, names: list[str], draws: int = 2000) -> tuple[float, float]:
    rng = random.Random(0)
    shares = sorted(drop_share(logp, arm, rng.choices(names, k=len(names))) for _ in range(draws))
    return shares[int(0.025 * draws)], shares[int(0.975 * draws) - 1]


def noise_check(tags: list[str]) -> list[dict]:
    """The same arms at different decoding batch sizes: solved counts, per-problem agreement, log-prob differences."""
    main_right, main_logp = by_arm(load("main", "generate"), "right"), by_arm(load("main", "teacher"), "logp")
    rows = []
    for tag in tags:
        right, logp = by_arm(load(tag, "generate"), "right"), by_arm(load(tag, "teacher"), "logp")
        for arm in right:
            names = sorted(set(right[arm]) & set(main_right.get(arm, {})))
            if not names:
                continue
            row = dict(tag=tag, arm=arm, problems=len(names), solved_here=sum(right[arm][n] for n in names),
                       solved_main=sum(main_right[arm][n] for n in names),
                       same_outcome=sum(right[arm][n] == main_right[arm][n] for n in names))
            if arm in logp and arm in main_logp:
                row["max_logp_diff"] = max(abs(logp[arm][n] - main_logp[arm][n]) for n in logp[arm] if n in main_logp[arm])
            rows.append(row)
    return rows


def overlap(right: dict[str, dict[str, bool]], names: list[str], ranked: list[str]) -> dict:
    """Problems each layer breaks (intact arm right, layer arm wrong), and how those sets overlap."""
    broken = {arm: {n for n in names if right["intact"][n] and not right[arm][n]} for arm in LAYERS + ["all"]}
    counts = defaultdict(int)
    for arm in LAYERS:
        for n in broken[arm]:
            counts[n] += 1
    top = ranked[:5]
    jaccard = {f"{a}-{b}": round(len(broken[a] & broken[b]) / max(1, len(broken[a] | broken[b])), 2) for i, a in enumerate(top) for b in top[i + 1 :]}
    union_top = {f"top{k}": len(set().union(*(broken[a] for a in ranked[:k]))) for k in (1, 3, 5, 10)}
    any_layer = set().union(*(broken[a] for a in LAYERS))
    return dict(
        broken={a: sorted(s) for a, s in broken.items()},
        broken_by_all=len(broken["all"]),
        broken_by_any_single_layer=len(any_layer),
        broken_by_any_layer_and_all=len(any_layer & broken["all"]),
        problems_by_number_of_breaking_layers={k: sum(1 for c in counts.values() if c == k) for k in sorted(set(counts.values()))},
        union_of_top_layers=union_top,
        top5_jaccard=jaccard,
    )


def plot(solved: dict[str, int], total: int) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(range(28), [solved[a] for a in LAYERS], color="#4C78A8", width=0.75, label="intact + gated patterns in one layer")
    for arm, color, style in [("intact", "#333333", "-"), ("all", "#E45756", "--"), ("gated", "#F58518", (0, (1, 3)))]:
        label = {"intact": "intact", "all": "intact + gated patterns in all layers", "gated": "gated model"}[arm]
        ax.axhline(solved[arm], color=color, linestyle=style, linewidth=1.5, label=f"{label} ({solved[arm]})")
    ax.set_xticks(range(28))
    ax.set_xlabel("patched layer")
    ax.set_ylabel(f"GSM8K solved (of {total})")
    ax.set_ylim(0, total + 2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "solved_by_layer.png", dpi=150)


def main() -> None:
    right, logp = by_arm(load("main", "generate"), "right"), by_arm(load("main", "teacher"), "logp")
    names = sorted(right["intact"])
    assert all(set(right[a]) == set(names) for a in right), "every arm must cover the same problems"
    solved = {a: sum(right[a][n] for n in names) for a in right}
    intact = [right["intact"][n] for n in names]
    rows = []
    for arm in ["intact", "gated", "all"] + LAYERS:
        change = paired_change(intact, [right[arm][n] for n in names])
        row = dict(arm=arm, solved=solved[arm], change=round(change.change, 1), ci95=round(1.96 * change.sem, 1),
                   lost=sum(right["intact"][n] and not right[arm][n] for n in names),
                   gained=sum(right[arm][n] and not right["intact"][n] for n in names),
                   mcnemar_p=round(mcnemar_p(intact, [right[arm][n] for n in names]), 4))
        if logp:
            teacher_names = sorted(logp["intact"])
            row["answer_logp"] = round(sum(logp[arm][n] for n in teacher_names) / len(teacher_names), 4)
            if arm in LAYERS:
                low, high = bootstrap_share(logp, arm, teacher_names)
                row["drop_share"] = round(drop_share(logp, arm, teacher_names), 3)
                row["drop_share_ci95"] = [round(low, 3), round(high, 3)]
        rows.append(row)
    ranked = sorted(LAYERS, key=lambda a: solved[a])
    summary = dict(problems=len(names), arms=rows, overlap=overlap(right, names, ranked), noise_check=noise_check(["noise-chunk4"]))
    if logp:
        by_share = sorted(LAYERS, key=lambda a: -drop_share(logp, a, sorted(logp["intact"])))
        summary["sum_of_single_layer_shares"] = round(sum(drop_share(logp, a, sorted(logp["intact"])) for a in LAYERS), 3)
        summary["top_shares"] = {a: round(drop_share(logp, a, sorted(logp["intact"])), 3) for a in by_share[:6]}
    (HERE / "results.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("| Arm | Solved | Change (pts) | Lost / gained | McNemar p | Answer logp | Share of all-layer logp drop |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        share = f"{r['drop_share']:.2f} [{r['drop_share_ci95'][0]:.2f}, {r['drop_share_ci95'][1]:.2f}]" if "drop_share" in r else ""
        print(f"| {r['arm']} | {r['solved']} | {r['change']:+.1f} ± {r['ci95']:.1f} | {r['lost']} / {r['gained']} | {r['mcnemar_p']:.3g} | {r.get('answer_logp', '')} | {share} |")
    print(json.dumps({k: v for k, v in summary["overlap"].items() if k != "broken"}, indent=1))
    print(json.dumps(summary["noise_check"], indent=1))
    print({k: summary.get(k) for k in ("sum_of_single_layer_shares", "top_shares")})
    plot(solved, len(names))


if __name__ == "__main__":
    main()
