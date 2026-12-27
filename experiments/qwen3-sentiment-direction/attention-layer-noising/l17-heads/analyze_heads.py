"""Per-head noising in layer 17: tables, overlap, pattern statistics, sample prompts and heatmaps. Loads no model.

    python experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/analyze_heads.py

- Readouts as in ../analyze.py: solved out of 132 with an exact McNemar p against `intact`, and the mean change in
  the per-token log-probability of the intact model's answer (teacher forcing), with a 95% bootstrap interval.
- Overlap: problems each head loses that the all-heads arm `L17` also loses; the sum of single-head losses against
  the all-heads loss; the union over heads.
- Pattern statistics come from `patterns.py` (each model's own patterns on prompt + intact answer).
- Sample prompts: one lost by `L17`, one lost by some single head but not by `L17` (if any), one never lost by any arm.
  Shortest question among the candidates, so the heatmaps stay readable.
- Heads shown: the three with the most lost problems (ties broken by logp change), and the head that loses the
  fewest (ties broken by the smallest logp change).
"""

import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze import by_arm, load, mcnemar_p  # noqa: E402  (shared readers of the noising runs)

RUNS = Path("runs/attention-layer-noising/l17-heads")
HEADS = [f"L17H{h}" for h in range(16)]
STAT_KEYS = ["entropy", "sink", "previous", "self", "digits", "examples", "question", "answer", "distance"]


def logp_change(logp, arm: str, names: list[str], draws: int = 2000) -> tuple[float, float, float]:
    diffs = [logp[arm][n] - logp["intact"][n] for n in names]
    rng = random.Random(0)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(draws))
    return sum(diffs) / len(diffs), means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def head_table(right, logp, names) -> tuple[list[dict], dict]:
    intact = [right["intact"][n] for n in names]
    lost = {arm: {n for n in names if right["intact"][n] and not right[arm][n]} for arm in ["L17"] + HEADS}
    rows = []
    for arm in ["intact", "L17"] + HEADS:
        row = dict(arm=arm, solved=sum(right[arm][n] for n in names), mcnemar_p=round(mcnemar_p(intact, [right[arm][n] for n in names]), 4))
        if arm != "intact":
            row |= dict(lost=len(lost[arm]), gained=sum(right[arm][n] and not right["intact"][n] for n in names),
                        lost_also_by_L17=len(lost[arm] & lost["L17"]))
        if logp:
            mean, low, high = logp_change(logp, arm, sorted(logp["intact"]))
            row |= dict(logp_change=round(mean, 4), logp_change_ci95=[round(low, 4), round(high, 4)])
        rows.append(row)
    union = set().union(*(lost[h] for h in HEADS))
    overlap = dict(
        lost_by_L17=len(lost["L17"]),
        sum_of_single_head_losses=sum(len(lost[h]) for h in HEADS),
        lost_by_any_single_head=len(union),
        lost_by_any_head_and_L17=len(union & lost["L17"]),
        lost_by_L17_but_no_single_head=len(lost["L17"] - union),
        lost=({a: sorted(s) for a, s in lost.items()}),
    )
    return rows, overlap


def pattern_table(stats: dict) -> list[dict]:
    """Per head: means over problems of each statistic, per model and region, and the JS divergence."""
    rows = []
    for h in range(16):
        row = dict(head=h)
        for part in ("question", "answer"):
            row[f"js_{part}"] = round(float(np.mean([s["js"][part][h] for s in stats.values()])), 4)
            for model in ("intact", "gated"):
                for key in STAT_KEYS:
                    row[f"{model}_{part}_{key}"] = round(float(np.mean([s[model][part][key][h] for s in stats.values()])), 4)
        rows.append(row)
    return rows


def pick_prompts(right, overlap, names, tokens_of) -> dict[str, str | None]:
    """The shortest question in each group, so the heatmap labels stay readable."""
    shortest = lambda group: min(group, key=lambda n: len(tokens_of(n))) if group else None  # noqa: E731
    lost_l17 = set(overlap["lost"]["L17"])
    any_head = set().union(*(set(overlap["lost"][h]) for h in HEADS))
    never = [n for n in names if all(right[a][n] for a in right)]
    return dict(lost_by_all_heads=shortest(sorted(lost_l17 & any_head) or sorted(lost_l17)),
                lost_by_single_heads_only=shortest(sorted(any_head - lost_l17)), never_lost=shortest(never))


def heatmaps(npz, prompts: dict, heads: list[int], effects: dict[int, str]) -> list[str]:
    paths = []
    for label, name in prompts.items():
        if name is None:
            continue
        tokens = [t.replace("Ġ", " ").replace("Ċ", "\\n") for t in npz[f"{name}/tokens"]]
        size = len(tokens)
        fig, axes = plt.subplots(len(heads), 3, figsize=(3 * 0.11 * size + 3, len(heads) * 0.11 * size + 1.5), squeeze=False)
        for row, h in enumerate(heads):
            intact, gated = npz[f"{name}/intact"][h].astype(np.float32), npz[f"{name}/gated"][h].astype(np.float32)
            top = max(float(intact.max()), float(gated.max()))
            diff = gated - intact
            bound = float(np.abs(diff).max()) or 1.0
            for col, (title, data, cmap, vmin, vmax) in enumerate([
                ("intact", intact, "Blues", 0, top), ("gated", gated, "Blues", 0, top), ("gated - intact", diff, "RdBu_r", -bound, bound)
            ]):
                ax = axes[row, col]
                image = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
                ax.set_title(f"head {h} ({effects[h]}): {title}", fontsize=8)
                ax.set_xticks(range(size), tokens, rotation=90, fontsize=5)
                ax.set_yticks(range(size), tokens, fontsize=5)
                fig.colorbar(image, ax=ax, fraction=0.03, pad=0.01)
        fig.suptitle(f"Layer 17 patterns over the question of {name} ({label}). Rows: queries; columns: keys. "
                     "Mass on earlier examples and the first token is not shown.", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = HERE / f"heatmap_{label}_{name}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path.name)
    return paths


def main() -> None:
    right, logp = by_arm(load("l17-heads", "generate"), "right"), by_arm(load("l17-heads", "teacher"), "logp")
    names = sorted(right["intact"])
    assert all(set(right[a]) == set(names) for a in right), "every arm must cover the same problems"
    rows, overlap = head_table(right, logp, names)
    main_l17 = by_arm(load("main", "generate"), "right").get("L17", {})
    check = dict(main_L17_solved=sum(main_l17.values()), same_outcome=sum(main_l17[n] == right["L17"][n] for n in names if n in main_l17))
    summary = dict(problems=len(names), arms=rows, overlap=overlap, check_against_main_L17=check)

    stats_path = RUNS / "pattern_stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        summary["patterns"] = pattern_table(stats)
        npz = np.load(RUNS / "question_patterns.npz")
        ranked = sorted(HEADS, key=lambda a: (-next(r["lost"] for r in rows if r["arm"] == a), next(r.get("logp_change", 0) for r in rows if r["arm"] == a)))
        lost_of = {r["arm"]: r["lost"] for r in rows if r["arm"] in HEADS}
        change_of = {r["arm"]: r.get("logp_change", 0) for r in rows if r["arm"] in HEADS}
        quiet = min(HEADS, key=lambda a: (lost_of[a], abs(change_of[a])))
        shown = [int(a[4:]) for a in ranked[:3]] + [int(quiet[4:])]
        effects = {int(r["arm"][4:]): f"loses {r['lost']}" for r in rows if r["arm"] in HEADS}
        prompts = pick_prompts(right, overlap, names, lambda n: npz[f"{n}/tokens"])
        summary |= dict(heads_shown=shown, prompts=prompts, heatmaps=heatmaps(npz, prompts, shown, effects))
    (HERE / "results.json").write_text(json.dumps(summary, indent=1) + "\n")

    print("| Arm | Solved | Lost / gained | Lost also by L17 | McNemar p | Answer logp change [95%] |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        change = f"{r['logp_change']:+.4f} [{r['logp_change_ci95'][0]:+.4f}, {r['logp_change_ci95'][1]:+.4f}]" if "logp_change" in r else ""
        print(f"| {r['arm']} | {r['solved']} | {r.get('lost', 0)} / {r.get('gained', 0)} | {r.get('lost_also_by_L17', '')} | {r['mcnemar_p']:.3g} | {change} |")
    print(json.dumps({k: v for k, v in overlap.items() if k != "lost"}), json.dumps(check))
    if "patterns" in summary:
        keys = ["js_question", "js_answer", "intact_answer_entropy", "gated_answer_entropy", "intact_answer_sink", "gated_answer_sink",
                "intact_answer_distance", "gated_answer_distance", "intact_answer_previous", "gated_answer_previous",
                "intact_answer_digits", "gated_answer_digits", "intact_answer_question", "gated_answer_question",
                "intact_answer_answer", "gated_answer_answer", "intact_answer_examples", "gated_answer_examples"]
        print("| Head | " + " | ".join(keys) + " |")
        print("|---" * (len(keys) + 1) + "|")
        for r in summary["patterns"]:
            print(f"| {r['head']} | " + " | ".join(f"{r[k]:.3f}" for k in keys) + " |")
        print("shown", summary["heads_shown"], summary["prompts"], summary["heatmaps"])


if __name__ == "__main__":
    main()
