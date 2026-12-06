"""Heatmap of per-token KL(intact || ablated) along each HumanEval problem, plus a token-level HTML view. No GPU.

    uv run --with matplotlib python experiments/qwen3-small-generation/plot_token_kl.py \
        --run experiments/qwen3-small-generation/qwen3-0.6b-humaneval --arm p5/p95

- Rows are problems, grouped by outcome: passes intact and fails ablated first, then both pass, then the rest.
- Columns are token positions relative to the start of the intact completion (0 = first completion token). The
  last `--prompt-tokens` prompt tokens are shown to the left of the dashed line.
- Color: white is KL 0, darker is larger. The scale is square-root and saturates at the 99th percentile.
  Light gray marks positions past a row's end.
- `token_kl.html`: every problem's text with each token shaded by the KL of predicting it (the KL at the position
  before it), so the place where the ablated model starts to disagree can be read off.
"""

import argparse
import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

INK, MUTED, MISSING = "#1f1f1f", "#6b6b6b", "#ececec"
KL_MAP = LinearSegmentedColormap.from_list("kl", ["#ffffff", "#9cc3f0", "#257de0", "#0b2f66"])


def outcome_order(passed_intact: list[bool], passed_ablated: list[bool]) -> list[int]:
    def group(i: int) -> int:
        if passed_intact[i] and not passed_ablated[i]:
            return 0
        if passed_intact[i] and passed_ablated[i]:
            return 1
        if not passed_intact[i] and passed_ablated[i]:
            return 2
        return 3

    return sorted(range(len(passed_intact)), key=lambda i: (group(i), i))


def heatmap(rows: list[dict], arm: str, order: list[int], labels: list[str], prompt_tokens: int, max_tokens: int, out: Path) -> None:
    width = prompt_tokens + max_tokens
    grid = np.full((len(order), width), np.nan)
    for r, i in enumerate(order):
        kl = np.array(rows[i]["kl"][arm])
        # the KL at position p is for predicting token p + 1; place it on the predicted token
        start = rows[i]["completion_start"]
        for col in range(width):
            token = start - prompt_tokens + col
            if 1 <= token < len(kl) + 1 and token - 1 < len(kl):
                grid[r, col] = kl[token - 1]
    vmax = float(np.nanpercentile(grid, 99))
    fig, ax = plt.subplots(figsize=(14, max(4, 0.16 * len(order) + 1.5)))
    ax.set_facecolor(MISSING)
    image = ax.imshow(grid, aspect="auto", cmap=KL_MAP, norm=PowerNorm(0.5, vmin=0, vmax=vmax), interpolation="nearest",
                      extent=(-prompt_tokens - 0.5, max_tokens - 0.5, len(order) - 0.5, -0.5))
    ax.axvline(-0.5, color=MUTED, linestyle="--", linewidth=1)
    ax.set_yticks(range(len(order)), labels, fontsize=6, color=INK)
    ax.set_xlabel("Token position from the start of the intact completion (prompt to the left of the dashed line)", color=MUTED)
    ax.set_title(f"Per-token KL(intact || {arm}) on HumanEval, Qwen3-0.6B-Base", loc="left", color=INK, fontsize=11)
    ax.tick_params(colors=MUTED)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.02, pad=0.01)
    bar.set_label(f"KL (nats), saturates at {vmax:.2f}", color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"[saved] {out}")


def token_html(rows: list[dict], arm: str, order: list[int], labels: list[str], vmax: float, out: Path) -> None:
    parts = [
        "<html><head><meta charset='utf-8'><style>body{font-family:sans-serif;color:#1f1f1f;max-width:1100px;margin:2em auto}"
        "pre{font-family:monospace;font-size:12px;white-space:pre-wrap;line-height:1.6;border:1px solid #ddd;padding:8px}"
        ".c{border-top:2px solid #6b6b6b}</style></head><body>",
        f"<h2>Per-token KL(intact || {html.escape(arm)})</h2><p>Each token is shaded by the KL of predicting it. "
        f"White is 0; the darkest blue is {vmax:.2f} nats or more. Hover a token for its value. The completion starts at the gray rule.</p>",
    ]
    for i, label in zip(order, labels):
        row, kl = rows[i], rows[i]["kl"][arm]
        spans = []
        for t, token in enumerate(row["tokens"]):
            value = kl[t - 1] if t >= 1 else 0.0
            r, g, b, _ = KL_MAP(min(1.0, (value / vmax) ** 0.5 if vmax > 0 else 0))
            ink = "#ffffff" if (value / vmax) ** 0.5 > 0.6 else "#1f1f1f"
            style = f"background:rgb({int(r * 255)},{int(g * 255)},{int(b * 255)});color:{ink}"
            if t == row["completion_start"]:
                spans.append("</pre><pre class='c'>")
            spans.append(f"<span style='{style}' title='{value:.3f}'>{html.escape(token)}</span>")
        parts.append(f"<h3>{html.escape(label)}</h3><pre>{''.join(spans)}</pre>")
    parts.append("</body></html>")
    out.write_text("".join(parts))
    print(f"[saved] {out}")


def histogram(rows: list[dict], arm: str, out: Path) -> None:
    """Counts of per-token KL on log-spaced bins. Tokens with KL under 1e-4 are counted in the first bar."""
    prompt = np.concatenate([np.array(r["kl"][arm][: r["completion_start"] - 1]) for r in rows])
    completion = np.concatenate([np.array(r["kl"][arm][r["completion_start"] - 1 :]) for r in rows])
    bins = np.logspace(-4, np.log10(max(prompt.max(), completion.max(), 1e-3)) + 0.01, 41)
    fig, ax = plt.subplots(figsize=(8, 4))
    for values, color, label in [(prompt, "#9cc3f0", "prompt tokens"), (completion, "#0b2f66", "completion tokens")]:
        ax.hist(np.clip(values, 1e-4, None), bins=bins, color=color, alpha=0.85, label=f"{label} (n={len(values)}, mean {values.mean():.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("KL per token (nats), log scale; values under 1e-4 in the first bin", color=MUTED)
    ax.set_ylabel("Tokens", color=MUTED)
    ax.set_title(f"Per-token KL(intact || {arm}), HumanEval, Qwen3-0.6B-Base", loc="left", color=INK, fontsize=11)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"[saved] {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="folder with token_kl.json and humaneval_items.json")
    parser.add_argument("--arm", default="p5/p95")
    parser.add_argument("--prompt-tokens", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=160)
    args = parser.parse_args()
    rows = json.loads((args.run / "token_kl.json").read_text())
    items = json.loads((args.run / "humaneval_items.json").read_text())
    intact, ablated = items["intact"]["metrics"]["pass"], items[args.arm]["metrics"]["pass"]
    order = outcome_order(intact, ablated)
    mark = {True: "pass", False: "fail"}
    labels = [f"{rows[i]['task_id'].split('/')[1]:>3} intact {mark[intact[i]]}, ablated {mark[ablated[i]]}" for i in order]
    print(f"intact pass {sum(intact)}/{len(intact)}, {args.arm} pass {sum(ablated)}/{len(ablated)}, "
          f"lost {sum(a and not b for a, b in zip(intact, ablated))}, gained {sum(b and not a for a, b in zip(intact, ablated))}")
    slug = args.arm.replace("/", "-")
    heatmap(rows, args.arm, order, labels, args.prompt_tokens, args.max_tokens, args.run / f"token_kl_{slug}.png")
    histogram(rows, args.arm, args.run / f"token_kl_hist_{slug}.png")
    all_kl = np.concatenate([np.array(r["kl"][args.arm]) for r in rows])
    token_html(rows, args.arm, order, labels, float(np.percentile(all_kl, 99)), args.run / f"token_kl_{slug}.html")


if __name__ == "__main__":
    main()
