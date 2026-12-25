"""Summarise `attention_patterns.py`: attention KL per group, region, layer and head, lost vs kept questions.

    python experiments/qwen3-sentiment-direction/attention_patterns_report.py

- Every text counts once: means are taken inside a text first, then across texts. Intervals are 1.96 x SEM.
- The head search compares 448 heads at once, so its p-values use the largest |t| over heads under shuffled labels.
"""

import json
from pathlib import Path

import numpy as np

RUNS = Path("runs/qwen3-0.6b-attention-patterns")
OUT = Path("experiments/qwen3-sentiment-direction/qwen3-0.6b-attention-patterns.json")
REGIONS = ["first token", "earlier examples", "question", "answer"]


def mean_interval(values) -> str:
    v = np.asarray(values, float)
    return f"{v.mean():.4f} ± {1.96 * v.std(ddof=1) / len(v) ** 0.5:.4f} (n={len(v)})"


def t_values(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b) + 1e-12)


def head_search(a: np.ndarray, b: np.ndarray, shuffles: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """t per head, and the family-wise p-value of each head."""
    rng, both = np.random.default_rng(0), np.concatenate([a, b])
    t = t_values(a, b)
    largest = np.array([np.abs(t_values(both[o[: len(a)]], both[o[len(a) :]])).max() for o in (rng.permutation(len(both)) for _ in range(shuffles))])
    return t, (1 + (largest[:, None] >= np.abs(t)[None]).sum(0)) / (1 + shuffles)


def load() -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for path in sorted(RUNS.glob("*.npz")):
        z = np.load(path)
        r = {k: z[k] for k in z.files}
        r |= dict(name=path.stem, kl=r["kl"].astype(np.float32), split=int(r["answer"] - r["question"]))
        groups.setdefault(str(r["group"]), []).append(r)
    return groups


def main() -> None:
    G = load()
    out: dict = {}
    print("== mean attention KL per text (all heads), and output KL")
    for g, rows in G.items():
        spans = {"all": lambda r: slice(None)}
        if "wiki" not in g and "python" not in g:
            # The last question token already predicts the answer, so the answer span starts there.
            spans = {"question": lambda r: slice(0, r["split"] - 1), "answer": lambda r: slice(r["split"] - 1, -1)}
        for name, span in spans.items():
            att, logit = [r["kl"][:, :, span(r)].mean() for r in rows], [r["kl_logits"][span(r)].mean() for r in rows]
            out[f"{g}/{name}"] = dict(attention=[float(x) for x in att], logits=[float(x) for x in logit])
            print(f"{g:12s} {name:9s} attention {mean_interval(att)}  output {mean_interval(logit)}")

    print("== inside answers: tokens where the gated top choice still agrees vs not (paired per text)")
    for g in ["gsm_lost", "gsm_kept", "code_lost", "code_kept"]:
        same, diff = [], []
        for r in G[g]:
            s = slice(r["split"] - 1, -1)
            ok, k = r["agree"][s], r["kl"][:, :, s].mean((0, 1))
            if ok.any() and (~ok).any():
                same.append(k[ok].mean()); diff.append(k[~ok].mean())
        out[f"{g}/agree"] = [float(np.mean(same)), float(np.mean(diff))]
        d = np.array(diff) - np.array(same)
        print(f"{g}: agrees {np.mean(same):.4f}, differs {np.mean(diff):.4f}, difference {mean_interval(d)}")

    print("== intact top choice equals its own next token (should be near 1)")
    for g in ["gsm_lost", "gsm_kept", "code_lost", "code_kept"]:
        print(g, round(np.mean([r["intact_top_is_next"][r["split"] - 1 : -1].mean() for r in G[g]]), 4))

    for kind in ["gsm", "code"]:
        lost, kept = G[f"{kind}_lost"], G[f"{kind}_kept"]
        for region in ["question", "answer"]:
            span = (lambda r: slice(0, r["split"] - 1)) if region == "question" else (lambda r: slice(r["split"] - 1, -1))
            a, b = (np.stack([r["kl"][:, :, span(r)].mean(-1) for r in x]) for x in (lost, kept))
            la, lb = a.mean(2), b.mean(2)
            print(f"== {kind} {region}: per layer lost | kept")
            print("  ", " ".join(f"{x:.3f}" for x in la.mean(0))); print("  ", " ".join(f"{x:.3f}" for x in lb.mean(0)))
            out[f"{kind}/{region}/layers"] = dict(lost=la.mean(0).tolist(), kept=lb.mean(0).tolist())
            t, p = head_search(a.reshape(len(a), -1), b.reshape(len(b), -1))
            order = np.argsort(-np.abs(t))[:6]
            print("   largest |t| heads:", [(f"{h // 16}.{h % 16}", round(float(t[h]), 1), round(float(p[h]), 3), round(float(a.reshape(len(a), -1)[:, h].mean()), 3), round(float(b.reshape(len(b), -1)[:, h].mean()), 3)) for h in order])
            top = np.argsort(-(a.mean(0) + b.mean(0)).ravel())[:10]
            print("   most changed heads:", [(f"{h // 16}.{h % 16}", round(float(a.mean(0).ravel()[h]), 2), round(float(b.mean(0).ravel()[h]), 2)) for h in top])
            out[f"{kind}/{region}/heads"] = dict(lost=a.mean(0).tolist(), kept=b.mean(0).tolist())
        print(f"== {kind}: where answer tokens look, share of attention, intact -> gated (mean over heads)")
        for g, x in [("lost", lost), ("kept", kept)]:
            i, m = (np.stack([r[f"mass_{w}"][:, :, r["split"] - 1 : -1].astype(np.float32).mean((0, 1, 2)) for r in x]) for w in ("intact", "gated"))
            print("  ", g, {n: f"{i[:, k].mean():.3f} -> {m[:, k].mean():.3f} (change {mean_interval(m[:, k] - i[:, k])})" for k, n in enumerate(REGIONS)})
            out[f"{kind}_{g}/mass"] = dict(regions=REGIONS, intact=i.mean(0).tolist(), gated=m.mean(0).tolist())
    OUT.write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
