"""Compare the 8B attention swap arms with intact and gated, item by item. CPU, reads saved JSON only."""

import json, sys
from pathlib import Path
import numpy as np
X = Path("experiments/qwen3-sentiment-direction"); D = X / "qwen3-8b-attention-swap"
SRC = dict(gsm8k=("qwen3-8b-benchmarks", "flexible"), math500=("qwen3-8b-hard-math", "correct"), humaneval_plus=("qwen3-8b-hard-code", "plus"), mbpp_plus=("qwen3-8b-hard-code", "plus"), cruxeval_output=("qwen3-8b-hard-code", "correct"))
def paired(a, b): d = b.astype(float) - a; return f"{100*d.mean():+.1f} ± {100*d.std(ddof=1)/len(d)**.5:.1f} (gained {(b&~a).sum()}, lost {(a&~b).sum()})"
for bench, (folder, m) in SRC.items():
    arms = {p.stem.removeprefix(bench + "_"): np.array(json.loads(p.read_text())["metrics"][m]) for p in sorted(D.glob(f"{bench}_*.json"))}
    if not arms: continue
    it = json.loads((X / folder / f"{bench}_items.json").read_text()); I = np.array(it["intact"]["metrics"][m]); G = np.array(it["open two-threshold"]["metrics"][m])
    print(f"== {bench} n={len(I)} intact {100*I.mean():.1f} | gated earlier {100*G.mean():.1f}")
    for name, a in arms.items():
        base = arms.get("gated", G)
        print(f"  {name}: {100*a.mean():.1f} | vs gated earlier {paired(G, a)} | vs gated rerun {paired(base, a) if 'gated' in arms else '-'} | vs intact {paired(I, a)} | of {(I&~G).sum()} lost: right {a[I&~G].sum()}; of {(I&G).sum()} kept: {a[I&G].sum()}")
