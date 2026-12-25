"""Run A against the baseline on held-out text: per-layer FVU, attention KL, output KL and kept share.

    python evaluate.py prose|code   (one process per domain, so both can run at once)
- residual: raw stream after each layer, as in the earlier table. normed: after the next input norm, which run A is trained on.
- The first token is left out of the FVU.
"""
import glob, json, re, sys, torch
from datasets import load_dataset
from ranges.ablation import MeanAblation, load_poles, position_kl
from ranges.config import Qwen3Model
from ranges.learned_bands import recorded_patterns, summed_pattern_kl
from ranges.models import adapter_for, hooks
from ranges.residual_fvu import recorded_residuals
domain, dev, L = sys.argv[1], "cuda", list(range(28))
ad = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd", dtype="float32")); model, tok = ad.load(dev)
run = "runs/qwen3-0.6b-mlp-open-w4-residual5-seed0"
paths = {f"baseline ep{e}": f"w/base{e}.safetensors" for e in (4, 6, 8, 10, 12, 30)} | {"attention10 ep30": "w/attn30.safetensors"}
paths |= {f"residual5 ep{e}": f"{run}/thresholds_epoch{e}.safetensors" for e in (6, 10, 16, 30)}
gates = {n: MeanAblation(load_poles(p, "lo", "hi", dev, "replacement"), L) for n, p in paths.items()}
if domain == "prose":
    ids = tok("".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", revision="b08601e04326c79dfdd32d625aee71d232d685c3", split="validation")["text"]))["input_ids"]
    st = len(ids) // 64; rows = [ids[i * st : i * st + 256] for i in range(64)]
else:
    rows = [tok(t)["input_ids"][:512] for t in json.load(open("w/code.json"))]
def raw(store):
    def keep(l):
        def hook(_m, _a, out): store[l] = out[0] if isinstance(out, tuple) else out
        return hook
    return hooks([layer.register_forward_hook(keep(l)) for l, layer in enumerate(model.model.layers)])
zero = lambda: torch.zeros(28, dtype=torch.double)
S = {k: dict(sq=zero(), sum=[0.0] * 28, n=0) for k in ("residual", "normed")}
G = {n: dict(residual=zero(), normed=zero(), att=zero(), kl=[]) for n in gates}; toks = 0
with torch.no_grad():
    for r in rows:
        x = torch.tensor([r], device=dev); one = torch.ones_like(x); h0 = {}; toks += len(r)
        with recorded_patterns(model) as p0, raw(h0), recorded_residuals(model, L) as n0: a = model(input_ids=x).logits[0].float().log_softmax(-1)
        for k, v in (("residual", h0), ("normed", n0)):
            for l in L: y = v[l][0, 1:].double(); S[k]["sq"][l] += float(y.pow(2).sum()); S[k]["sum"][l] = S[k]["sum"][l] + y.sum(0)
            S[k]["n"] += len(r) - 1
        for n, g in gates.items():
            g.tokens = one.bool(); h1 = {}
            with recorded_patterns(model) as p1, g.applied(model, ad), raw(h1), recorded_residuals(model, L) as n1: b = model(input_ids=x).logits[0].float().log_softmax(-1)
            for l in L:
                G[n]["residual"][l] += float((h1[l] - h0[l])[0, 1:].double().pow(2).sum()); G[n]["normed"][l] += float((n1[l] - n0[l])[0, 1:].double().pow(2).sum())
                G[n]["att"][l] += float(summed_pattern_kl([p0[l]], [p1[l]], one))
            G[n]["kl"].append(float(position_kl(a, b).mean()))
var = {k: torch.tensor([float(s["sq"][l]) - float(s["sum"][l].pow(2).sum()) / s["n"] for l in L]) for k, s in S.items()}
out = []
for n, g in gates.items():
    r = dict(arm=n, domain=domain, kept=1 - float(sum(g.ablated.values())) / float(sum(g.cells.values())), output_kl=sum(G[n]["kl"]) / len(rows), output_kl_per_text=G[n]["kl"],
             attention_kl=float(G[n]["att"].mean()) / toks, attention_kl_per_layer=(G[n]["att"] / toks).tolist(), residual=(G[n]["residual"] / var["residual"]).tolist(), normed=(G[n]["normed"] / var["normed"]).tolist())
    out.append(r); print("[eval]", domain, n, f"kept {r['kept']:.4f} residual {sum(r['residual'])/28:.4f} normed {sum(r['normed'])/28:.4f} attention {r['attention_kl']:.4f} output {r['output_kl']:.4f}", flush=True)
json.dump(out, open(f"/content/eval_{domain}.json", "w")); print("[eval] DONE", domain)
