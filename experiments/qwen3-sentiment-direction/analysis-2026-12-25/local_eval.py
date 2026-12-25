"""local_eval.py DOMAIN OUT NAME=THRESHOLDS...: held-out metrics of gates on this Mac's GPU. Same text and definitions as evaluate.py."""
import json, sys, time, torch
from datasets import load_dataset
from ranges.ablation import MeanAblation, load_poles, position_kl
from ranges.config import Qwen3Model
from ranges.learned_bands import recorded_patterns, summed_pattern_kl
from ranges.models import adapter_for
from ranges.residual_fvu import recorded_residuals
domain, path, arms = sys.argv[1], sys.argv[2], dict(a.split("=") for a in sys.argv[3:]); dev, L = "mps", list(range(28)); t0 = time.time()
ad = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd", dtype="float32")); model, tok = ad.load(dev)
if domain == "prose":
    ids = tok("".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", revision="b08601e04326c79dfdd32d625aee71d232d685c3", split="validation")["text"]))["input_ids"]
    st = len(ids) // 64; rows = [ids[i * st : i * st + 256] for i in range(64)]
else: rows = [tok(t)["input_ids"][:512] for t in json.load(open(sys.path[0] + "/eval5/w/code.json"))]
G = {n: MeanAblation(load_poles(p, "lo", "hi", dev, "replacement"), L) for n, p in arms.items()}
err = {n: torch.zeros(28, dtype=torch.double) for n in G}; att = {n: 0.0 for n in G}; kl = {n: [] for n in G}
sq, total, count, toks = torch.zeros(28, dtype=torch.double), 0.0, 0, 0
stack = lambda d: torch.stack([d[l][0, 1:].float() for l in L])
with torch.no_grad():
    for r in rows:
        x = torch.tensor([r], device=dev); one = torch.ones_like(x); toks += len(r); count += len(r) - 1
        with recorded_patterns(model) as p0, recorded_residuals(model, L) as n0: a = model(input_ids=x).logits[0].float().log_softmax(-1)
        y = stack(n0); sq += y.pow(2).sum((1, 2)).cpu().double(); total = total + y.sum(1).cpu().double()
        for n, g in G.items():
            g.tokens = one.bool()
            with recorded_patterns(model) as p1, g.applied(model, ad), recorded_residuals(model, L) as n1: b = model(input_ids=x).logits[0].float().log_softmax(-1)
            err[n] += (stack(n1) - y).pow(2).sum((1, 2)).cpu().double(); att[n] += float(summed_pattern_kl(p0, p1, one)); kl[n].append(position_kl(a, b).sum().item())
var = sq - total.pow(2).sum(1) / count; out = {}
for n, g in G.items():
    f = (err[n] / var).tolist(); out[n] = dict(kept=1 - float(sum(g.ablated.values())) / float(sum(g.cells.values())), output_kl=sum(kl[n]) / toks, attention_kl=att[n] / toks, fvu=f)
    print(domain, n, f"kept {out[n]['kept']:.4f} output {out[n]['output_kl']:.4f} attention {out[n]['attention_kl']:.4f} fvu {sum(f)/28:.4f} at5 {[round(f[l],3) for l in (4,8,12,16,22)]}", flush=True)
json.dump(out, open(path, "w")); print(f"{time.time()-t0:.0f} s")
