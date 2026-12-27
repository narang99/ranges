"""Where do flipped GSM8K answers split, and are they real mistakes? CPU, reads drop-random-neurons/ only."""

import json, re, random
from collections import Counter
from pathlib import Path
import numpy as np, yaml
from transformers import AutoTokenizer
from ranges.benchmarks import benchmark_for
from ranges.config import BenchmarkRunConfig, load_run_config
X="experiments/qwen3-sentiment-direction/"
cfg=load_run_config(BenchmarkRunConfig,["--config",X+"benchmarks_qwen3_8b.yaml"])
from ranges.models import adapter_for
b=next(b for b in map(benchmark_for,cfg.benchmarks) if b.name=="gsm8k")
mid=getattr(cfg.model,"id",None) or getattr(cfg.model,"name",None); rev=getattr(cfg.model,"revision",None)
tok=AutoTokenizer.from_pretrained(mid,revision=rev); b.prepare(tok)
num=lambda s:(re.findall(r"-?\$?[\d,]*\.?\d+",s) or ["none"])[-1].replace(",","").replace("$","")
strict=lambda s:(m.group(1).replace(",","") if (m:=re.search(r"#### (-?[\d.,]+)",s)) else None)
for m in ("intact","gated"):
    R=json.load(open(X+f"drop-random-neurons/gsm8k_{m}.json"))["runs"]; A=np.array([r["right"] for r in R]); s=A.sum(0)
    print(m,"times right out of 6",[int((s==i).sum()) for i in range(7)])
    print(m,"no #### line per run",[sum(strict(t) is None for t in r["samples"]) for r in R])
    mixed=[i for i in range(256) if 0<s[i]<6]
    wr=[len({num(R[j]["samples"][i]) for j in range(6) if not A[j,i]}) for i in mixed]; wn=[int(6-s[i]) for i in mixed]
    print(m,"mixed with 2+ wrong:",sum(n>1 for n in wn),"of those all wrong runs give the same number:",sum(n>1 and w==1 for n,w in zip(wn,wr)))
    div=[]
    for r in R[1:]:
        for i in range(256):
            if R[0]["right"][i]!=r["right"][i]:
                p,q=(tok(t)["input_ids"] for t in (R[0]["samples"][i],r["samples"][i])); k=next((n for n,(u,v) in enumerate(zip(p,q)) if u!=v),min(len(p),len(q))); div.append((k,k/max(len(p),1),tok.decode(p[k:k+1]),tok.decode(q[k:k+1])))
    if div: print(m,"flips",len(div),"first differing token median",np.median([d[0] for d in div]),"as share of answer",round(float(np.median([d[1] for d in div])),2),"digit at the split",sum(bool(re.search(r"\d",d[2]+d[3])) for d in div),Counter((d[2],d[3]) for d in div).most_common(6))
    if m=="gated":
        random.seed(0)
        for i in random.sample(mixed,3):
            j=next(j for j in range(6) if A[j,i]); k=next(j for j in range(6) if not A[j,i])
            print("\n#### item",i,"target",b.targets[i],"right",int(s[i]),"of 6; answers",[num(r["samples"][i]) for r in R]); print("Q:",tok.decode(b.prompts[i]).split("Question:")[-1].strip()); print("-- RIGHT:",R[j]["samples"][i].strip()); print("-- WRONG:",R[k]["samples"][i].strip())
