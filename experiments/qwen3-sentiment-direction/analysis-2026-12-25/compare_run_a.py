import json,random,zlib,re,sys
E='experiments/qwen3-sentiment-direction/'; PL=(4,8,12,16,22); m_=lambda v:sum(v)/len(v)
for d in('prose','code'):
    J={r['arm']:r for r in json.load(open(f'runs/analysis/2026-12-25/eval_{d}.json'))}
    T={k:dict(kept=r['kept'],okl=r['output_kl'],att=r['attention_kl'],fvu=m_(r['residual']),pen=m_([r['residual'][l] for l in PL]),unpen=m_([r['residual'][l] for l in range(28) if l not in PL])) for k,r in J.items()}
    print(d); [print('  ',k,{a:round(b,4) for a,b in v.items()}) for k,v in T.items()]
    B=sorted((v for k,v in T.items() if 'residual' not in k and 'attention' not in k),key=lambda v:-v['kept'])
    for k,v in T.items():
        if not('residual' in k or 'attention' in k): continue
        for p,q in zip(B,B[1:]):
            if p['kept']>=v['kept']>=q['kept']:
                t=(p['kept']-v['kept'])/(p['kept']-q['kept']); print('  matched',k,{a:f"{v[a]:.4f} vs {p[a]+(q[a]-p[a])*t:.4f} ({100*(v[a]/(p[a]+(q[a]-p[a])*t)-1):+.0f}%)" for a in('okl','att','fvu','pen','unpen')})
runs={'final':('qwen3-0.6b-open-benchmarks','open two-threshold'),'ep12':('qwen3-0.6b-open-epoch12-benchmarks','open epoch 12'),'ep8':('qwen3-0.6b-open-epoch6-8-benchmarks','open epoch 8'),'ep6':('qwen3-0.6b-open-epoch6-8-benchmarks','open epoch 6'),'att10':('qwen3-0.6b-mlp-open-w4-attention10-benchmarks','open, attention 10')}
RR='qwen3-0.6b-mlp-open-w4-residual5-benchmarks-'
def items(run,b,arm): return json.load(open(E+run+f'/{b}_items.json'))[arm]
def loops(s):
    s=s if isinstance(s,str) else next(v for k,v in s.items() if k in('reply','completion','text','output','generation')); t=re.sub(r'\d','0',s[-400:]); return len(t)>=400 and len(zlib.compress(t.encode()))/len(t)<.30
for b,m in(('humaneval','pass'),('gsm8k','strict')):
    A={k:items(r,b,a) for k,(r,a) in runs.items()}; A['resid']=items(RR+b,b,'open, residual 5'); I=items(RR+b,b,'intact')
    P={k:[bool(x) for x in v['metrics'][m]] for k,v in A.items()}; ii=[bool(x) for x in I['metrics'][m]]; n=len(ii); q=P['resid']
    print(b,n,'resid',sum(q),'of intact-solved',sum(a and c for a,c in zip(q,ii)),'/',sum(ii))
    for k in runs:
        D=[a-c for a,c in zip(q,P[k])]; mu=m_(D); sd=(sum((x-mu)**2 for x in D)/(n-1)/n)**.5; print('  vs',k,sum(P[k]),f'{100*mu:+.1f} ± {196*sd:.1f}','gain',D.count(1),'lost',D.count(-1))
    try: print('  loops',{k:sum(loops(s) for s in v['samples']) for k,v in {**A,'intact':I}.items()})
    except Exception as e: print('  sample',repr(e),str(I['samples'][0])[:200])
