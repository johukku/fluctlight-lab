"""Shortcut loss by habit strength. The `bins` branch of the reviewer's alt_b.py, unchanged;
`python habit.py ages` splits the same lives by room (added 2026-12-24)."""
import sys; from ana_b import *
from itertools import permutations
mode=sys.argv[1] if len(sys.argv)>1 else "bins"
def cat(L): return {k:np.concatenate([o[k] for o in L]) for k in L[0]}
seeds=[810000001+40]
if mode=="bins":
    B=[];edges=[1/3,.4,.5,.6,.7,.8,.9,1.01]
    for c in (0.,.375,.875):
        O=run(c,seeds[0]+100,8192)
        for T in STARTS:
            o,ok=table(O,"big",T); m=softmax(O["rec"]["big",T]["off"]).max(1)[0::2][ok]; B.append((c,T,m,o))
    print("regret of the shortcut by habit strength (own max p), pooled and by c")
    for lo,hi in zip(edges[:-1],edges[1:]):
        s=f"p {lo:.2f}-{hi:.2f}: "
        for cs in ((0.,.375,.875),(0.,),(.875,)):
            p=cat([{k:v[(m>=lo)&(m<hi)] for k,v in o.items()} for c,T,m,o in B if c in cs]); s+=f" c={'all' if len(cs)>1 else cs[0]} n={len(p['own','D'])} "+" ".join(f"{u}={fmt(ratio(p[u,'unif'],p[u,'D']))}" for u in UPD)+" |"
        print(s)
if mode=="ages":
    B=[];edges=[1/3,.4,.5,.6,.7,.8,.9,1.01]
    for c in (0.,.375,.875):
        O=run(c,seeds[0]+100,8192)
        for T in STARTS:
            o,ok=table(O,"big",T); m=softmax(O["rec"]["big",T]["off"]).max(1)[0::2][ok]; B.append((c,T,m,o))
    for cs in ((0.,.375,.875),(.875,)):
        for T in STARTS:
            row=[]
            for lo,hi in zip(edges[:-1],edges[1:]):
                p=cat([{k:v[(m>=lo)&(m<hi)] for k,v in o.items()} for c,t,m,o in B if c in cs and t==T]); D=p["own","D"]
                row.append(f"{lo:.2f} n={len(D)} {fmt(ratio(p['own','unif'],D)) if len(D)>50 else '-'}")
            print("c",cs,"T",T," | ".join(row))
