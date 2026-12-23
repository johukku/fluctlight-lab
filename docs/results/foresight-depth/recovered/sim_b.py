"""19B lives, in memory only."""
import time,numpy as np
from model_c import *
STARTS=(12,64,256,512)
def run(c,seed,P,shared=False,plain="zero",starts=STARTS):
    rng=np.random.default_rng(seed); n=2*P
    role,sign=world(rng,n); food=rng.permuted(np.tile(np.arange(3),(n,1)),axis=1)  # 0 rich 1 mid 2 poor (lifetime)
    if shared: food[1::2]=food[0::2]
    cue=rng.permuted(np.tile(np.array([1,0,-1]),(P,1)),axis=1)
    meals=1.125+c*(1-food)
    fake=np.random.default_rng(seed+5).integers(0,2,n)*.2-.1
    s=birth(n); hist=np.zeros((32,n,3)); rec={}
    for thr in ("big","any","fix"):
        for T in starts: rec[thr,T]=dict(room=np.zeros(n,int),off=np.zeros((n,3)),e=np.zeros((n,3)),raw=np.zeros((n,3)),C=np.zeros(n),old=np.zeros((n,3)),g=np.full(n,-1),near=np.zeros((n,3)))
    for t in range(1,max(starts)+32):
        x,y,gu,lo=outcomes(rng,role,sign,plain)
        visit(s,x,y,gu,lo,meals)
        off=None
        for (thr,T),R in rec.items():
            if T<=t<T+32:
                k=(R["room"]==0)&s.alive&((np.abs(s.C)>=.01) if thr=="big" else (s.C!=0) if thr=="any" else (t==T))
                if k.any():
                    if off is None: off=np.clip(s.w+ETA*(s.phys-s.base)[:,None]*s.tr,-CLIP,CLIP)[:,:3]
                    R["room"][k]=t; R["off"][k]=off[k]; R["e"][k]=s.tr[k,:3]; R["raw"][k]=s.raw[k]; R["C"][k]=s.C[k] if thr!="fix" else fake[k]; R["g"][k]=s.g[k]
                    R["old"][k]=softmax(hist[t%32][k])   # weights after room t-32 (zeros = birth)
        settle(s,.5*s.C)
        hist[t%32]=s.w[:,:3]
    return dict(cue=cue,food=food,role=role,alive=s.alive,clips=s.clips,rec=rec,P=P,c=c)
