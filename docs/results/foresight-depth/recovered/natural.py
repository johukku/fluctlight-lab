import numpy as np; from mine import *
tot=np.zeros(6,int); between_split=0
for k in range(6):
    n=8192; z=draw(900_000_000+k*n,n); I=z['I']; F=run(z,False); at=np.zeros(n,int); ready=np.zeros(n,bool)
    for t in range(12):
        q=F[t]; r=(q['g']==z['u'])&(q['before'][I,z['u']]==1)&(q['before']>0).all(1); at[r]=t; ready|=r
    m={k_:np.stack([F[t][k_] for t in range(12)])[at,I] for k_ in ('e','w','C','m0')}; v=fork(z,m)
    us=ready&(abs(v['D'])>=.001); sp=np.sign(v['Dh'])!=np.sign(v['lead']); right=np.sign(v['Dh'])==np.sign(v['D'])
    bet=(np.minimum(v['da'],v['db'])<=v['du'])&(v['du']<=np.maximum(v['da'],v['db'])); between_split+=(sp&bet&ready).sum()
    tot+=[ready.sum(),us.sum(),(sp&ready).sum(),(sp&us).sum(),(sp&us&right).sum(),(us&~right).sum()]
print('natural path, reviewer seeds: ready, usable, split, usable split, forecast right there, forecast wrong usable',tot,'splits with d_U between',between_split)
