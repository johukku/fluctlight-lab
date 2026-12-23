"""Independent NumPy float64 re-implementation from the plan and the pre-existing models only."""
import numpy as np
COST=.5+.0625; CAP=10.; REFILL=1.; ETA=1.5; CLIP=16.
def drive(b): return np.maximum(0.,1.-b/10.)**2
def softmax(z):
    z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)
def metab(body,res,alive,eat):
    eat=np.where(alive,eat,0.)
    tb=np.minimum(eat,np.maximum(CAP-body,0.)); body=body+tb; res=res+eat-tb
    tot=body+res; dead=alive&(tot<=COST)
    aft=body-COST; tr=np.minimum(res,np.maximum(REFILL-aft,0.))
    nb=np.where(alive,np.where(dead,0.,aft+tr),body); nr=np.where(alive,np.where(dead,0.,res-tr),res)
    return nb,nr,alive&~dead
class S: pass
def birth(n):
    s=S(); s.alive=np.ones(n,bool); s.body=np.full(n,6.); s.res=np.full(n,2.)
    s.w=np.zeros((n,6)); s.tr=np.zeros((n,6)); s.raw=np.zeros((n,3)); s.base=np.zeros(n)
    s.th=np.zeros((n,3)); s.held=np.zeros((n,3)); s.vis=np.zeros((n,3),np.int64); s.clips=0
    return s
def take(s,idx):
    o=S()
    for k,v in s.__dict__.items(): setattr(o,k,v[idx].copy() if isinstance(v,np.ndarray) else v)
    return o
def visit(s,x,y,gum,logi,meals,a=.1,l=.8):
    """In place. After this s holds everything but the last credit update; phys,C,g describe it."""
    n=len(s.base); r=np.arange(n)
    pr=softmax(s.w[:,:3]); g=(s.w[:,:3]+gum).argmax(1)
    al0=s.alive; d0=drive(s.body)
    b1,r1,al1=metab(s.body,s.res,al0,0.)
    sc=-pr; sc[r,g]+=1.
    tr=l*s.tr; tr[:,:3]+=sc
    raw=l*s.raw; raw[r,g]+=1.
    m=d0-drive(b1)-s.base
    w=s.w+ETA*m[:,None]*tr; s.clips+=int((np.abs(w[al0])>CLIP).sum()); np.clip(w,-CLIP,CLIP,out=w)
    base=s.base+a*m
    if not al0.all():
        k=~al0; w[k]=s.w[k]; tr[k]=s.tr[k]; raw[k]=s.raw[k]; base[k]=s.base[k]
    lg=w[r,3+g]*x; side=(lg+logi>0).astype(float)
    b2,r2,al2=metab(b1,r1,al1,meals[r,g])
    t2=l*tr; t2[r,3+g]+=(side-1/(1+np.exp(-lg)))*x
    raw2=l*raw
    if not al1.all():
        k=~al1; t2[k]=tr[k]; raw2[k]=raw[k]
    yy=y[r,g]; prod=x*yy
    old=s.th[r,g]; v=s.vis[r,g]; res=v%2==0
    new=np.where(res,old,old+.25*(prod-old)); h=s.held[r,g]
    C=np.where(res|~al1,0.,((h-old)**2-(h-new)**2)/np.maximum(1,(s.vis>0).sum(1)))
    u=r[al1]; gu=g[al1]
    s.th[u,gu]=new[al1]; s.held[u,gu]=np.where(res,prod,h)[al1]; s.vis[u,gu]+=1
    s.phys=drive(b1)-drive(b2); s.active=al1
    s.body,s.res,s.alive=b2,r2,al2; s.w,s.tr,s.raw,s.base=w,t2,raw2,base
    s.C,s.g,s.pr=C,g,pr
    return s
def settle(s,bonus,a=.1,tell=None):
    """bonus enters the weights; tell (default bonus) enters the baseline."""
    m=s.phys+bonus-s.base; mb=s.phys+(bonus if tell is None else tell)-s.base
    w=s.w+ETA*m[:,None]*s.tr; act=s.active; s.clips+=int((np.abs(w[act])>CLIP).sum()); np.clip(w,-CLIP,CLIP,out=w)
    s.w=np.where(act[:,None],w,s.w); s.base=np.where(act,s.base+a*mb,s.base)
    return s
def world(rng,n):
    """role order: gate -> 0 rule, 1 plain, 2 noise."""
    role=rng.permuted(np.tile(np.arange(3),(n,1)),axis=1); sign=rng.integers(0,2,n)*2-1.
    return role,sign
def outcomes(rng,role,sign,plain="zero"):
    n=len(sign); x=rng.integers(0,2,n)*2-1.; z=rng.integers(0,2,n)*2-1.
    pl=np.zeros(n) if plain=="zero" else x          # alternative: a second, always-visible rule
    y=np.where(role==0,(sign*x)[:,None],np.where(role==2,z[:,None],pl[:,None]))
    return x,y,rng.gumbel(size=(n,3)),rng.logistic(size=n)
