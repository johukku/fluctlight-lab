"""Independent vectorised float64 rebuild of experiment 19 (reviewer's own code)."""
import numpy as np
def draw(base,n):
    P=[];B=[];G=[];L=[]
    for s in range(base,base+n):
        r=np.random.default_rng(s); P.append(r.permutation(3)); B.append(r.integers(0,2,39))
        G.append(r.gumbel(size=(13,3))); L.append(r.logistic(size=13))
    P=np.array(P);B=np.array(B);G=np.float32(G).astype(float);L=np.float32(L).astype(float)
    n=len(P);I=np.arange(n);u,a,b=P.T
    x=2*B[:,:13]-1; rule=2*B[:,13]-1; wild=2*B[:,14:27]-1; blank,first,pick,coin,lot=B[:,27],B[:,28],B[:,29:37],B[:,37],B[:,38]
    Y=np.zeros((n,13,3)); 
    for t in range(13):
        Y[I,t,u]=rule*x[:,t]; Y[I,t,np.where(blank==1,b,a)]=wild[:,t]
    path=np.zeros((n,12),int); path[:,0]=u; path[:,11]=u
    path[:,1]=np.where(first==1,a,b); path[:,2]=np.where(first==1,b,a)
    for k in range(8): path[:,3+k]=np.where(pick[:,k]==1,a,b)
    cue=np.zeros((n,3)); cue[I,a]=1; cue[I,b]=-1
    return dict(n=n,I=I,u=u,a=a,b=b,x=x,Y=Y,G=G,L=L,path=path,cue=cue,coin=coin,lot=lot,blank=blank)
def soft(w):
    e=np.exp(w-w.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
lack=lambda b:np.maximum(0,1-b/10)**2
C0=.5625
def run(z,forced=True,w0=None,beta=.5,rooms=12,pscale=1.):
    """Body stays at 6 -> 5.4375 -> 6 with 1.125 meals (checked against files separately)."""
    n,I=z['n'],z['I']; w=np.zeros((n,3)) if w0 is None else w0.copy(); side=np.zeros((n,3)); e=np.zeros((n,3)); es=np.zeros((n,3))
    r=np.zeros(n); th=np.zeros((n,3)); held=np.zeros((n,3)); k=np.zeros((n,3),int); H=[]
    p1=lack(6.)-lack(6-C0); p2=lack(6-C0)-lack(6-C0+1.125-C0)
    for t in range(rooms):
        p=soft(w); g=z['path'][:,t] if forced else (w+z['G'][:,t]).argmax(1)
        s=-p.copy(); s[I,g]+=1; e=.8*e+s; es=.8*es
        m=p1-r; w=w+1.5*m[:,None]*e; side=side+1.5*m[:,None]*es; r=r+.1*m
        x=z['x'][:,t]; q=side[I,g]*x; c=(q+z['L'][:,t]>0).astype(int)
        e=.8*e; es=.8*es; es[I,g]+=(c-1/(1+np.exp(-q)))*x
        seen_before=k.copy(); xy=x*z['Y'][I,t,g]; train=k[I,g]%2==1; old=th[I,g]; v=held[I,g]
        nn=np.maximum(1,(k>0).sum(1)); new=np.where(train,.75*old+.25*xy,old)
        C=np.where(train,((v-old)**2-(v-new)**2)/nn,0.)*pscale; th[I,g]=new; held[I,g]=np.where(train,v,xy); k[I,g]+=1
        m0=p2-r
        H.append(dict(g=g,c=c,C=C,e=e.copy(),w=w.copy(),m0=m0,p=p,before=seen_before,r=r.copy()))
        m=m0+beta*C; w=w+1.5*m[:,None]*e; side=side+1.5*m[:,None]*es; r=r+.1*m
        H[-1].update(wa=w.copy(),k=k.copy())
    return H
def fork(z,h,rows=None,C=None):
    e=h['e'];C=h['C'] if C is None else C
    off=h['w']+1.5*h['m0'][:,None]*e; on=off+.75*C[:,None]*e
    p,q=soft(off),soft(on); d=.75*C[:,None]*e
    I,a,b,u=z['I'],z['a'],z['b'],z['u']
    f=lambda r:r[I,a]+r[I,u]/2
    dbar=(p*d).sum(1); guess=p*(1+d-dbar[:,None])
    return dict(p=p,q=q,d=d,dbar=dbar,guess=guess,D=f(q)-f(p),Dh=f(guess)-f(p),T1=(p[I,a]+p[I,b])/4*(d[I,a]-d[I,b]),T2=(p[I,a]-p[I,b])/2*((d[I,a]+d[I,b])/2-dbar),lead=d[I,a]-d[I,b],
      pa=p[I,a],pb=p[I,b],pu=p[I,u],da=d[I,a],db=d[I,b],du=d[I,u],ea=e[I,a],eb=e[I,b])
