import sys,time; from sim_b import *
EST=("now","unif","old","other"); UPD=("own","noself","borrow")
def swap(a): return a.reshape(-1,2,*a.shape[1:])[:,::-1].reshape(a.shape)
def updates(R): 
    d=.75*R["C"][:,None]*R["e"]; return dict(own=d,noself=.75*R["C"][:,None]*R["raw"],borrow=swap(d))
def probs(R):
    p=softmax(R["off"]); return dict(now=p,unif=np.full_like(p,1/3),old=R["old"],other=swap(p))
def delta(off,d,ri,po):
    r=np.arange(len(off)); q=softmax(np.clip(off+d,-CLIP,CLIP))-softmax(off); return (q[r,ri]-q[r,po])/2
def prop(p,d,ri,po):
    r=np.arange(len(p)); v=p*(d-(p*d).sum(1,keepdims=True)); return v[r,ri]-v[r,po]
def loss(p,dhat,D,ri,po):
    v=prop(p,dhat,ri,po); w=(v>0)!=(D>0); w=np.where(v==0,.5,w)*(D!=0); return 2*np.abs(D)*w
def ratio(L,D,w=None):
    """pair-level sums; L list of arrays (pairs,), D (pairs,). returns est,se of L/D"""
    r=L.sum()/D.sum(); n=len(D); return r,(L-r*D).std(ddof=1)/np.sqrt(n)/D.mean()
def diff(La,Da,Lb,Db):
    a,b=La.sum()/Da.sum(),Lb.sum()/Db.sum(); z=(La-a*Da)/Da.mean()-(Lb-b*Db)/Db.mean()
    return a-b,z.std(ddof=1)/np.sqrt(len(z))
def valid(R): return ((R["room"]>0)&(swap(R["room"])>0))
def table(O,thr,T,focal=True):
    R=O["rec"][thr,T]; ok=valid(R)[0::2]; P=O["P"]; cue=np.repeat(O["cue"],2,0); ri,po=cue.argmax(1),cue.argmin(1)
    U=updates(R); Q=probs(R); out={}
    for u,d in U.items():
        D=delta(R["off"],d,ri,po)
        def agg(a): a=a.reshape(P,2); return (a[:,0] if focal else a.sum(1))[ok]
        out[u,"D"]=agg(np.abs(D))
        for q,p in Q.items(): out[u,q]=agg(loss(p,d,D,ri,po))
    return out,ok
def fmt(e): return f"{100*e[0]:6.2f}±{100*1.96*e[1]:.2f}"
Z=2.2414027  # one-sided .05/4
def judge(o,label=""):
    def rng_(e): return f"{100*e[0]:.2f} [{100*(e[0]-Z*e[1]):.2f}, {100*(e[0]+Z*e[1]):.2f}]"
    B1=diff(o["noself","unif"],o["noself","D"],o["own","unif"],o["own","D"])
    B2=diff(o["borrow","unif"],o["borrow","D"],o["own","unif"],o["own","D"])
    B3=diff(o["own","unif"],o["own","D"],o["own","now"],o["own","D"])
    B4=diff(o["own","other"],o["own","D"],o["own","unif"],o["own","D"])
    print(label,"B1",rng_(B1),"| B2",rng_(B2),"| B3",rng_(B3),"| B4",rng_(B4))
if __name__=="__main__":
    c=float(sys.argv[1]); seed=int(sys.argv[2]); P=int(sys.argv[3]); shared=sys.argv[4]=="1"; plain=sys.argv[5]; t0=time.time()
    O=run(c,seed,P,shared,plain); print(f"### c={c} seed={seed} pairs={P} shared={shared} plain={plain} alive={O['alive'].mean():.4f} clips={O['clips']} sec={time.time()-t0:.0f}")
    for T in STARTS:
        o,ok=table(O,"big",T); R=O["rec"]["big",T]; k=R["room"]>0; p=softmax(R["off"])[k]
        noise=np.take_along_axis(O["role"],np.maximum(R["g"],0)[:,None],1)[:,0][k]==2
        print(f"T={T} valid {ok.sum()}/{P} maxp {p.max(1).mean():.3f} noise-gate {noise.mean():.3f}")
        for u in UPD: print("   ",u.ljust(7)," ".join(f"{q}={fmt(ratio(o[u,q],o[u,'D']))}" for q in EST),f" mean|D|={o[u,'D'].mean():.5f}")
        judge(o,"   focal:"); judge(table(O,"big",T,False)[0],"   both :")
