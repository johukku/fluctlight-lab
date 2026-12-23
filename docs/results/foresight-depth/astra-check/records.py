from pathlib import Path
import numpy as np
def soft(w):
 p=np.exp(w-w.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)
root=Path('docs/results/foresight-depth/confirm')
z=np.load(root/'owner.npz')
ok=z['ready'].all(1)
def get(k):return z[k][ok].astype(float)
off=get('off');d=get('d');p=soft(off); cue=z['cue'][ok]
def gap(x):
 a=np.take_along_axis(x,cue,-1);return (a[...,0]-a[...,1])/2
def cost(d,guess):
 x=gap(soft(off+d)-p);w=abs(x);return w-x*np.sign(gap(guess)),w
def loss(d,guess):
 a,b=cost(d,guess);return a.sum()/b.sum()
def est(p):return p*(d-(p*d).sum(-1,keepdims=True))
raw=d+.75*get('point')[...,None]*get('share')
own=loss(d,d)
print('N B1-4',ok.sum(),loss(raw,raw)-own,loss(d[:,::-1],d[:,::-1])-own,own-loss(d,est(p)),loss(d,est(p[:,::-1]))-own)
a,b=cost(d,d)
for i in range(3,10):
 sel=(p.max(-1)>=i/10)&(p.max(-1)<(i+1)/10)
 print('BIN',i,sel.sum(),a[sel].sum()/b[sel].sum() if sel.any() else None)
z=np.load(root/'lasting.npz');ok=z['ready']; v=get('flat/weights')[:,0]
for k in ('flat','deaf'): print('share',k,ok.sum(),(get(k+'/weights')[:,8]*v).sum()/(v*v).sum())
h=get('hold/rich');s=get('swap/rich');q=h[:,0];print('C4,5',np.sign(q)@h.sum(1)/abs(q).sum(),np.sign(q)@s[:,:16].sum(1)/abs(q).sum())
r=1-.08*(1-.72**(2*np.arange(64)))/.28
print('r9, hold, one irreversible switch',r[8],r.sum(),r@(2*.9**np.arange(64)-1))
v=np.indices((2,2,2)+8*(3,)).reshape(11,-1).T
n=len(v);noisy=v[:,0]+1;first=v[:,1]+1;sign=v[:,2]*2-1
prob=np.prod(np.where(v[:,3:]==0,.5,.25),axis=1)/8
w=np.zeros((n,3));e=w.copy();base=np.zeros(n);theta=np.zeros(n);seen=np.zeros(n,int);old=np.zeros(n)
L=(1-5.4375/10)**2-.16
for t in range(12):
 if t in (0,11):g=np.zeros(n,int); y=np.ones(n)
 elif t<3:g=first if t==1 else 3-first;y=sign
 else:
  code=v[:,t];g=np.where(code==0,3-noisy,noisy);y=np.where(code==1,1,-1)
 e=.8*e+np.eye(3)[g]-soft(w);w+=1.5*(-L-base)[:,None]*e;base+=.1*(-L-base)
 active=g==noisy;train=active&(seen%2==1)
 new=theta+.25*(y-theta)
 point=np.where(train,((old-theta)**2-(old-new)**2)/3,0.)
 old=np.where(active&~train,y,old);theta=np.where(train,new,theta);seen+=active
 if t==11:point[:]=7/48
 e*=.8; w+=1.5*(L-base)[:,None]*e; d=.75*point[:,None]*e
 if t!=11:w+=d
 base+=.1*(L+.5*point-base)
p=soft(w);delta=soft(w+d)-p;pred=p*(d-(p*d).sum(-1,keepdims=True))
def diff(x):return .5*(x[:,1]-x[:,2])
split=np.sign(diff(pred))!=np.sign(diff(d));real=diff(delta); ok=abs(real)>=.001
print('histories, mass, usable, split mass, count, max_abs, U_between, scores',n,prob.sum(),prob[ok].sum(),prob[split].sum(),split.sum(),abs(real[split]).max(),prob[(d[:,0]-d[:,1])*(d[:,0]-d[:,2])<0].sum(), [float(prob@(ok*np.sign(real)*np.sign(diff(k)))) for k in [d,pred]])
