import sys,json,numpy as np
sys.path.insert(0,"scripts")
import jax
jax.config.update("jax_default_matmul_precision","highest")
jax.config.update("jax_enable_x64",False)
import exp19depth_shared as s
old=json.load(open("docs/results/foresight-depth/shared/summary.json"))
rows=[]
for name,same in (('separate',False),('same',True)):
 r,cue,k,rank,audit=s.live(s.BASE+np.arange(s.COUPLES),same)
 ok=r['ready'].all(1)
 print(name,'match',json.loads(json.dumps(dict(s.table(r,cue,k,rank),checks=audit)))==old[name], 'eligible',ok.sum(),'same ranks all/ok', (rank[:,0]==rank[:,1]).all(1).sum(), ((rank[:,0]==rank[:,1]).all(1)&ok).sum(),flush=True)
 rows.append((r,cue,k,rank,audit))
def metrics(a,subset):
 r,cue,k,rank,audit=a
 good=r['ready'].all(1)&subset
 def probs(x):
  x=x.astype(float)
  p=np.exp(x-x.max(axis=2,keepdims=True));return p/p.sum(axis=2,keepdims=True)
 def con(x):
  u=np.take_along_axis(x,cue,axis=-1)
  return (u[...,0]-u[...,1])/2
 p=probs(r['off'])
 d=r['d'].astype(float); other=p[:,::-1]
 def stat(step,g):
  true=con(probs(r['off']+step)-p)
  den=np.abs(true).sum(1)*good
  num=(np.abs(true)-np.sign(con(g))*true).sum(1)*good
  v=num.sum()/den.sum()
  return np.r_[v, (num-v*den)/den.mean()]
 own=stat(d,d)
 borrowed=stat(d[:,::-1],d[:,::-1])
 oth=stat(d,other*(d-(other*d).sum(2,keepdims=True)))
 return np.array([borrowed-own,oth-own])
def show(label,stats):
 sd=stats[:,1:].std(axis=1,ddof=1)/np.sqrt(stats.shape[1]-1)
 print(label, 'B2,B4',stats[:,0], '97.5pct intervals',np.c_[stats[:,0]-2.2414*sd,stats[:,0]+2.2414*sd])
either=np.ones(len(cue),bool)
both=rows[0][0]['ready'].all(1)&rows[1][0]['ready'].all(1)
equal=(rows[0][3][:,0]==rows[0][3][:,1]).all(1)
print("both eligible",both.sum(),"both, different ranks",sum(both&~equal))
for label,mask in [('all',either),('common',both),('common-distinct',both&~equal)]:
 u,v=(metrics(a,mask) for a in rows)
 show(label+' independent',u);show(label+' matched',v);show(label+' independent-minus-matched paired',u-v)
