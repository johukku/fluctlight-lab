"""Archive-only audit and graphics for Exp 27. No JAX, no choice sampling."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fluctlight import return_stats as st
from fluctlight.return_audit import PARTS, STAGES, replay, require
from fluctlight.return_check import verify

ROOT = Path(__file__).resolve().parents[1]/"docs/results/return/confirm"
ARMS = ("off","all","visual","body")


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def stats(x):
    x = np.asarray(x,float)
    return {"mean":float(x.mean()),"sd":float(x.std(ddof=1)), "positive":int((x>0).sum()),
            "zero":int((x==0).sum()),"negative":int((x<0).sum())}


def describe(x):
    a = np.asarray(x,float)
    return {**{name:stats(a[:,j]) for j,name in enumerate(ARMS)},
            "all-off":stats(a[:,1]-a[:,0]),"all-visual":stats(a[:,1]-a[:,2]),
            "body-off":stats(a[:,3]-a[:,0]),"visual-off":stats(a[:,2]-a[:,0]),
            "interaction":stats(a[:,1]-a[:,2]-a[:,3]+a[:,0])}


def audit(root, summary, u, z):
    n = summary["units"]
    require(summary["status"]=="ok" and summary["stage"]=="confirm", "need finished confirmation")
    np.testing.assert_array_equal(u["seed"], np.arange(n)+summary["seed_base"])
    np.testing.assert_array_equal(z["seed"], u["seed"])
    check = verify(z)
    np.testing.assert_array_equal(check.pop("counts"),u["counts"])
    primary = st.assess(z)
    require(primary == summary["primary"], "different primary decision")
    for k,v in st.primary_rows(z).items():
        np.testing.assert_array_equal(v,u[k])
    report = {"exp_id":summary["exp_id"],"git_commit":summary["git_commit"],"primary":primary,
              "independent":check, "windows":{}, "metrics":{}}
    m=report["metrics"]
    a = z["action"]
    active = a>=0
    m["R"]=describe(u["counts"])
    m["opportunities"]=describe(u["opportunities"])
    m["R_life"]=describe(st.crossings(z["y"],z["x"],a)[1])
    report["rates"]={}
    for j,name in enumerate(ARMS):
        den = u["opportunities"][:,j]
        num = u["counts"][:,j]
        use = den>0
        report["rates"][name]={"pooled":float(num.sum()/den.sum()), "missing":int((~use).sum()),
                               "per_world":stats(num[use]/den[use])}
    diff = a[:,1]!=a[:,0]
    first = np.where(diff.any(1),diff.argmax(1)+1,0)
    report["first_action_difference"]=np.bincount(first,minlength=97).tolist()
    report["difference_histogram"]={str(x):int((u["difference"]==x).sum()) for x in np.unique(u["difference"])}
    report["first_reward_by13"]=int((z["delivered"][:,1,:13]!=0).any(1).sum())
    report["first_by14"]=int(diff[:,:14].any(1).sum())
    report["ever_different"]=int(diff.any(1).sum())
    report["same_count_changed_path"]=int(((u["difference"]==0)&diff[:,:14].any(1)).sum())
    for t,title in [(14,"14"),(96,"life")]:
        for key,arr in {"eat":z["eaten"],"eat_choices":a==4,"steps":active,
                        "stationary":active & (np.diff(z["x"],prepend=8,axis=2)==0) &
                        (np.diff(z["y"],prepend=8,axis=2)==0),
                        "paid":z["delivered"],"progress":z["progress"],
                        "clips":z["clipped"]}.items():
            m[title+"_"+key]=describe(arr[:,:,:t].sum(2,dtype=float))
        for key in ("alive","baseline"):
            m[title+"_"+key]=describe(z[key][:,:,t-1])
        m[title+"_energy"]=describe(z["body"][:,:,t-1]+z["reserve"][:,:,t-1])
    m["R_by7"]=describe(st.crossings(z["y"][:,:,:7],z["x"][:,:,:7],a[:,:,:7])[1])
    p=u["probes"]
    m["probe_mse"]=describe(((p-[1,0,0,1])**2).mean(2))
    rr,rl,lr,ll = p.transpose(2,0,1)
    m["both"]=describe((rr>rl)&(ll>lr))
    m["four"]=describe((rr>rl)&(ll>lr)&(rr>lr)&(ll>rl))
    for j,period in enumerate(STAGES):
        w = {part:describe(u["parts"][:,:,j,k]) for k,part in enumerate(PARTS)}
        w["same_cells"]=describe(u["same_cells"][:,:,j])
        report["windows"][period]=w
    d=u["difference"]
    chosen = dict(typical=int(np.argmin(abs(d-d.mean()))), extreme=int(np.argmax(abs(d))))
    require(chosen==summary["examples"],"example selection")
    report["examples"]={k:{"index":v,"seed":int(u["seed"][v]),"R":u["counts"][v].tolist(),
                           "first":int(first[v])} for k,v in chosen.items()}
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--audit",type=Path)
    parser.add_argument("--draw",type=Path)
    parser.add_argument("--root",type=Path,default=ROOT)
    args=parser.parse_args()
    root=args.root
    files=sorted((root/"records").glob("*.npz"))
    if args.dry_run:
        z=read(files[0])
        a=z["action"][:2,:,:2]
        np.testing.assert_array_equal(z["delivered"][:2,0,:2],0)
        print("two recorded steps",a.shape,"peak VRAM 0 MiB (CPU)")
        return
    summary=json.loads((root/"summary.json").read_text())
    u=read(root/"units.npz")
    records=[]
    errors={}
    for file in files:
        record=read(file)
        if args.audit:
            rows=replay(record["food"],record["split"],record,errors)
            ix=record["seed"]-summary["seed_base"]
            for key,val in rows.items():
                np.testing.assert_allclose(val,u[key][ix],atol=1e-10,rtol=0,err_msg=key)
        records.append(record)
    z={k:np.concatenate([r[k] for r in records]) for k in records[0]}
    report=audit(root,summary,u,z)
    print("Recount OK",report["exp_id"],report["primary"],report["examples"])
    if args.audit:
        report["replay_max"]=errors
        args.audit.write_text(json.dumps(report,allow_nan=False,indent=1)+"\n")
    if args.draw:
        args.draw.mkdir(exist_ok=True,parents=True)
        draw(args.draw,report,z,u)


if __name__=="__main__":
    main()
