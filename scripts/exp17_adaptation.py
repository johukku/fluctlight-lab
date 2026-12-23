"""Phase 1 experiments 17A and 17B. Run on Linux via scripts/run_jax.sh."""
import argparse
import csv
import datetime as dt
import fcntl
from functools import partial
import json
import resource
import time
import traceback

import jax
import numpy as np

from exp05_forager import ROOT, git
from exp16_new_rule import arguments, exemplars
from fluctlight.adaptation_reference import check_adaptation
from fluctlight.adaptation_stats import CELLS, SEED, contrasts, sizing, judge
from fluctlight.models import zones
from fluctlight.nutrient_stats import require, stats

PLAN = ROOT / "docs/experiments/phase1-adaptation.md"
BASE = {"a": dict(dry=42_000_000, pilot=43_000_000, confirm=44_000_000),
        "b": dict(dry=45_000_000, pilot=46_000_000, confirm=47_000_000)}
DELTA = 3/128
HALF = 128


def sample(study, stage, n):
    seeds = np.arange(n) + BASE[study][stage]
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        roles = rng.permutation(3).astype(np.int32)
        bits = rng.integers(0, 2, 642).astype(np.int32)*2-1
        draws = np.column_stack([rng.gumbel(size=(256,3)), rng.logistic(size=256)])
        rows.append((roles, bits[:256], bits[256], bits[257], bits[258:514],
                     bits[514:], draws.astype(np.float32)))
    names = ("roles","marks","old","new","distractor","scrambled","noise")
    return dict(seed=seeds, **{k:np.stack(v) for k,v in zip(names,zip(*rows),strict=True)})


def inputs(z, name, dry):
    if name in CELLS["a"]:
        world = "same"
        mode = "stop" if name in ("stop","hold") else "adapt"
    else:
        world, mode = name.split("_",1)
    roles,x,y,noise = arguments(z, world, dry)
    amounts = np.full((256,3),1.125,np.float32)
    if name in ("flip","stop","stay","hold"):
        amounts[:128] += [-DELTA,DELTA,0]
    if name in ("flip","stop","late"):
        amounts[128:] += [DELTA,-DELTA,0]
    elif name in ("stay","hold"):
        amounts[128:] += [-DELTA,DELTA,0]
    food = np.take_along_axis(amounts[None,:x.shape[1]],roles[:,None,:],axis=2)
    require((food.sum(2)==3.375).all(),"unequal stock")
    return (roles,x,y,noise,food),mode


@partial(jax.jit, static_argnums=(5,))
def batch(roles,x,y,noise,food,mode):
    def run(a,b,c,d,e):
        return zones.rollout(a,b,c,d,"equal","progress",schedule="recent",meals=e,protocol=mode)
    return jax.vmap(run)(roles,x,y,noise,food)


def inspect(args, mode, r):
    require(r["finite"].all() and all(np.isfinite(a).all() for a in r.values()), "nonfinite")
    require(r["alive"].all() and (r["spent"]==1.125).all(), "death or truncated cost")
    require(np.abs(r["trace"]).max() <= 5.001, "trace bound")
    require((r["progress"][r["change"]!=0]==0).all(),"paid validation")
    residual = np.diff(r["loss"],axis=1,prepend=0.)+r["progress"]-r["change"]
    require(abs(residual).max() < 1e-6, "loss accounting")
    err = float(check_adaptation(*args,mode,r))
    require(np.isfinite(err) and err <= 5e-5, "independent reconstruction")
    if mode=="stop":
        require((r["weights"][:,128:]==r["weights"][:,127:128]).all(),"frozen drift")
    return err


def describe(study, name, z, r, cols, records, traces):
    idx = np.arange(len(z["seed"]))
    choice = z["roles"][idx[:,None],r["gate"]]
    records[name] = (2*r["gate"]+r["side"]).astype(np.uint8)
    k = np.argmax(z["roles"]==0,1)
    pk = r["probs"][idx,:,k]
    blocks = {}
    for code,tag in enumerate("KUN"):
        count = (choice==code).reshape(len(idx),4,64).sum(2)
        blocks[tag] = count.sum(0).tolist()
        if tag!="N":
            for j in range(4):
                cols[f"{name}_{tag}{j}"] = count[:,j]
    after = (choice[:,128:]==0)
    before = (choice[:,:128]==0).sum(1)
    first = np.where(after.any(1),after.argmax(1)+129,0)
    info = dict(steps=2*int(choice.size), survived=int(r["alive"][:,-1].sum()),
                clips=int(r["clips"].sum()), blocks=blocks,
                first_half_no_K=int((before==0).sum()), second_half_no_K=int((first==0).sum()))
    data = dict(first_K=first, probability=pk[:,128:].mean(1,dtype=float),
                intake=r["eaten"].sum(1,dtype=float))
    if study=="a":
        # Compare both meal sizes at the SAME pre-meal body. No state is written back.
        pre = np.column_stack([np.full(len(idx),6.),r["body"][:,:-1]])
        body = np.maximum(1.,pre-.5625)
        low,high = [np.minimum(10.,body+1.125+d)-.5625 for d in (-DELTA,DELTA)]
        improvement = (1-body/10)**2 - (1-r["body"].astype(float)/10)**2
        data.update(end_body=r["body"][:,-1], reserve=r["reserve"][:,-1],
                    saturated=(body+r["eaten"]>10).sum(1), blind=(low==high).sum(1),
                    benefit=improvement[:,128:].mean(1),
                    available=((1-low[:,128:]/10)**2-(1-high[:,128:]/10)**2).mean(1))
        data["reversed"] = ((cols[name+"_U1"]>cols[name+"_K1"]) &
                            (cols[name+"_K3"]>cols[name+"_U3"])).astype(int)
        if name in ("flip","stay","stop"):
            traces[name+"_body"] = r["body"].copy()
            traces[name+"_p"] = pk.copy()
    else:
        c = np.where(after,r["progress"][:,128:],0.)
        loss = (r["theta"][idx,-1,k].astype(float) -
                (z["new"] if name.startswith("rule") else 0))**2
        data.update(C=c.sum(1,dtype=float), loss=loss,
                    change=np.where(after,r["change"][:,128:],0.).sum(1,dtype=float))
        info["learned"] = int((loss<=.1).sum())
        if name.startswith("rule"):
            traces[name+"_C"] = c.cumsum(1,dtype=float)
            traces[name+"_p"] = pk.copy()
    for tag,x in data.items():
        cols[name+"_"+tag] = x
        info[tag] = stats(x)
    return info


def pilot_dir(study):
    return ROOT/"docs/results/adaptation"/study/"pilot"


def setup(report):
    if report["stage"]=="pilot":
        return 256
    study = report["study"]
    root = pilot_dir(study)
    pilot = json.loads((root/"summary.json").read_text())
    rows = np.genfromtxt(root/"paired.csv",delimiter=",",names=True)
    size = sizing(study,rows)
    require(pilot["study"]==study and pilot["stage"]=="pilot" and pilot["status"]=="ok"
            and len(rows)==256 and size==pilot["design"],"invalid pilot")
    report.update(design=size,pilot_id=pilot["exp_id"],pilot_commit=pilot["git_commit"])
    return size["n"]


def experiment(out, report):
    study, stage, n = report["study"],report["stage"],report["n"]
    dry = stage=="dry"
    z = sample(study,stage,n)
    previous = {}
    if stage=="confirm":
        with np.load(pilot_dir(study)/"inputs.npz") as f:
            previous = dict(f)
        for key,x in sample(study,"pilot",256).items():
            np.testing.assert_array_equal(previous[key],x)
    for key in ("marks","distractor","noise","scrambled","seed"):
        a = np.concatenate([previous[key],z[key]]) if previous else z[key]
        require(np.isfinite(a).all() and len({x.tobytes() for x in a})==len(a),"invalid "+key)
    if not dry:
        np.savez_compressed(out/"inputs.npz",**z)
    cols = dict(index=np.arange(n),seed=z["seed"])
    records,traces,prefix = {},{},{}
    report.update(cells={},max_error=0.)
    for name in CELLS[study]:
        args,mode = inputs(z,name,dry)
        r = jax.device_get(batch(*args,mode))
        err = inspect(args,mode,r)
        report["max_error"] = max(err,report["max_error"])
        if dry:
            print(name,r["gate"].shape,r["weights"].shape,r["weights"].dtype)
        else:
            if name in ("flip","late","rule_save_on"):
                prefix = {k:v[:,:128].copy() for k,v in r.items()}
            else:
                for k,v in r.items():
                    require(np.array_equal(prefix[k],v[:,:128]),"different past "+name+" "+k)
            report["cells"][name] = describe(study,name,z,r,cols,records,traces)
            print(name,"audited",err,flush=True)
        del r,args
    if dry:
        return
    pairs = ([("stop","hold")] if study=="a" else [
        ("rule_save_off","rule_train_off"),("same_save_off","same_train_off"),
        ("same_save_on","same_train_on"),("rule_save_off","same_save_off")])
    for a,b in pairs:
        require(np.array_equal(records[a],records[b]),"control mismatch "+a+" "+b)
    values = contrasts(study,cols)
    cols.update(values)
    report.update(judge(study,values))
    if stage=="pilot":
        report["design"] = sizing(study,cols)
    examples = np.array(exemplars(values["adaptation" if study=="a" else "order"]))
    report["examples"] = examples.tolist()
    np.savez_compressed(out/"decisions.npz", **records)
    np.savez_compressed(out/"examples.npz", index=examples, **{k:v[examples] for k,v in traces.items()})
    with (out/"paired.csv").open("w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(cols)
        writer.writerows(zip(*cols.values(),strict=True))
    from fluctlight.adaptation_plot import plot
    plot(report,out/"effects.png")
    print(report["design"],report["primary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=("a","b"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--stage", choices=("pilot", "confirm"))
    opts = parser.parse_args()
    study = opts.study
    stage = "dry" if opts.dry_run else opts.stage
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"]/2**20, 2)

    report = dict(stage=stage, dtype="float32", tf32_disabled=jax.config.jax_default_matmul_precision == "highest",
                  jax=jax.__version__, numpy=np.__version__, device=device.device_kind,
                  study=study, seed_base=BASE[study][stage], bootstrap_seed=SEED[study], draws=20000, god_experiment=False,
                  status="failed", rooms=256, switch_room=129, conditions=CELLS[study], delta=DELTA if study=="a" else 0)
    if opts.dry_run:
        report.update(n=2, rooms=1)
        experiment(None, report)
        print("dry-run peak MiB", peak(), "max error", report["max_error"])
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp17{study}_{stage}_%Y%m%d_%H%M%S")
    sha = git("rev-parse", "HEAD")
    out = ROOT/"runs"/eid
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    stamp = now.isoformat(timespec="seconds")
    report.update(exp_id=eid, git_commit=sha, timestamp=stamp)
    print(eid, sha, flush=True)
    try:
        report["n"] = setup(report)
        (out/"prediction.md").write_text(PLAN.read_text()+"\n---\n\n実行前の設定\n\n```json\n"
            +json.dumps({k:v for k,v in report.items() if k != "status"},indent=2)+"\n```\n")
        experiment(out, report)
        report["status"] = "ok"
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc())
        raise
    finally:
        seconds = round(time.perf_counter()-start, 4)
        rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 2)
        vram = peak()
        report.update(duration_sec=seconds, peak_vram_mib=vram, peak_rss_mib=rss)
        (out/"summary.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
        with (ROOT/"runs/registry.csv").open("a", newline="") as stream:
            fcntl.flock(stream,fcntl.LOCK_EX)
            csv.writer(stream, lineterminator="\n").writerow([
                eid, stamp, sha[:7], f"exp17{study}_jax", report["status"],
                f"world={BASE[study][stage]}+i ({stage};N={report.get('n','?')})","float32",
                report["tf32_disabled"], vram, seconds, f"host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"
            ])


if __name__ == "__main__":
    main()
