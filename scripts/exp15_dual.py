"""Run a preplanned experiment 15 study on Linux; never pool the two studies."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from functools import partial
import json
import math
import resource
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from exp05_forager import ROOT, git
from exp14_paid_cue import describe, run_cell
from fluctlight.cue_stats import DRAWS, compare, design, inputs
from fluctlight.models import paid_cue as cue, zones
from fluctlight.nutrient_stats import require, stats
from fluctlight.zone_reference import check_zones

PLAN = ROOT / "docs/experiments/phase1-dual.md"
BASES = {"a": dict(dry=33_000_000, pilot=34_000_000, confirm=35_000_000),
         "b": dict(dry=36_000_000, pilot=37_000_000, explore=38_000_000)}
KEYS = {"a": ("sensitivity_pt","survival_pt"), "b": ("vs_noise_pt","vs_known_pt")}
BOOT = {"a": 150001, "b": 150002}
TARGET = {"a": 1., "b": 2.}
GATES = {"hunger": ("learn","hunger"), "off": ("learn","off"),
         "constant": ("learn","constant"), "fixed": ("fixed","hunger"), "direct": ("direct","off")}


def zone_inputs(stage, n):
    seeds = np.arange(n)+BASES["b"][stage]
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        roles = rng.permutation(3).astype(np.int32)
        bits = rng.integers(0,2,129).astype(np.int32)*2-1
        x, s, independent = bits[:64], bits[64], bits[65:]
        y = np.column_stack([np.zeros_like(x),s*x,independent])[:,roles]
        noise = np.column_stack([rng.gumbel(size=(64,3)),rng.logistic(size=64)]).astype(np.float32)
        limit = 1 if stage == "dry" else 64
        rows.append((roles,x[:limit],s,y[:limit],noise[:limit]))
    return dict(seed=seeds, **dict(zip(("roles","marks","code","outcomes","noise"),
                                        map(np.stack,zip(*rows)), strict=True)))


def sample(study, stage, n):
    return inputs(stage, n, bases=BASES["a"]) if study=="a" else zone_inputs(stage,n)


def sizing(study, cols):
    return design([np.std(cols[key], ddof=1) for key in KEYS[study]],target=TARGET[study])


def setup(report, pilot):
    study, stage = report["study"], report["stage"]
    if stage in ("dry","pilot"):
        return 2 if stage=="dry" else 128
    p = json.loads((pilot/"summary.json").read_text())
    require(p["study"]==study and p["stage"]=="pilot" and p["n"]==128 and p["status"]=="ok",
            "missing successful pilot")
    rows = np.genfromtxt(pilot/"paired.csv", delimiter=",", names=True)
    calc = sizing(study, rows)
    require(len(rows)==128 and calc==p["design"], "pilot size mismatch")
    report.update(design=calc, pilot_id=p["exp_id"], pilot_commit=p["git_commit"])
    return calc["n"]


def archive(out, name, pair):
    np.savez_compressed(out/f"traces_{name}.npz",
                        **{x+"_"+k: v for x, r in pair.items() for k,v in r.items()})


def evaluate_gate(weights, gate, body):
    # Identical function to the binary gate, with no sampling or state mutation.
    f = cue.gate_features(jnp.float32(body),gate)
    prob = jax.vmap(lambda w: cue.choose(w,f,0.)[1])(jnp.asarray(weights))
    return np.asarray(prob, dtype=float)


def study_a(data, report, cols, out):
    for key,(mode,gate) in GATES.items():
        pair = {}
        for world in ("signal","random"):
            name = key+"_"+world
            r, err = run_cell(data,world,mode,gate=gate)
            report["max_error"] = max(report["max_error"], err)
            pair[world] = r
            if out is None:
                print(name,r["look"].shape,r["weights"].shape,r["weights"].dtype)
                continue
            info = describe(name,r,cols,data["code"])
            if mode != "direct":
                w = r["weights"][:,3]
                hi, lo = [evaluate_gate(w,gate,b) for b in (9.,1.)]
                cols[name+"_high"], cols[name+"_low"] = hi, lo
                feats = np.maximum(0., 1.-np.array([9.,1.])/10.) if gate=="hunger" else [.4,.4]
                for actual,h in zip((hi,lo),feats,strict=True):
                    logits = w[:,0].astype(float)
                    if gate!="off":
                        logits += h*w[:,3]
                    np.testing.assert_allclose(actual, 1/(1+np.exp(-logits)),rtol=0,atol=5e-7)
                cols[name+"_gap"] = 100*(hi-lo)
                info.update(high=stats(hi),low=stats(lo),gap=stats(100*(hi-lo)))
            report["cells"][name] = info
        if mode in ("direct","fixed"):
            for k in ("look","side","body","reserve","alive","spent","eaten"):
                require(np.array_equal(pair["signal"][k],pair["random"][k]),"control "+k)
        if out is not None:
            archive(out,key,pair)
    if out is not None:
        for world in ("signal","random"):
            for gate in ("constant","off","fixed"):
                require((cols[f"{gate}_{world}_gap"]==0).all(), "spurious sensitivity")
        cols["sensitivity_pt"] = cols["hunger_signal_gap"]-cols["off_signal_gap"]
        cols["survival_pt"] = 100*(cols["hunger_signal_alive"]-cols["off_signal_alive"])


@partial(jax.jit,static_argnums=(4,5))
def zone_batch(roles,marks,labels,noise,ecology,mode):
    return jax.vmap(lambda a,b,c,d: zones.rollout(a,b,c,d,ecology,mode))(roles,marks,labels,noise)


def zones_cell(data, ecology, mode):
    args = [data[k] for k in ("roles","marks","outcomes","noise")]
    parts = []
    for i in range(0,len(args[0]),256):
        parts.append(jax.device_get(zone_batch(*(a[i:i+256] for a in args),ecology,mode)))
    r = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    require(all(np.isfinite(x).all() for x in r.values()) and r["finite"].all(),"invalid step")
    require(np.abs(r["trace"]).max() <= 5.001,"trace bound")
    err = check_zones(*args,ecology,mode,r)
    require(np.isfinite(err) and err<=5e-5,"reference mismatch")
    require(np.all(r["alive"]) if ecology=="equal" else True,"matched food death")
    for k in ("weights","trace","visits","theta","held","baseline","food_total"):
        require((np.diff(r[k],axis=1)[~r["alive"][:,:-1]]==0).all(),"dead drift "+k)
    require((r["progress"][r["change"]!=0]==0).all(),"reward for changing evaluation set")
    residual = np.diff(r["loss"],axis=1,prepend=0.)+r["progress"]-r["change"]
    require(abs(residual).max()<1e-6, "held-out loss ledger")
    return r, float(err)


def zone_summary(data,r,key,cols):
    n = len(r["gate"])
    arr = np.arange(n)
    gate = r["gate"]
    roles = np.where(gate>=0,data["roles"][arr[:,None],gate],-1)
    before = np.column_stack([np.full(n,6.),r["body"][:,:-1]])
    selected = (gate>=0) & (before<4)
    visits = r["visits"]
    info = dict(steps=int((gate>=0).sum()+(r["side"]>=0).sum()),clips=int(r["clips"].sum()),
                survived=int(r["alive"][:,-1].sum()),intake=stats(r["eaten"].sum(1)),
                no_intake=int((r["eaten"].sum(1)==0).sum()),hungry=int(selected.sum()))
    cols[key+"_alive"] = r["alive"][:,-1].astype(int)
    cols[key+"_intake"] = r["eaten"].sum(1)
    for role, name in enumerate("KUN"):
        idx = np.argmax(data["roles"]==role,axis=1)
        dest = roles==role
        count = dest.sum(1)
        theta = r["theta"][arr,:,idx].astype(float)
        v = visits[arr,:,idx]
        if role == 1:
            loss = (theta-data["code"][:,None])**2
            require(np.allclose(loss,.75**(2*np.maximum(v-1,0)),atol=1e-6,rtol=0),"U learning curve")
            learned = loss<=.1
            hit = np.where(learned.any(1),learned.argmax(1)+1,0)
            valid = (hit>=8)&(hit<=56)&(gate[arr,np.clip(hit+7,0,63)]>=0)
            sub = np.flatnonzero(valid)
            rows = dest[sub[:,None],hit[sub,None]+np.arange(-8,8)]
            prev, later = rows[:,:8].sum(1), rows[:,8:].sum(1)
            info["mastery"] = dict(reached=int((hit>0).sum()),eligible=len(sub),
                before=int(prev.sum()),after=int(later.sum()), lost=int((np.diff(learned.astype(int),axis=1)<0).sum()),
                regained=int(np.maximum(np.sum(np.diff(learned.astype(int),axis=1)>0,axis=1)-1,0).sum()))
            cols[key+"_mastered"] = hit
        else:
            loss = theta**2 + (1 if role==2 else 0)
        cols[key+"_"+name] = count
        info[name] = dict(count=stats(count),blocks=dest.reshape(n,4,16).sum((0,2)).tolist(),
                          hungry=int((selected&dest).sum()),progress=stats((r["progress"]*dest).sum(1)),
                          loss=stats(loss[:,-1]))
    return info


def study_b(data, report, cols, out):
    for mode in zones.MODES:
        pair = {}
        for ecology in zones.ECOLOGIES:
            r, err = zones_cell(data,ecology,mode)
            pair[ecology] = r
            report["max_error"] = max(report["max_error"],err)
            key = mode+"_"+ecology
            if out is None:
                print(key,r["gate"].shape,r["weights"].shape,r["weights"].dtype)
            else:
                report["cells"][key] = zone_summary(data,r,key,cols)
        if out is not None:
            archive(out,mode,pair)
    if out is not None:
        for key,ref in zip(KEYS["b"],"NK",strict=True):
            def gap(mode):
                return cols[mode+"_equal_U"]-cols[mode+"_equal_"+ref]
            cols[key] = 100*(gap("progress")-gap("off"))/64


def pilot_dir(study):
    return ROOT / f"docs/results/dual/{study}/pilot"


def experiment(out, report):
    study, n, stage = report["study"], report["n"], report["stage"]
    data = sample(study,stage,n)
    previous = {}
    if stage not in ("pilot","dry"):
        with np.load(pilot_dir(study)/"inputs.npz") as z:
            previous = dict(z)
        for k, v in sample(study,"pilot",128).items():
            require(np.array_equal(previous[k],v),"pilot changed "+k)
    for k in ("seed","noise","target","random") if study=="a" else ("seed","noise","marks","outcomes"):
        a = data[k] if not previous else np.concatenate([previous[k],data[k]])
        require(np.isfinite(a).all(),"nonfinite "+k)
        if out is not None:
            require(len({v.tobytes() for v in a})==len(a),"duplicate "+k)
    if out is not None:
        np.savez_compressed(out/"inputs.npz",**data)
    cols = dict(index=np.arange(n), seed=data["seed"], code=data["code"])
    report.update(cells={}, max_error=0.)
    (study_a if study=="a" else study_b)(data,report,cols,out)
    if out is None:
        return
    report["primary"] = compare(cols,keys=KEYS[study],seed=BOOT[study])
    if study=="a":
        entry = report["primary"]["survival_pt"]
        k = min(entry["positive"],entry["negative"])
        m = entry["positive"]+entry["negative"]
        prob = min(1., 2*sum(math.comb(m,i) for i in range(k+1))/(1<<m))
        entry["two_sided_p"] = prob
        if prob >= .025:
            entry["verdict"] = "inconclusive"
    if stage=="pilot":
        report["design"] = sizing(study,cols)
    with (out/"paired.csv").open("w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(cols)
        writer.writerows(zip(*cols.values(),strict=True))
    from fluctlight.dual_plot import plot
    plot(report,out/"effects.png")
    print(report["design"],report["primary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=("a","b"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--stage", choices=("pilot", "confirm", "explore"))
    args = parser.parse_args()
    stage = "dry" if args.dry_run else args.stage
    study = args.study
    if stage not in BASES[study]:
        parser.error("Use confirm for A and explore for B")
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"] / 2**20, 2)

    report = dict(stage=stage, dtype="float32", tf32_disabled=jax.config.jax_default_matmul_precision == "highest",
                  jax=jax.__version__, numpy=np.__version__, device=device.device_kind,
                  study=study, seed_base=BASES[study][stage], bootstrap_seed=BOOT[study], draws=DRAWS,
                  god_experiment=False, status="failed")
    if args.dry_run:
        report.update(n=2)
        experiment(None, report)
        print("dry-run peak MiB", peak(), "max error", report["max_error"])
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp15{study}_{stage}_%Y%m%d_%H%M%S")
    sha = git("rev-parse", "HEAD")
    out = ROOT / "runs" / eid
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    stamp = now.isoformat(timespec="seconds")
    report.update(exp_id=eid, git_commit=sha, timestamp=stamp, rooms=32 if study=='a' else 64,
                  max_steps=96 if study=='a' else 128, modes=list(GATES) if study=='a' else zones.MODES)
    print(eid, sha, flush=True)
    try:
        report["n"] = setup(report, pilot_dir(study))
        (out / "prediction.md").write_text(PLAN.read_text() + "\n---\n\n実行前の設定\n\n```json\n"
            + json.dumps({k:v for k,v in report.items() if k != "status"}, indent=2) + "\n```\n")
        experiment(out, report)
        report["status"] = "ok"
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        seconds = round(time.perf_counter()-start, 4)
        rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 2)
        vram = peak()
        report.update(duration_sec=seconds, peak_vram_mib=vram, peak_rss_mib=rss)
        (out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
        base = BASES[study][stage]
        with (ROOT / "runs/registry.csv").open("a", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerow([
                eid, stamp, sha[:7], f"exp15{study}_jax", report["status"],
                f"world={base}+i ({stage};N={report.get('n','?')})", "float32",
                report["tf32_disabled"], vram, seconds, f"host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"
            ])


if __name__ == "__main__":
    main()
