"""Phase 1 experiment 18. Run on Linux via scripts/run_jax.sh."""
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import resource
import time
import traceback

import jax
import numpy as np

from exp05_forager import ROOT, git
from exp16_new_rule import arguments, exemplars
from exp17_adaptation import batch, describe, inspect
from fluctlight.scoring_stats import CELLS, SEED, contrasts, sizing, judge
from fluctlight.nutrient_stats import require, stats

PLAN = ROOT / "docs/experiments/phase1-scoring.md"
PILOT = ROOT / "docs/results/scoring/pilot"
BASE = dict(dry=48_000_000, pilot=49_000_000, confirm=50_000_000)


def sample(stage, n):
    seeds = np.arange(n) + BASE[stage]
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


def setup(report):
    if report["stage"] == "pilot":
        return 512
    pilot = json.loads((PILOT/"summary.json").read_text())
    rows = np.genfromtxt(PILOT/"paired.csv", delimiter=",", names=True)
    v = contrasts(rows)
    for k, data in v.items():
        np.testing.assert_array_equal(data, rows[k])
    size = sizing(v)
    require(len(rows)==512 and pilot["stage"]=="pilot" and pilot["status"]=="ok"
            and size==pilot["design"], "invalid pilot")
    report.update(design=size, pilot_id=pilot["exp_id"], pilot_commit=pilot["git_commit"])
    return size["n"]


def digest(x):
    return hashlib.sha256(x.tobytes()).digest()


def prefix(r):
    # Compare all common fields, including the signal actually scored.
    return {k:digest(v[:,:128]) for k,v in r.items()}


def check_initial(name, z, r, k, ref):
    """P and Q must agree through both choices and prediction at visit two."""
    after = k[:,128:]
    counts = after.cumsum(1)
    before = k[:,:128].any(1)
    train = "_train_" in name
    first = np.where(train & before, 1, 2)
    mark = after & (counts == first[:,None])
    time = np.where(mark.any(1), mark.argmax(1)+129, 0)
    if "_save_" in name or "_old_" in name:
        # Align to P's clock, including the full path when there is no training.
        if "_save_" in name:
            ref.clear()
            ref["stop"] = np.where(time==0, 256, time)
        mask = np.arange(128,256) < ref["stop"][:,None]
        for key in ("gate","side","probs","seen","theta","held","visits","progress","loss"):
            d = digest(r[key][:,128:][mask])
            if "_save_" in name:
                ref[key] = d
            else:
                require(d==ref[key], "P/Q prefix "+key)
    shift = r["scored"][:,128:] - r["progress"][:,128:]
    changed = mark & before[:,None] & (name=="rule_old_on" or name=="rule_old_off")
    require(np.array_equal(shift!=0, changed), "score changed outside the planned event")
    np.testing.assert_array_equal(r["scored"][:,:128], r["progress"][:,:128])
    i,j = np.nonzero(mark)
    roles = np.argmax(z["roles"]==0,axis=1)
    denom = (r["visits"][i,j+128]>0).sum(1)
    expected = np.where(before[i] & ("_save_" not in name), -1/16, 7/16)
    if name.startswith("same"):
        expected[:] = 0.
    score = r["scored"][i,j+128]
    np.testing.assert_allclose(score, expected/denom, atol=1e-7, rtol=0)
    if "_old_" in name:
        np.testing.assert_array_equal(r["held"][i,j+128,roles[i]], z["new"][i]
                                      if name.startswith("rule") else np.zeros(len(i)))
    return time, shift


def experiment(out, report):
    stage, n = report["stage"], report["n"]
    dry = stage=="dry"
    z = sample(stage,n)
    prior = {}
    if stage=="confirm":
        with np.load(PILOT/"inputs.npz") as f:
            prior = dict(f)
        for key,v in sample("pilot",512).items():
            np.testing.assert_array_equal(prior[key],v)
    for key in ("marks","noise","distractor","scrambled","seed"):
        x = np.concatenate([prior[key],z[key]]) if prior else z[key]
        require(np.isfinite(x).all() and len({digest(row) for row in x})==len(x), key)
    if not dry:
        np.savez_compressed(out/"inputs.npz", **z)
    cols = dict(index=np.arange(n), seed=z["seed"])
    records, traces, ref = {}, {}, {}
    first = None
    report.update(cells={}, max_error=0.)
    for name in CELLS:
        world, mode = name.split("_",1)
        roles,x,y,noise = arguments(z,world,dry)
        food = np.full((*x.shape,3),1.125,np.float32)
        args = roles,x,y,noise,food
        r = jax.device_get(batch(*args,mode))
        if not r["alive"].all() and not dry:
            np.savez_compressed(out/"death.npz", cell=name, seed=z["seed"],
                                gate=r["gate"],side=r["side"],alive=r["alive"],
                                dead=np.argwhere(~r["alive"]))
        report["max_error"] = max(report["max_error"],inspect(args,mode,r))
        r.setdefault("scored",r["progress"])
        if dry:
            print(name,r["gate"].shape,r["weights"].shape,r["weights"].dtype)
            continue
        past = prefix(r)
        if first is None:
            first = past
        require(first==past,"history mismatch "+name)
        k = roles[np.arange(n)[:,None],r["gate"]]==0
        time, shift = check_initial(name,z,r,k,ref)
        info = describe("b",name,z,r,cols,records,traces)
        info["no_training"] = int((time==0).sum())
        info["first_training_mean_if_seen"] = float(time[time>0].mean()) if time.any() else None
        info["replaced"] = int((shift!=0).sum())
        c = np.where(k[:,128:],r["scored"][:,128:],0.)
        actual = c.sum(1,dtype=float)
        adjustment = shift.sum(1,dtype=float)
        np.testing.assert_allclose(actual,cols[name+"_C"]+adjustment,rtol=0,atol=1e-7)
        for tag,v in dict(score=actual, adjustment=adjustment, first_training=time).items():
            cols[name+"_"+tag] = v
        info.update(score=stats(actual),adjustment=stats(adjustment))
        if name.startswith("rule") and name.endswith("_on"):
            traces[name+"_score"] = c.cumsum(1,dtype=float)
        report["cells"][name] = info
        print(name,"audited",info["replaced"],flush=True)
        del r,args,c,shift,k
    if dry:
        return
    for name,a in records.items():
        if name.endswith("_off"):
            np.testing.assert_array_equal(a,records["rule_save_off"])
        if name.startswith("same_") and name.endswith("_on"):
            np.testing.assert_array_equal(a,records["same_save_on"])
    values = contrasts(cols)
    cols.update(values)
    report.update(judge(values))
    if stage=="pilot":
        report["design"] = sizing(values)
    idx = np.asarray(exemplars(values["D"]))
    report["examples"] = idx.tolist()
    np.savez_compressed(out/"decisions.npz", **records)
    np.savez_compressed(out/"examples.npz", index=idx, **{k:v[idx] for k,v in traces.items()})
    with (out/"paired.csv").open("w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(cols)
        writer.writerows(zip(*cols.values(),strict=True))
    from fluctlight.scoring_plot import plot
    plot(report,out/"effects.png")
    print(report["design"],report["primary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--stage", choices=("pilot", "confirm"))
    opts = parser.parse_args()
    stage = "dry" if opts.dry_run else opts.stage
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"]/2**20, 2)

    report = dict(study="18", stage=stage, dtype="float32", tf32_disabled=jax.config.jax_default_matmul_precision == "highest",
                  jax=jax.__version__, numpy=np.__version__, device=device.device_kind,
                  seed_base=BASE[stage], bootstrap_seed=SEED, draws=20000, god_experiment=False,
                  status="failed", rooms=256, switch_room=129, conditions=CELLS)
    if opts.dry_run:
        report.update(n=2, rooms=1)
        experiment(None, report)
        print("dry-run peak MiB", peak(), "max error", report["max_error"])
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp18_{stage}_%Y%m%d_%H%M%S")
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
                eid, stamp, sha[:7], "exp18_jax", report["status"],
                f"world={BASE[stage]}+i ({stage};N={report.get('n','?')})","float32",
                report["tf32_disabled"], vram, seconds, f"host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"
            ])


if __name__ == "__main__":
    main()
