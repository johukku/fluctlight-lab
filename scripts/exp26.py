"""Phase 1 experiment 26. Use scripts/run_jax.sh on the Linux checkout."""
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import time
import traceback

import jax
import numpy as np

import exp25
from fluctlight import receipt, settlement_stats as st
from fluctlight.models import forgetting as m

ROOT = Path(__file__).resolve().parents[1]
PLAN = "docs/experiments/phase1-settlement.md"
PLAN_SHA = "76ec1ba9f40ed65ef0fef47e24efcdda82389478"
REF = "refs/heads/codex/phase1-settlement"
ARCHIVE = ROOT/"docs/results/settlement"
REGISTRY = ROOT/"runs/registry.csv"
BASE = dict(smoke=300_000_000, dev=301_000_000, confirm=302_000_000)
SWITCH = np.array([False, True, False, False, True, False])
BATCH = 256


def settings():
    later = m.way(task=m.FREE, points=m.LATER)
    off = dict(later, beta=0.)
    return m.stack([later, later, dict(later, points=m.AT_ONCE), off, off,
                    m.way(task=m.FREE, erase=m.NONE, taught=0)])


def one(z, ways, switch):
    def run(w, corrected):
        end, r = m.life(z, w, corrected)
        return {k: end[k] for k in ("alive", "unbalanced", "clips", "owed", "body", "reserve", "theta", "w", "base", "trace")}, r
    return jax.vmap(run)(ways, switch)


batch = jax.jit(jax.vmap(one, in_axes=(0, None, None)))


def legacy(z):
    ways = exp25.timing_ways()
    def old(tape):
        return jax.vmap(lambda w: m.life(tape, w))(m.stack([ways["L"], ways["I"]]))
    return jax.jit(jax.vmap(old))(z)


def draw(seeds, slots):
    z = exp25.draw(seeds, "timing")
    z["v"] = z["v"][:, :slots]
    return z


def simulate(z, check_old=False):
    end, r = jax.device_get(batch(z, settings(), SWITCH))
    if check_old:
        old_end, old_r = jax.device_get(legacy(z))
        for current, original in [(r, old_r), (end, old_end)]:
            for k in set(current) & set(original):
                np.testing.assert_array_equal(current[k][:, [0, 2]], original[k], err_msg="25D "+k)
    return end, r


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False)+"\n")


def stack(chunks):
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def work(out, report):
    audit = report["audit"] = {}
    totals, events = [], []
    n = report["units"]
    for start in range(0, n, BATCH):
        seeds = BASE[report["stage"]]+np.arange(start, min(start+BATCH, n))
        z = draw(seeds, 192)
        end, r = simulate(z, report["stage"] == "smoke")
        g = r["g"]
        rows = st.verify_batch(z, r, end, seeds, audit)
        st.compare(z, r, seeds, rows, audit, start == 0)
        # Archive the exact trajectories used for the plot and paired outcome.
        totals.append(dict(rows, seed=seeds, g=g, theta=r["theta"][:, :2],
                           chance=r["chance"][:, :2, :, 0, 0], rule=z["rule"],
                           error=r["e"][:, :2, :, 0], points=r["point"], q=r["q"]))
        i, j, t = np.nonzero(r["q"][:, :2])
        events.append(dict(unit=(i+start).astype(np.uint16), way=j.astype(np.uint8), slot=t.astype(np.uint8),
                           **{key: r[key][i, j, t] for key in ("ordinary", "adjusted", "direct", "px_gap", "odds_gap", "q")}))
        if start == 0 or start % 2048 == 0:
            print("verified", start+len(seeds), "/", n, flush=True)
    u, ev = stack(totals), stack(events)
    x = st.differences(u)
    np.savez_compressed(out/"units.npz", names=st.NAMES, x=x, **u)
    np.savez_compressed(out/"payments.npz", **ev)
    report["means"] = {k: u[k].mean(0, dtype=float).tolist() for k in rows}
    report["ways"] = st.NAMES
    report["events"] = {}
    for j, name in enumerate(st.NAMES[:2]):
        for sign, mask in (("positive", ev["q"] > 0), ("negative", ev["q"] < 0)):
            ix = (ev["way"] == j) & mask
            delta = (ev["adjusted"][ix]-ev["ordinary"][ix]).astype(float)
            report["events"][name+" "+sign] = dict(n=int(ix.sum()),
                push=ev["direct"][ix].astype(float).sum(0).tolist(),
                change=delta.mean(0).tolist() if ix.any() else None,
                more_p=int((delta[:, 0] > 0).sum()), less_p=int((delta[:, 0] < 0).sum()))
    if report["stage"] == "dev":
        report["size"] = st.size(x)
    if report["stage"] == "confirm":
        report["table"] = st.table(x)
        for row in report["table"]:
            print(row["name"], row["mean"], row["verdict"])
    print("paired means", x.mean(0), "sd", x.std(0, ddof=1), report.get("size", ""))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def check_seeds(stage):
    with REGISTRY.open(newline="") as f:
        for row in csv.DictReader(f):
            for val in re.findall(r"\d{6,}", row["seed"].replace(",", "")):
                b = int(val)
                st.require(b+100_000 <= BASE[stage] or b >= BASE[stage]+16_384,
                           "possible seed overlap "+row["exp_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--stage", choices=list(BASE))
    opts = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    st.require(device.platform == "gpu", "GPU required")
    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"]/2**20, 3)
    if opts.dry_run:
        seeds = np.arange(2)+BASE["smoke"]
        z = draw(seeds, 2)
        end, r = simulate(z, True)
        audit = {}
        rows = st.verify_batch(z, r, end, seeds, audit)
        st.compare(z, r, seeds, rows, audit, True)
        print("2 slots, choices", r["g"].shape, "weights", r["w"].shape, "peak VRAM MiB", peak())
        return
    stage = opts.stage
    st.require(not git("status", "--porcelain"), "clean checkout required")
    sha = git("rev-parse", "HEAD")
    check_seeds(stage)
    plan = (ROOT/PLAN).read_bytes()
    digest = hashlib.sha256(plan).hexdigest()
    st.require(git("rev-parse", f"{PLAN_SHA}:{PLAN}") == git("hash-object", PLAN), "changed plan")
    n, proof = (8 if stage == "smoke" else 1024), None
    if stage == "confirm":
        st.require(not list((ROOT/"runs").glob("exp26_confirm_*"))
                   and not (ARCHIVE/"confirm").exists() and "exp26_confirm" not in REGISTRY.read_text(),
                   "confirmation already attempted")
        dev = json.loads((ARCHIVE/"dev/summary.json").read_text())
        st.require(dev["status"] == "ok" and dev["plan_sha256"] == digest, "development mismatch")
        n = dev["size"]["units"]
        st.require(8192 <= n <= 16384 and n % 1024 == 0, "invalid N")
        proof = receipt.verify(ROOT, PLAN, PLAN_SHA, digest, ref=REF)
        st.require(proof["execution"]["after"] == sha == git("rev-parse", "HEAD"), "HEAD changed")
        print("GitHub receipt", proof["execution"], flush=True)
    now = dt.datetime.now().astimezone()
    stamp = now.isoformat(timespec="seconds")
    eid = now.strftime(f"exp26_{stage}_%Y%m%d_%H%M%S")
    out = ROOT/"runs"/eid
    out.mkdir()
    report = dict(exp_id=eid, git_commit=sha, stage=stage, timestamp=stamp, status="failed",
                  seed_base=BASE[stage], units=n, slots=192, god_experiment=True,
                  plan_commit=PLAN_SHA, plan_sha256=digest, receipt=proof, jax=jax.__version__,
                  intervention="pretraining, erasure access, Lp settlement update",
                  device=device.device_kind, numpy=np.__version__, dtype="float32", tf32_disabled=True)
    print(eid, sha, flush=True)
    start = time.perf_counter()
    try:
        if proof:
            save_json(out/"receipt.json", proof)
        (out/"prediction.md").write_text(plan.decode()+"\n\n~~~json\n"+
            json.dumps({k:v for k,v in report.items() if k != "status"}, indent=2)+"\n~~~\n")
        work(out, report)
        json.dumps(report, allow_nan=False)
        report["status"] = "ok"
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc())
        raise
    finally:
        seconds = round(time.perf_counter()-start, 4)
        vram, rss = peak(), round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 2)
        report.update(duration_sec=seconds, peak_vram_mib=vram, peak_rss_mib=rss)
        with REGISTRY.open("a", newline="") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            csv.writer(f, lineterminator="\n").writerow([eid, stamp, sha[:7], "exp26_jax", report["status"],
                f"unit={BASE[stage]}+i (N={n})", "float32", True, vram, seconds,
                f"god_experiment;host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"])
        save_json(out/"summary.json", report)
        print("seconds", seconds, "MiB VRAM/RSS", vram, rss, report["status"])


if __name__ == "__main__":
    with (ROOT/".git/exp26.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
