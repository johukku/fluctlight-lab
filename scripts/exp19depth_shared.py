"""Post-hoc check of 19B: does another life's habit still mislead when both lives had the same food?

Raised by the independent replication after the confirmation. Same code, same rule, new seeds.
Each couple is lived twice with identical draws: once with separate food layouts (as in 19B) and
once with the second life given the first life's layout.
"""
import argparse
import csv
import datetime as dt
import fcntl
import json
import resource
import time
import traceback

import jax
import numpy as np

import exp19depth as e
from exp05_forager import ROOT, git
from fluctlight import depth_stats as st
from fluctlight.nutrient_stats import require

BASE, COUPLES = 126_000_000, 16384
AGE = str(e.MAIN[1])


def live(seeds, same):
    """The confirmed 19B pipeline, reference check included, with one food layout per couple if `same`."""
    draw, contrasts = e.couples, e.CONTRASTS
    kinds = []

    def couples(part):
        z = draw(part)
        if same:
            z["rank"] = np.repeat(z["rank"][:, :1], 2, 1)
        y, x = z["labels"], z["marks"][..., None]
        plain, rule = (y == 0).all(2), (y == x).all(2) | (y == -x).all(2)
        kinds.append((np.where(plain, 1, np.where(rule, 0, 2)), z["rank"]))      # 0 rule, 1 plain, 2 noise
        return z
    report = {}
    try:
        e.couples, e.CONTRASTS = couples, (e.MAIN[0],)
        read, cue = e.owner(seeds, report)
    finally:
        e.couples, e.CONTRASTS = draw, contrasts
    kind, rank = (np.concatenate(a) for a in zip(*kinds))
    return read[e.MAIN[0]][AGE], cue, kind, rank, report["owner_checks"]


def table(r, cue, kind, rank):
    good = r["ready"].all(1)
    size, loss = st.score(r, cue)
    s = st.shares(size, loss, good)
    d = np.asarray(r["d"], float)
    raw = d + .75*np.asarray(r["point"], float)[..., None]*np.asarray(r["share"], float)
    raw -= raw.mean(-1, keepdims=True)
    length = [np.linalg.norm(v, axis=-1, keepdims=True) for v in (d, raw)]
    p, sized = st.softmax(r["off"]), raw*length[0]/np.maximum(length[1], 1e-300)
    true = st.contrast(st.softmax(r["off"]+sized)-p, cue)
    miss = np.abs(true)*(1-np.sign(st.contrast(sized, cue))*np.sign(true))
    s["sized", "none"] = st.Ratio(miss[good].sum(1), np.abs(true)[good].sum(1))
    gate = np.asarray(r["gate"])[..., None]
    here = np.take_along_axis(kind, gate, -1)[..., 0][good]
    rich = (gate[..., 0] == rank[..., 0])[good]
    return dict(
        good=int(good.sum()), judged={k: v for k, v in st.judge_owner(s).items()},
        lost={a: {b: s[a, b].report(.025) for b in st.RULES} for a in st.SOURCES},
        sized=dict(lost=s["sized", "none"].report(.025), minus_own=(s["sized", "none"]-s["own", "none"]).report(.0125)),
        absolute={a: float(loss[a, "none"][good].mean()) for a in st.SOURCES},
        opening=dict(rule=float((here == 0).mean()), plain=float((here == 1).mean()), noise=float((here == 2).mean()),
                     richest=float(rich.mean())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="64 couples, print shapes and peak VRAM, save nothing")
    dry = parser.parse_args().dry_run
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")
    if dry:
        r, cue, kind, rank, audit = live(700_500_000+np.arange(64), True)
        table(r, cue, kind, rank)
        print("dry-run", {k: v.shape for k, v in r.items()}, audit)
        print("dry-run peak MiB", device.memory_stats()["peak_bytes_in_use"]/2**20)
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    require("exp19depth_shared" not in (ROOT/"runs/registry.csv").read_text(), "this check has already been run")
    now = dt.datetime.now().astimezone()
    eid, sha, stamp = now.strftime("exp19depth_shared_%Y%m%d_%H%M%S"), git("rev-parse", "HEAD"), now.isoformat(timespec="seconds")
    out = ROOT/"runs"/eid
    out.mkdir(exist_ok=False)
    report = dict(study="19B post-hoc", exp_id=eid, git_commit=sha, timestamp=stamp, seed_base=BASE, couples=COUPLES,
                  dtype="float32", tf32_disabled=True, god_experiment=True, status="failed", contrast=e.MAIN[0], age=e.MAIN[1])
    print(eid, sha, flush=True)
    start = time.perf_counter()
    try:
        for name, same in (("separate", False), ("same", True)):
            r, cue, kind, rank, audit = live(BASE+np.arange(COUPLES), same)
            report[name] = dict(table(r, cue, kind, rank), checks=audit)
            print(name, json.dumps(report[name]), flush=True)
        report["status"] = "ok"
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc())
        raise
    finally:
        report.update(duration_sec=round(time.perf_counter()-start, 2),
                      peak_vram_mib=round(device.memory_stats()["peak_bytes_in_use"]/2**20, 2),
                      peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 2))
        (out/"summary.json").write_text(json.dumps(report, indent=1)+"\n")
        with (ROOT/"runs/registry.csv").open("a", newline="") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            csv.writer(stream, lineterminator="\n").writerow([
                eid, stamp, sha[:7], "exp19depth_jax", report["status"], f"couple={BASE}+i (N={COUPLES}; two layouts)",
                "float32", True, report["peak_vram_mib"], report["duration_sec"],
                f"god_experiment; post-hoc; host_peak_rss_mib={report['peak_rss_mib']}; summary=runs/{eid}/summary.json"])


if __name__ == "__main__":
    main()
