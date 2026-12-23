"""Phase 1 experiments 19B and 19C. Run on Linux via scripts/run_jax.sh."""
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import re
import resource
import time
import traceback

import jax
import numpy as np

from exp05_forager import ROOT, git
from fluctlight import depth_reference as reference, depth_stats as st, receipt
from fluctlight.models import foresight_depth as deep
from fluctlight.nutrient_stats import require

PLAN = "docs/experiments/phase1-foresight-depth.md"
PLAN_COMMIT = "947f33a"
REF = "refs/heads/claude/phase1-foresight-depth"
ARCHIVE = ROOT/"docs/results/foresight-depth"
BASE = dict(smoke=123_000_000, dev=124_000_000, confirm=125_000_000)
COUPLES = dict(smoke=4, dev=1024, confirm=16384)
STATES = dict(smoke=4, dev=256, confirm=4096)
SHIFT = 500_000                    # 19C seeds
CONTRASTS = (0., .375, .875)
MAIN = (.875, 512)
START, FUTURES = 32, 64
GRID = ((.05, .8), (.2, .8), (.4, .8), (.1, .5), (.1, .9), (.2, .95))
GRID_STATES, GRID_FUTURES, GRID_ROOMS = 1024, 32, 9
WORLDS = ("flat", "hold", "swap")
PAIR_CHUNK, STATE_CHUNK, CHECKED = 1024, 256, 64
TOLERANCE = 1e-5
NOTES = "docs/experiments/phase1-foresight-depth-execution.md"


def rooms(rng, shape, u, wild, rule):
    """Marks, labels and action noise for `shape` rooms of one life."""
    x = rng.integers(0, 2, shape, dtype=np.int32)*2-1
    y = np.zeros((*shape, 3), np.int32)
    y[..., u] = rule*x
    y[..., wild] = rng.integers(0, 2, shape, dtype=np.int32)*2-1
    z = np.concatenate([rng.gumbel(size=(*shape, 3)), rng.logistic(size=(*shape, 1))], -1).astype(np.float32)
    return x, y, z


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def couples(seeds):
    """Two unrelated lives per seed. rank lists the rich, plain and poor gate of the past."""
    n, out = max(deep.AGES)-1+deep.WINDOW, []
    for seed in seeds:
        rng, pair = np.random.default_rng(seed), []
        for _ in range(2):
            u, _, wild = rng.permutation(3)
            rank, rule = rng.permutation(3), int(rng.integers(0, 2))*2-1
            x, y, z = rooms(rng, (n,), u, wild, rule)
            pair.append(dict(marks=x, labels=y, noise=z, rank=rank, cue=rng.permutation(3)))
        out.append(stack(pair))
    return stack(out)


def states(seeds, futures=FUTURES, ahead=deep.HORIZON):
    n, out = START-1+deep.WINDOW, []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        u, _, wild = rng.permutation(3)
        rule, cue = int(rng.integers(0, 2))*2-1, rng.permutation(3)
        x, y, z = rooms(rng, (n,), u, wild, rule)
        a, b, c = rooms(rng, (FUTURES, deep.HORIZON), u, wild, rule)
        lean = np.zeros(3, np.int32)
        lean[cue[0]], lean[cue[1]] = 1, -1
        out.append(dict(marks=x, labels=y, noise=z, lean=lean, next_marks=a[:futures, :ahead],
                        next_labels=b[:futures, :ahead], next_noise=c[:futures, :ahead]))
    return stack(out)


def meals(rank, contrast):
    out = np.zeros(rank.shape, np.float32)
    np.put_along_axis(out, rank, np.broadcast_to(np.float32([1.125+contrast, 1.125, 1.125-contrast]), rank.shape), -1)
    return out


def flatten(a):
    return a.reshape(-1, *a.shape[2:])


def close(a, b, report):
    gap = float(np.abs(np.asarray(a, float)-b).max()) if np.size(a) else 0.
    require(gap <= TOLERANCE, f"reference differs by {gap}")
    report["max_error"] = max(report["max_error"], gap)


def owner(seeds, report):
    """19B. Returns the reading of every contrast and age, and the cue."""
    parts = {c: [] for c in CONTRASTS}
    cues, audit = [], dict(max_error=0., near=0, choices=0, deaths={str(c): 0 for c in CONTRASTS}, clips=0)
    for i in range(0, len(seeds), PAIR_CHUNK):
        z = couples(seeds[i:i+PAIR_CHUNK])
        cues.append(z["cue"])
        for c in CONTRASTS:
            food = meals(z["rank"], c)
            r = jax.device_get(deep.grow_batch(z["marks"], z["labels"], z["noise"], food))
            seen = r["seen"]
            alive = seen["active"]
            require(seen["finite"][alive].all(), "invalid step in 19B")
            audit["deaths"][str(c)] += int((~alive[:, :, -1]).sum())
            audit["clips"] += int(seen["clips"].sum())
            flat = dict(marks=flatten(z["marks"]), labels=flatten(z["labels"]), noise=flatten(z["noise"]),
                        meals=flatten(food).astype(float))
            got, near, step = reference.owner(
                flat, {k: flatten(seen[k]) for k in ("gate", "side", "weights", "trace", "base")}, deep.AGES)
            require(step <= TOLERANCE, f"one room differs by {step}")
            audit["max_error"] = max(audit["max_error"], step)
            audit["near"] += near
            audit["choices"] += int((seen["gate"] >= 0).sum()+(seen["side"] >= 0).sum())
            for a in deep.AGES:
                mine, ref = r["at"][str(a)], got[a]
                require(np.array_equal(flatten(mine["ready"]), ref["ready"]), "opening differs")
                ok = ref["ready"]
                require(np.array_equal(flatten(mine["at"])[ok], ref["at"][ok]), "opening room differs")
                for k in ("off", "d", "point", "share", "stale"):
                    close(flatten(mine[k])[ok], ref[k][ok], audit)
            parts[c].append(r["at"])
    report["owner_checks"] = audit
    joined = {c: jax.tree.map(lambda *a: np.concatenate(a), *p) for c, p in parts.items()}
    return joined, np.concatenate(cues)


def owner_table(read, cue):
    table, main = [], None
    for c in CONTRASTS:
        for a in deep.AGES:
            r = read[c][str(a)]
            good = r["ready"].all(1)
            row = dict(contrast=c, age=a, couples=len(good), good=int(good.sum()))
            if good.sum() > 1:
                size, loss = st.score(r, cue)
                s = st.shares(size, loss, good)
                p = st.softmax(r["off"])[good]
                row.update(habit=float(p.max(-1).mean()), size=float(size["own"][good].mean()),
                           lost={x: {k: s[x, k].report(.025) for k in st.RULES} for x in st.SOURCES},
                           wrong={x: {k: float((loss[x, k][good] > size[x][good]).mean()) for k in st.RULES}
                                  for x in st.SOURCES})
                out = st.middle_outside(r["d"], cue)[good]
                row["middle"] = {k: dict(share=float(m.mean()), lost=float(
                    loss["own", "none"][good][m].sum()/size["own"][good][m].sum()) if m.any() else None)
                                 for k, m in (("inside", ~out), ("outside", out))}
                if (c, a) == MAIN:
                    main = st.judge_owner(s)
            table.append(row)
    return table, main


def lasting(seeds, report, baseline=.1, decay=.8, futures=FUTURES, ahead=deep.HORIZON, worlds=WORLDS, verify=True):
    """19C. Mean effect per state for every world; only states with an opening are used."""
    audit = dict(max_error=0., near=0, dead=0, clips=0, checked_states=0)
    with deep.rates(baseline, decay):
        before = jax.jit(jax.vmap(lambda x, y, z: deep.past(x, y, z, START)))
        mean = jax.jit(jax.vmap(lambda p, s, x, y, z: deep.average(p, s, x, y, z, worlds)))
        raw = jax.jit(jax.vmap(lambda p, s, x, y, z: jax.vmap(
            lambda a, b, c: deep.futures(p, s, a, b, c, worlds))(x, y, z)))
        parts, ready = [], []
        for i in range(0, len(seeds), STATE_CHUNK):
            z = states(seeds[i:i+STATE_CHUNK], futures, ahead)
            pend, seen = jax.device_get(before(z["marks"], z["labels"], z["noise"]))
            require(seen["finite"].all(), "invalid step in 19C")
            branch = (z["lean"], z["next_marks"], z["next_labels"], z["next_noise"])
            out, check = jax.device_get(mean(pend, *branch))
            ok = seen["ready"]
            require(check["finite"][ok].all(), "invalid step in a future")
            audit["dead"] += int(check["dead"][ok].sum())
            audit["clips"] += int(check["clips"][ok].sum())
            if verify and i == 0:
                n = min(CHECKED, len(ok))
                cut = jax.tree.map(lambda a: a[:n], (pend, *branch))
                runs = jax.device_get(raw(*cut))
                got, audit["near"] = reference.lasting(
                    {k: v[:n] for k, v in z.items()}, {k: seen[k][:n] for k in ("gate", "side")}, seen["at"][:n], runs)
                lean = z["lean"][:n].astype(float)
                for w in worlds:
                    base, need = got[w, "off"]
                    for arm in ("on", "deaf") if w == "flat" else ("on",):
                        a, b = got[w, arm]
                        mine = {k: np.asarray(v[:n], float) for k, v in out["deaf" if arm == "deaf" else w].items()}
                        turn = np.where((w == "swap") & (np.arange(ahead) > 0), -1., 1.)
                        gain = ((st.softmax(a)-st.softmax(base))*lean[:, None, None]).sum(-1)/2*turn
                        for k, v in dict(weights=a-base, rich=gain, need=b-need).items():
                            close(mine[k][ok[:n]], v.mean(1)[ok[:n]], audit)
                audit["checked_states"] = n
            parts.append(out)
            ready.append(ok)
    ready = np.concatenate(ready)
    out = jax.tree.map(lambda *a: np.concatenate(a).astype(float), *parts)
    if report is not None:
        report["lasting_checks"] = audit
    return ready, out


def lasting_table(ready, out):
    keep = jax.tree.map(lambda a: a[ready], out)
    d = keep["flat"]["weights"][:, 0]                       # room 1 shares one state across futures
    first = keep["hold"]["rich"][:, 0]
    s = np.sign(first)
    rooms_ = [1, 2, 3, 4, 5, 6, 8, 9, 12, 16, 24, 32, 48, 64]
    left = {k: [r.report(.025) for r in st.lasting(d, keep[k]["weights"])] for k in ("flat", "deaf")}
    chance = {k: [st.Ratio(s*keep[k]["rich"][:, h], np.abs(first)).report(.025) for h in range(deep.HORIZON)]
              for k in ("flat", "hold", "swap")}
    total = {}
    for w in ("hold", "swap"):
        rich, need = np.cumsum(keep[w]["rich"], 1)*s[:, None], -np.cumsum(keep[w]["need"], 1)*s[:, None]
        level = np.cumsum(keep[w]["level"], 1)
        total[w] = [dict(room=h, rich=st.Ratio(rich[:, h-1], np.ones(len(s))).report(.025),
                         need=st.Ratio(need[:, h-1], np.ones(len(s))).report(.025),
                         need_total=float(level[:, h-1].mean()), worse=float((rich[:, h-1] < 0).mean()))
                    for h in rooms_]
    theory = [deep.remaining(.1, .8, h+1) for h in range(deep.HORIZON)]
    return (dict(states=len(ready), ready=int(ready.sum()), first=float(np.abs(first).mean()), theory=theory,
                 left=left, chance=chance, total=total),
            st.judge_lasting(d, keep, theory[8]))


def grid(seeds):
    rows = []
    for al, la in GRID:
        ready, out = lasting(seeds, None, al, la, GRID_FUTURES, GRID_ROOMS, ("flat",), verify=False)
        w = out["flat"]["weights"][ready]
        r = st.lasting(w[:, 0], w)[8].report(.025)
        theory = deep.remaining(al, la, 9)
        rows.append(dict(baseline=al, decay=la, theory=theory, ready=int(ready.sum()), **r,
                         verdict=st.inside(r, theory-.05, theory+.05)))
    return rows


def seed_check():
    new = [(b+s, b+s+n[k]) for k, b in BASE.items() for s, n in ((0, COUPLES), (SHIFT, STATES))]
    with (ROOT/"runs/registry.csv").open(newline="") as stream:
        old = {int(b) for r in csv.DictReader(stream) if not r["exp_id"].startswith("exp19depth")
               for b in re.findall(r"\d{6,}", r["seed"])}
    require(all(b <= o or o+20_000 <= a for a, b in new for o in old), "seed range already used")
    return dict(ranges=new, past_starts=len(old))


def experiment(out, report):
    stage = report["stage"]
    c = BASE[stage]+np.arange(COUPLES[stage])
    s = BASE[stage]+SHIFT+np.arange(STATES[stage])
    clock = time.perf_counter()
    read, cue = owner(c, report)
    table, main = owner_table(read, cue)
    report.update(owner=table, owner_judgement=main, owner_seconds=round(time.perf_counter()-clock, 1))
    print("19B", report["owner_checks"], report["owner_seconds"], flush=True)
    clock = time.perf_counter()
    ready, eff = lasting(s, report)
    report["lasting"], judged = lasting_table(ready, eff)
    print("19C", report["lasting_checks"], round(time.perf_counter()-clock, 1), flush=True)
    rows = grid(s[:GRID_STATES])
    judged["C3"] = dict(rows=rows, verdict="support" if all(r["verdict"] == "support" for r in rows) else "miss")
    report.update(lasting_judgement=judged, lasting_seconds=round(time.perf_counter()-clock, 1))
    row = next(r for r in table if (r["contrast"], r["age"]) == MAIN)
    report["proceed"] = bool(row["good"] >= row["couples"]/2)
    main_read = read[MAIN[0]][str(MAIN[1])]
    if out:
        np.savez_compressed(out/"owner.npz", seed=c, cue=cue.astype(np.int8), **main_read)
        np.savez_compressed(out/"lasting.npz", seed=s, ready=ready,
                            **{f"{k}/{m}": eff[k][m].astype(np.float32) for k in eff for m in ("weights", "rich", "need")})
    else:
        print({k: v.shape for k, v in main_read.items()}, jax.tree.map(np.shape, eff))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="four units, print shapes and peak VRAM, save nothing")
    group.add_argument("--stage", choices=tuple(BASE))
    opts = parser.parse_args()
    stage = "smoke" if opts.dry_run else opts.stage
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"]/2**20, 2)
    report = dict(study="19B+19C", stage=stage, dtype="float32", tf32_disabled=True, jax=jax.__version__,
                  numpy=np.__version__, device=device.device_kind, seed_base=BASE[stage],
                  couples=COUPLES[stage], states=STATES[stage], futures=FUTURES, god_experiment=True,
                  intervention="copies only: one update blocked, stripped of its self term, or replaced; "
                               "baseline kept unaware; learning constants varied for C3",
                  plan_commit=PLAN_COMMIT, status="failed")
    if opts.dry_run:
        experiment(None, report)
        print("dry-run peak MiB", peak())
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    report["seeds"] = seed_check()
    proof = None
    if stage == "confirm":
        require(not list((ROOT/"runs").glob("exp19depth_confirm_*")) and not (ARCHIVE/"confirm").exists()
                and "exp19depth_confirm" not in (ROOT/"runs/registry.csv").read_text(),
                "the confirmation has already been attempted")
        dev = json.loads((ARCHIVE/"dev/summary.json").read_text())
        require(dev["status"] == "ok" and dev["proceed"], "development does not allow the confirmation")
        report["development"] = dict(exp_id=dev["exp_id"], git_commit=dev["git_commit"])
        plan = git("rev-parse", PLAN_COMMIT)
        blob = hashlib.sha256((ROOT/PLAN).read_bytes()).hexdigest()
        proof = receipt.verify(ROOT, PLAN, plan, blob, ref=REF)
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp19depth_{stage}_%Y%m%d_%H%M%S")
    sha = git("rev-parse", "HEAD")
    require(proof is None or proof["execution"]["after"] == sha, "HEAD moved")
    out = ROOT/"runs"/eid
    out.mkdir(exist_ok=False)
    start, stamp = time.perf_counter(), now.isoformat(timespec="seconds")
    report.update(exp_id=eid, git_commit=sha, timestamp=stamp,
                  started_utc=now.astimezone(dt.timezone.utc).isoformat(timespec="seconds"), receipt=proof)
    print(eid, sha, flush=True)
    try:
        (out/"prediction.md").write_text((ROOT/PLAN).read_text()+"\n---\n\n"+(ROOT/NOTES).read_text()+"\n---\n\n実行前の設定\n\n```json\n"
            + json.dumps({k: v for k, v in report.items() if k != "status"}, indent=2, ensure_ascii=False)+"\n```\n")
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
        (out/"summary.json").write_text(json.dumps(report, allow_nan=False, indent=1)+"\n")
        with (ROOT/"runs/registry.csv").open("a", newline="") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            csv.writer(stream, lineterminator="\n").writerow([
                eid, stamp, sha[:7], "exp19depth_jax", report["status"],
                f"couple={BASE[stage]}+i (N={COUPLES[stage]});state={BASE[stage]+SHIFT}+i (N={STATES[stage]})",
                "float32", True, vram, seconds,
                f"god_experiment;host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"])
        print("seconds", seconds, "vram", vram, "rss", rss, report["status"], flush=True)


if __name__ == "__main__":
    main()
