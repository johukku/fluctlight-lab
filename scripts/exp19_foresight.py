"""Phase 1 experiment 19. Run on Linux via scripts/run_jax.sh."""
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
from fluctlight import receipt
from fluctlight.foresight_reference import check
from fluctlight.foresight_stats import (ARMS, chance, evaluate, exemplars, frequencies, half_width,
                                        judge, proceed)
from fluctlight.models import foresight
from fluctlight.nutrient_stats import require, stats

PLAN = "docs/experiments/phase1-foresight.md"
NOTES = "docs/experiments/phase1-foresight-execution.md"
PLAN_COMMIT = "5505ed524c4f9a2bd94d8caa0f084cce98268322"
PLAN_SHA256 = "095fd8a1c40509b0fea7ba53a03ad6f09674cd55486e997945709f3e24121eda"
ARCHIVE = ROOT/"docs/results/foresight"
BASE = dict(smoke=120_000_000, dev=121_000_000, confirm=122_000_000)
SIZE = dict(smoke=2, dev=256, confirm=8192)
CHUNK = 2048


def sample(stage, n=None):
    """One generator per pair, drawn in the order fixed in the execution notes."""
    rows = []
    for seed in BASE[stage] + np.arange(SIZE[stage] if n is None else n):
        rng = np.random.default_rng(seed)
        place = rng.permutation(3)
        bits = rng.integers(0, 2, 39)
        noise = np.column_stack([rng.gumbel(size=(13, 3)), rng.logistic(size=13)]).astype(np.float32)
        u, a, b = place
        x, rule, wild = bits[:13]*2-1, bits[13]*2-1, bits[14:27]*2-1
        blank, first, picks, coin, lot = bits[27], bits[28], bits[29:37], bits[37], bits[38]
        labels = np.zeros((13, 3), np.int32)
        labels[:, u] = rule*x
        labels[:, b if blank else a] = wild
        path = np.r_[u, (a, b) if first else (b, a), np.where(picks == 1, a, b), u]
        cue = np.zeros(3, np.int32)
        cue[a], cue[b] = 1, -1
        rows.append((seed, place.astype(np.int32), blank, x.astype(np.int32), labels, noise,
                     path.astype(np.int32), cue, np.int32(lot), np.int32(coin)))
    names = ("seed", "place", "blank", "marks", "labels", "noise", "path", "cue", "lot", "coin")
    return {k: np.stack(v) for k, v in zip(names, zip(*rows), strict=True)}


def simulate(z):
    parts = []
    for i in range(0, len(z["seed"]), CHUNK):
        parts.append(jax.device_get(foresight.batch(*(z[k][i:i+CHUNK] for k in
                     ("path", "marks", "labels", "noise", "cue", "lot", "coin")))))
    r = jax.tree.map(lambda *a: np.concatenate(a), *parts)
    # Plain dictionaries keep the reference and the archive free of model classes.
    def plain(t):
        t = t._asdict() if hasattr(t, "_asdict") else t
        return {k: plain(v) for k, v in t.items()} if isinstance(t, dict) else t
    return plain(r)


def flat(tree, head=""):
    out = {}
    for k, v in tree.items():
        out.update(flat(v, f"{head}{k}/") if isinstance(v, dict) else {head+k: v})
    return out


def past_seeds():
    """Generous blocks around every seed in the ledger, plus known resampling seeds."""
    blocks = [(0, 100_000), (71_137, 71_138), (120_917, 120_918), (130_918, 130_919), (180_001, 180_002)]
    with (ROOT/"runs/registry.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if not row["exp_id"].startswith("exp19"):
                blocks += [(int(b), int(b)+20_000) for b in re.findall(r"\d{6,}", row["seed"])]
    return sorted(set(blocks))


def seed_audit(states):
    old, new = past_seeds(), [(BASE[s], BASE[s]+SIZE[s]) for s in BASE]
    for a, b in new:
        require(all(b <= c or d <= a for c, d in old), "seed range already used")
    out = dict(past_blocks=len(old), new_ranges=new, states_compared=0)
    if states:
        # Initial generator states only; no random value is drawn from any confirmation seed.
        def state(s):
            return np.random.PCG64(int(s)).state["state"]["state"]
        fresh = [state(s) for a, b in new for s in range(a, b)]
        past = {state(s) for s in {s for a, b in old for s in range(a, b)}}
        require(len(set(fresh)) == len(fresh) and not past & set(fresh), "generator state collision")
        out["states_compared"] = len(fresh)+len(past)
    return out


def equal(a, b, name):
    a, b = flat(a), flat(b)
    require(a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a), name)


def pick(tree, *index):
    return {k: pick(v, *index) if isinstance(v, dict) else v[(slice(None), *index)] for k, v in tree.items()}


def inspect(z, r):
    """Stop on any broken invariant: death, ledger, symmetry, leakage, fake switch."""
    n = len(z["seed"])
    given, free = r["given"], r["free"]
    require(np.array_equal(given["seen"]["gate"], z["path"]), "assigned path not followed")
    clips = 0
    for name, q in r.items():
        seen, ready = q["seen"], q["ready"]
        require(seen["finite"].all() and seen["alive"].all(), name+" death or invalid step")
        require((seen["spent"] == 1.125).all() and (seen["supply"] == 6.75).all()
                and np.array_equal(seen["left"] + seen["eaten"], seen["supply"]), name+" ledger")
        total = 8 + seen["eaten"].astype(float).cumsum(1) - seen["spent"].astype(float).cumsum(1)
        require(np.array_equal(total, seen["body"].astype(float)+seen["reserve"]), name+" body ledger")
        f = q["fork"]
        clips += int(seen["clips"].sum()) + int(f["real"]["clips"][ready].sum()) + int(f["real"]["room"]["clips"][ready].sum())
        equal(pick(f["fake"], 0), pick(f["fake"], 1), name+" fake switch")
        equal(pick(f["fake"], 0), pick(f["real"], 0), name+" fake switch against ON")
        room = f["real"]["room"]
        for k in ("gate", "side", "seen", "probs", "progress"):
            require(np.array_equal(room[k][:, :, 0], room[k][:, :, 1]), name+" cue leaked into "+k)
        for k in ("plain", "guess", "d", "below"):
            require(np.array_equal(f["view"][k][:, 0], f["view"][k][:, 1]), name+" cue leaked into "+k)
        require(room["finite"][ready].all() and room["alive"][ready].all() and f["real"]["finite"][ready].all()
                and f["real"]["end_alive"][ready].all(), name+" test death or invalid step")
        supply = 4.5 + 2*np.where(z["lot"] == 1, 1.25, 1.)
        require((room["supply"] == supply[:, None, None]).all(), name+" test supply")
        np.testing.assert_allclose(room["probs"][:, :, 0], chance(f["real"]["life"]["weights"]), atol=1e-6, rtol=0)
        np.testing.assert_allclose(f["own"]["point"][ready], 7/48, atol=1e-7, rtol=0)
        c = dict(zip(ARMS, np.moveaxis(f["choice"], 2, 0), strict=True))
        coin = np.repeat(z["coin"][:, None], 2, 1)
        for k in ("cut", "place"):
            require(np.array_equal(c[k][ready], coin[ready]), name+" "+k)
        tie = f["view"]["loss_on"] == f["view"]["loss_off"]
        require(np.array_equal(c["swap"][ready], np.where(tie, coin, 1-c["predict"])[ready]), name+" swap")
        require(np.array_equal(c["against"][ready], 1-c["recent"][ready]), name+" recency pair")
    require(given["ready"].all() and (given["at"] == 11).all() and len(given["at"]) == n, "opportunity")
    # A setting that was only displayed must leave the main line untouched.
    return dict(clips=clips, rounded_guesses=dict(given=int(given["fork"]["view"]["below"][:, 0].sum()),
                free=int(free["fork"]["view"]["below"][free["ready"], 0].sum())))


def free_summary(z, q, v):
    u = z["place"][:, 0]
    i = np.arange(len(u))
    count = q["after"]["visits"][:, -1]
    ready, second = q["ready"], q["second"]
    never, once = count[i, u] == 0, count[i, u] == 1
    return dict(n=len(u), ready=int(ready.sum()), fraction=float(ready.mean()),
                none=dict(never_u=int(never.sum()), u_once=int(once.sum()),
                          not_all_seen=int(((second >= 0) & ~ready).sum())),
                room=np.bincount(q["at"][ready]+1, minlength=13)[1:].tolist(),
                visits={k: stats(count[i, z["place"][:, j]]) for j, k in enumerate("UAB")},
                usable=int(v["usable"].sum()),
                delta_if_ready=stats(v["delta"][ready]) if ready.sum() > 1 else None,
                arms={k: dict(all=stats(v[k+"_score"]),
                              if_ready=float(v[k+"_score"][ready].mean()) if ready.any() else None)
                      for k in ARMS})


def analyse(z, r):
    v = evaluate(r["given"]["fork"], z["cue"])
    w = evaluate(r["free"]["fork"], z["cue"], r["free"]["ready"])
    freq = dict(given=frequencies(r["given"]["fork"], v["p"], z["cue"], z["lot"]))
    if r["free"]["ready"].sum() > 1:
        freq["free"] = frequencies(r["free"]["fork"], w["p"], z["cue"], z["lot"], r["free"]["ready"])
    return v, w, freq


def table(z, r, v, w):
    cols = dict(index=np.arange(len(z["seed"])), seed=z["seed"], gate_u=z["place"][:, 0],
                gate_a=z["place"][:, 1], gate_b=z["place"][:, 2], a_is_blank=z["blank"], lot=z["lot"],
                coin=z["coin"], last_is_a=(r["given"]["fork"]["own"]["last"] == z["place"][:, 1]).astype(int),
                delta=v["delta"], guessed=v["guessed"], usable=v["usable"].astype(int),
                error=v["error"], error_plain=v["error_plain"])
    for a, name in enumerate(("on", "off")):
        for j, k in enumerate("uab"):
            cols[f"p_{name}_{k}"] = np.take_along_axis(v["p"][:, a], z["place"][:, j:j+1], 1)[:, 0]
    for k in ARMS:
        for part in ("plus", "minus"):
            cols[f"{k}_{part}"] = v[f"{k}_{part}"]
        cols[k+"_score"] = v[k+"_score"].astype(int)
    for k in ("predict", "update", "recent"):
        cols[k+"_gain"] = v[k+"_gain"]
    q = r["free"]
    cols.update(free_ready=q["ready"].astype(int), free_second_room=q["second"]+1,
                free_test_room=np.where(q["ready"], q["at"]+1, 0), free_delta=w["delta"],
                free_usable=w["usable"].astype(int), free_predict_score=w["predict_score"].astype(int),
                free_update_score=w["update_score"].astype(int), free_recent_score=w["recent_score"].astype(int))
    return cols


def archive(out, z, r, cols):
    keep = ("gate", "side", "seen", "body", "reserve", "eaten", "spent", "left", "progress", "probs")
    paths = {}
    for name, q in r.items():
        paths.update({f"{name}/{k}": q["seen"][k] for k in keep})
        paths.update({f"{name}/{k}": q["after"][k] for k in ("weights", "base", "visits")})
        paths.update({f"{name}/{k}": q[k] for k in ("ready", "second", "at", "last")})
        fork = {k: v for k, v in q["fork"].items() if k != "fake"}
        np.savez_compressed(out/f"fork_{name}.npz", **flat(fork))
    fake = r["given"]["fork"]["fake"]
    paths.update({"fake/weights": fake["life"]["weights"], "fake/gate": fake["room"]["gate"],
                  "fake/body": fake["room"]["body"]})
    np.savez_compressed(out/"paths.npz", **paths)
    with (out/"paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(cols)
        writer.writerows(zip(*(c.tolist() for c in cols.values()), strict=True))


def development():
    """Rebuild the one development quantity that may stop the confirmation."""
    root = ARCHIVE/"dev"
    s = json.loads((root/"summary.json").read_text())
    with np.load(root/"fork_given.npz") as f, np.load(root/"inputs.npz") as z:
        p = chance(f["real/life/weights"])
        rich = (1 + z["cue"])/2
        usable = np.abs(((p[:, 0]-p[:, 1])*rich).sum(1)) >= .001
        for k, a in sample("dev").items():
            np.testing.assert_array_equal(z[k], a)
    require(s["status"] == "ok" and s["stage"] == "dev" and len(usable) == 256
            and int(usable.sum()) == s["judgement"]["usable"]["count"], "invalid development record")
    require(proceed(usable), "development stopped the confirmation: too few usable pairs")
    return dict(exp_id=s["exp_id"], git_commit=s["git_commit"], usable=int(usable.sum()), n=256)


def experiment(out, report):
    stage = report["stage"]
    z = sample(stage)
    rows = z["noise"]
    if stage == "confirm":
        rows = np.concatenate([rows, sample("dev")["noise"], sample("smoke")["noise"]])
    require(np.isfinite(rows).all() and len({hashlib.sha256(a.tobytes()).digest() for a in rows}) == len(rows),
            "duplicate noise")
    if out:
        np.savez_compressed(out/"inputs.npz", **z)
    r = simulate(z)
    if not out:
        for k, a in flat(r).items():
            print(k, a.shape, a.dtype)
        return
    if stage != "smoke":
        print("simulated", flush=True)
    try:
        report["checks"] = inspect(z, r)
    except BaseException:
        np.savez_compressed(out/"failure.npz", **flat(r))
        raise
    audit = check(z, r)
    report["checks"].update(reference_max_error=audit["max_error"], reference_ties=audit["ties"])
    v, w, freq = analyse(z, r)
    report["checks"]["frequencies"] = freq
    cols = table(z, r, v, w)
    archive(out, z, r, cols)
    require(all(abs(e["z"]) <= 5 for part in freq.values() for e in part.values()) or stage == "smoke",
            "realised choices do not match their probabilities")
    report.update(judgement=judge(v), free=free_summary(z, r["free"], w),
                  examples=exemplars(v["predict_score"]))
    print("checks", report["checks"]["reference_max_error"], report["checks"]["reference_ties"],
          "usable", report["judgement"]["usable"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="two pairs, print shapes and peak VRAM, save nothing")
    group.add_argument("--stage", choices=tuple(BASE))
    opts = parser.parse_args()
    stage = "smoke" if opts.dry_run else opts.stage
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"]/2**20, 2)

    n = SIZE[stage]
    report = dict(study="19", stage=stage, dtype="float32",
                  tf32_disabled=jax.config.jax_default_matmul_precision == "highest", jax=jax.__version__,
                  numpy=np.__version__, device=device.device_kind, seed_base=BASE[stage], n=n,
                  god_experiment=True, intervention="gates assigned in rooms 1-12; one point of room 12 blocked in a copy",
                  arms=ARMS, half_width=dict(primary=half_width(n, 2, .025), rivals=half_width(n, 4, .05/4)),
                  plan_commit=PLAN_COMMIT, plan_sha256=PLAN_SHA256, status="failed")
    if opts.dry_run:
        experiment(None, report)
        print("dry-run peak MiB", peak())
        return
    require(hashlib.sha256((ROOT/PLAN).read_bytes()).hexdigest() == PLAN_SHA256, "plan file changed")
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    report["seeds"] = seed_audit(states=stage == "smoke")
    proof = None
    if stage == "confirm":
        # All of this precedes the run ID and the first confirmation draw.
        done = [p.name for p in (ROOT/"runs").glob("exp19_confirm_*")] + [p.name for p in ARCHIVE.glob("confirm")]
        require(not done and "exp19_confirm" not in (ROOT/"runs/registry.csv").read_text(),
                "the confirmation has already been attempted")
        report["development"] = development()
        proof = receipt.verify(ROOT, PLAN, PLAN_COMMIT, PLAN_SHA256)
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp19_{stage}_%Y%m%d_%H%M%S")
    sha = git("rev-parse", "HEAD")
    require(proof is None or proof["execution"]["after"] == sha, "HEAD moved")
    out = ROOT/"runs"/eid
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    stamp = now.isoformat(timespec="seconds")
    report.update(exp_id=eid, git_commit=sha, timestamp=stamp,
                  started_utc=now.astimezone(dt.timezone.utc).isoformat(timespec="seconds"), receipt=proof)
    print(eid, sha, flush=True)
    try:
        if proof:
            (out/"receipt.json").write_text(json.dumps(dict(proof, started_utc=report["started_utc"]), indent=2)+"\n")
        (out/"prediction.md").write_text(
            (ROOT/PLAN).read_text()+"\n---\n\n"+(ROOT/NOTES).read_text()+"\n---\n\n実行前の設定\n\n```json\n"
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
        (out/"summary.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
        with (ROOT/"runs/registry.csv").open("a", newline="") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            csv.writer(stream, lineterminator="\n").writerow([
                eid, stamp, sha[:7], "exp19_jax", report["status"],
                f"world={BASE[stage]}+i ({stage};N={n})", "float32", report["tf32_disabled"], vram, seconds,
                f"god_experiment;host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"])


if __name__ == "__main__":
    main()
