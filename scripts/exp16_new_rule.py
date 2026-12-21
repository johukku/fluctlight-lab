"""Experiment 16. Run with scripts/run_jax.sh on the Linux checkout."""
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
import numpy as np

from exp05_forager import ROOT, git
from fluctlight.cue_stats import compare, DRAWS
from fluctlight.models import zones
from fluctlight.nutrient_stats import require, stats
from fluctlight.rule_reference import check_rules

PLAN = ROOT / "docs/experiments/phase1-new-rule.md"
PILOT = ROOT / "docs/results/new-rule/pilot"
BASE = {"dry": 39_000_000, "pilot": 40_000_000, "confirm": 41_000_000}
WORLDS = ("same", "rule", "noise")
MODES = ("first", "sparse", "recent", "off", "fixed")
KEYS = ("vs_same_pt", "vs_noise_pt")
BOOT = 160001
HALF = 128


def sample(stage, n):
    seeds = np.arange(n) + BASE[stage]
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        roles = rng.permutation(3).astype(np.int32)
        bits = rng.integers(0, 2, 642).astype(np.int32)*2-1
        draws = np.column_stack([rng.gumbel(size=(256, 3)), rng.logistic(size=256)])
        rows.append((roles, bits[:256], bits[256], bits[257], bits[258:514],
                     bits[514:], draws.astype(np.float32)))
    names = ("roles", "marks", "old", "new", "distractor", "scrambled", "noise")
    return dict(seed=seeds, **{k: np.stack(v) for k, v in zip(names, zip(*rows), strict=True)})


def arguments(z, world, dry=False):
    x = z["marks"]
    k = np.zeros_like(x)
    if world == "rule":
        k[:, HALF:] = z["new"][:, None]*x[:, HALF:]
    elif world == "noise":
        k[:, HALF:] = z["scrambled"]
    elif world != "same":
        raise ValueError(world)
    y = np.stack([k, x*z["old"][:, None], z["distractor"]], axis=2)
    labels = np.take_along_axis(y, z["roles"][:, None, :], axis=2)
    end = 1 if dry else 256
    return z["roles"], x[:, :end], labels[:, :end], z["noise"][:, :end]


@partial(jax.jit, static_argnums=(4,))
def batch(roles, marks, labels, noise, mode):
    policy = mode if mode in ("fixed", "off") else "progress"
    schedule = mode if mode in ("first", "sparse") else "recent"
    return jax.vmap(lambda *a: zones.rollout(*a, "equal", policy, schedule=schedule))(
        roles, marks, labels, noise)


def sizing(cols):
    deviations = [float(np.std(cols[key], ddof=1)) for key in KEYS]
    raw = 512*math.ceil((2.25*max(deviations)/.18)**2/512)
    n = min(8192, max(4096, raw))
    widths = [2.25*sd/math.sqrt(n) for sd in deviations]
    return dict(sds=deviations, raw_n=raw, n=n, halfwidths_pt=widths,
                precision_shortfall=max(widths) > .18)


def setup(report):
    if report["stage"] == "pilot":
        return 256
    pilot = json.loads((PILOT/"summary.json").read_text())
    rows = np.genfromtxt(PILOT/"paired.csv", delimiter=",", names=True)
    size = sizing(rows)
    require(pilot["stage"] == "pilot" and pilot["status"] == "ok"
            and len(rows) == 256 and size == pilot["design"], "missing or altered pilot")
    report.update(design=size, pilot_id=pilot["exp_id"], pilot_commit=pilot["git_commit"])
    return size["n"]


def inspect(args, mode, r):
    require(all(np.isfinite(v).all() for v in r.values()) and r["finite"].all(), "nonfinite")
    require(np.abs(r["trace"]).max() <= 5.001, "trace bound")
    require(r["alive"].all() and (r["eaten"] == 1.125).all()
            and (r["spent"] == 1.125).all(), "unexpected hunger or death")
    residual = np.diff(r["loss"], axis=1, prepend=0.) + r["progress"] - r["change"]
    require(abs(residual).max() < 1e-6, "loss ledger")
    require((r["progress"][r["change"] != 0] == 0).all(), "reward at replacement")
    err = float(check_rules(*args, mode, r))
    require(np.isfinite(err) and err <= 5e-5, "independent transition mismatch")
    return err


def describe(z, r, world, name, cols, records, recent):
    idx = np.arange(len(z["seed"]))
    kin, uin = [np.argmax(z["roles"] == i, 1) for i in range(2)]
    dest = z["roles"][idx[:, None], r["gate"]]
    code = (r["gate"]*2+r["side"]).astype(np.uint8)
    records[name] = code
    # Per-gate states at the end of a room, probabilities before choosing.
    prob = r["probs"][idx, :, kin]
    theta = r["theta"][idx, :, kin]
    if name.startswith("recent_"):
        for key, a in [("p", prob), ("theta", theta), ("c", r["progress"]),
                       ("held", r["held"][idx, :, kin])]:
            recent[world+"_"+key] = a.copy()
    end = theta[:, -1].astype(float)
    u_loss = (r["theta"][idx, HALF-1, uin].astype(float)-z["old"])**2
    k_loss = {"same": end**2, "rule": (end-z["new"])**2, "noise": 1+end**2}[world]
    after = np.s_[:, HALF:]
    k_prog = np.where(dest == 0, r["progress"], 0.)[after].sum(1, dtype=float)
    swap = np.where(dest == 0, r["change"], 0.)[after].sum(1, dtype=float)
    data = dict(K=(dest[after] == 0).sum(1), U=(dest[after] == 1).sum(1),
                Kprob=prob[after].mean(1, dtype=float), Kprogress=k_prog,
                Kchange=swap, Kloss=k_loss, Uloss=u_loss)
    for key, value in data.items():
        cols[name+"_"+key] = value
    return dict(survived=int(r["alive"][:, -1].sum()), clips=int(r["clips"].sum()),
                steps=2*int(r["alive"].size), intake=stats(r["eaten"].sum(1)),
                blocks={key: (dest == j).reshape(len(idx), 4, 64).sum((0, 2)).tolist()
                        for j, key in enumerate("KUN")},
                u_learned=int((u_loss <= .1).sum()), k_learned=int((k_loss <= .1).sum()),
                **{k: stats(v) for k, v in data.items()})


def contrasts(cols):
    for ref, key in zip(("same", "noise"), KEYS, strict=True):
        for mode in MODES:
            x = cols[mode+"_rule_K"] - cols[mode+"_"+ref+"_K"]
            cols[mode+"_"+key] = 100*x/HALF
        cols[key] = cols["recent_"+key] - cols["off_"+key]
        cols["refresh_"+key] = cols["recent_"+key] - cols["sparse_"+key]


def exemplars(x):
    return sorted({0, *np.flatnonzero(x > 0)[:1], *np.flatnonzero(x < 0)[:1]})


def experiment(out, report):
    stage, n = report["stage"], report["n"]
    dry = stage == "dry"
    z = sample(stage, n)
    prior = {}
    if stage == "confirm":
        with np.load(PILOT/"inputs.npz") as f:
            prior = dict(f)
        for k, v in sample("pilot", 256).items():
            np.testing.assert_array_equal(prior[k], v)
    for key in ("seed", "marks", "noise", "distractor", "scrambled"):
        a = np.concatenate([prior[key], z[key]]) if prior else z[key]
        require(np.isfinite(a).all() and len({v.tobytes() for v in a}) == len(a),
                "invalid or duplicate "+key)
    if not dry:
        np.savez_compressed(out/"inputs.npz", **z)
    cols = dict(index=np.arange(n), seed=z["seed"])
    records, recent = {}, {}
    report.update(cells={}, max_error=0.)
    for mode in MODES:
        prefix = {}
        for world in WORLDS:
            name = mode+"_"+world
            args = arguments(z, world, dry)
            r = jax.device_get(batch(*args, mode))
            err = inspect(args, mode, r)
            report["max_error"] = max(err, report["max_error"])
            if dry:
                print(name, r["gate"].shape, r["weights"].shape, r["weights"].dtype)
            else:
                if world == "same":
                    prefix = {k: v[:, :HALF].copy() for k, v in r.items()}
                else:
                    for k, v in r.items():
                        require(np.array_equal(prefix[k], v[:, :HALF]), "prefix "+name+" "+k)
                report["cells"][name] = describe(z, r, world, name, cols, records, recent)
                if mode in ("off", "fixed"):
                    require(np.array_equal(records[name], records[mode+"_same"]), "knockout "+name)
                print(name, "audited", err, flush=True)
            del r, args
        del prefix
    if dry:
        return
    contrasts(cols)
    report["primary"] = compare(cols, keys=KEYS, seed=BOOT)
    report["auxiliary"] = {k: stats(v) for k, v in cols.items() if k.endswith("_pt") and k not in KEYS}
    if stage == "pilot":
        report["design"] = sizing(cols)
    examples = np.array(exemplars(cols[KEYS[0]]))
    report["examples"] = examples.tolist()
    np.savez_compressed(out/"decisions.npz", **records)
    np.savez_compressed(out/"examples.npz", index=examples, **{k: v[examples] for k,v in recent.items()})
    with (out/"paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(cols)
        writer.writerows(zip(*cols.values(), strict=True))
    from fluctlight.rule_plot import plot
    plot(report, out/"effects.png")
    print(report["design"], report["primary"])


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

    report = dict(stage=stage, dtype="float32", tf32_disabled=jax.config.jax_default_matmul_precision == "highest",
                  jax=jax.__version__, numpy=np.__version__, device=device.device_kind,
                  seed_base=BASE[stage], bootstrap_seed=BOOT, draws=DRAWS, god_experiment=False,
                  status="failed", rooms=256, switch_room=129, modes=MODES, worlds=WORLDS)
    if opts.dry_run:
        report.update(n=2, rooms=1)
        experiment(None, report)
        print("dry-run peak MiB", peak(), "max error", report["max_error"])
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp16_{stage}_%Y%m%d_%H%M%S")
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
            csv.writer(stream, lineterminator="\n").writerow([
                eid, stamp, sha[:7], "exp16_jax", report["status"],
                f"world={BASE[stage]}+i ({stage};N={report.get('n','?')})","float32",
                report["tf32_disabled"], vram, seconds, f"host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"
            ])


if __name__ == "__main__":
    main()
