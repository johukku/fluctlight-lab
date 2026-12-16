"""Experiment 12. Run with scripts/run_jax.sh on a clean Linux checkout."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from functools import partial
import json
import resource
import time
import traceback

import jax
import numpy as np

from exp05_forager import ROOT, git
from fluctlight.models.nutrient import rollout
from fluctlight.nutrient_reference import check_batch
from fluctlight.nutrient_stats import (
    ARMS, BASES, BOOT_SEED, DRAWS, PRIMARY, compare, design, inputs, match,
    require, stats, unique,
)

PLAN = ROOT / "docs/experiments/phase1-nutrient.md"
PILOT = ROOT / "docs/results/nutrient/pilot"
INTERRUPTED = ROOT / "docs/results/nutrient/interrupted"


@partial(jax.jit, static_argnums=(2, 3))
def batch(labels, noise, nutrient, arm, weights):
    return jax.vmap(lambda a, b, w: rollout(a, b, nutrient, arm, eval_weights=w))(
        labels, noise, weights
    )


def batch_slices(n):
    """Avoid an isolated 64-row tail without padding or changing any row."""
    start = 0
    while start < n:
        size = 192 if n - start == 320 else min(n-start, 256)
        yield slice(start, start+size)
        start += size


def run_cell(arrays, prefix, nutrient, arm, weights=None, *, saved=None):
    labels, noise = arrays[prefix+"_labels"], arrays[prefix+"_noise"]
    if saved is None:
        chunks = []
        for sl in batch_slices(len(labels)):
            w = weights[sl] if weights is not None else None
            chunks.append(jax.device_get(batch(labels[sl], noise[sl], nutrient, arm, w)))
        res = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    else:
        res = saved
    require(all(np.isfinite(v).all() for v in res.values()) and np.all(res["finite"]),
            "nonfinite "+prefix)
    require(np.max(res["trace_max"]) <= 5.001, "trace bound")
    total = res["food_total"] + res["body"] + res["reserve"] + res["spent"].cumsum(1)
    require((total == (8 + 3*(labels == nutrient).sum((1, 2)))[:, None]).all(), "balance")
    if weights is not None:
        require(np.all(res["weights"] == weights[:, None, :]), "snapshot mutated")
    err = check_batch(labels, noise, nutrient, arm, res, eval_weights=weights)
    require(np.isfinite(err) and err <= 5e-5, "reference mismatch")
    return res, float(err)


def stage_design(stage, report):
    if stage != "confirm":
        return 2 if stage == "dry" else 128
    pilot = json.loads((PILOT / "summary.json").read_text())
    require(pilot["status"] == "ok" and pilot["stage"] == "pilot" and pilot["n"] == 128,
            "missing successful pilot")
    with (PILOT / "paired.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 128, "pilot size")
    sizing = design([np.std([float(r[k]) for r in rows], ddof=1) for k in PRIMARY])
    require(sizing == pilot["design"], "pilot sizing mismatch")
    report.update(design=sizing, pilot_id=pilot["exp_id"], pilot_commit=pilot["git_commit"])
    return sizing["n"]


def describe(res, cols, name):
    intake = res["eaten"].sum(1, dtype=float)
    consumed = res["consumed"] > 0
    junk = (consumed & (res["eaten"] == 0)).sum(1)
    survival = res["alive"][:, -1]
    cols[name] = intake
    cols[name+"_survived"] = survival.astype(int)
    cols[name+"_zero_food"] = junk
    info = dict(intake=stats(intake), survived=int(survival.sum()),
                no_nutrition=int((intake==0).sum()), no_consumption=int((~consumed.any(1)).sum()),
                zero_food=stats(junk), clips=int(res["clipped"].sum()))
    if name.startswith("train"):
        info["checkpoints"] = {}
        for step in (14, 32, 64, 96):
            y = res["eaten"][:, :step].sum(1, dtype=float)
            cols[f"{name}_{step}"] = y
            info["checkpoints"][str(step)] = stats(y)
    return info


def experiment(out, report):
    n, stage = report["n"], report["stage"]
    dry = stage == "dry"
    steps = 2 if dry else 96
    snap = 1 if dry else 13
    arrays = inputs(stage, n, steps)
    resume = "resumed_from" in report
    if resume:
        with np.load(INTERRUPTED / "inputs.npz") as archive:
            for k, v in arrays.items():
                require(np.array_equal(v, archive[k]), "resumed input mismatch "+k)
            arrays = dict(archive)
    if stage == "confirm":
        with np.load(PILOT / "inputs.npz") as old:
            unique(arrays, old)
            for key, v in inputs("pilot", 128, 96).items():
                require(np.array_equal(old[key], v), "pilot inputs changed")
    else:
        unique(arrays)
    if not dry:
        np.savez_compressed(out / "inputs.npz", **arrays)
    cols = dict(index=np.arange(n), train_seed=arrays["train_seed"], eval_seed=arrays["eval_seed"])
    cells = report["cells"] = {}
    report["max_error"] = 0.
    starts = {}
    for arm in ARMS:
        traces, snapshots = {}, {}
        archive = {}
        if resume and arm in ("F", "S"):
            with np.load(INTERRUPTED / f"traces_{arm}.npz") as z:
                archive = dict(z)

        def saved_cell(prefix):
            if not archive:
                return None
            result = {k.removeprefix(prefix): v for k, v in archive.items() if k.startswith(prefix)}
            require(result, "missing saved cell "+prefix)
            return result

        for train_id, x in enumerate("AB", 1):
            key = f"train_{arm}_{x}"
            res, err = run_cell(arrays, "train", train_id, arm, saved=saved_cell(f"train_{x}_"))
            report["max_error"] = max(err, report["max_error"])
            require(np.all(res["alive"][:, snap]), "early death")
            for field in ("action", "p_eat", "here", "consumed"):
                init = res[field][:, 0]
                require(np.array_equal(starts.setdefault(field, init), init), "initial "+field)
            snapshots[x] = res["weights"][:, snap].copy()
            if not dry:
                cells[key] = describe(res, cols, key)
                traces.update({f"train_{x}_{k}": v for k, v in res.items()})
        if arm == "D" and not dry:
            for j, name in enumerate(("move", "eat")):
                a, b = (snapshots[k].astype(float) for k in "AB")
                cols[name+"_preference"] = (a[:, j]-a[:, 6+j]+b[:, 6+j]-b[:, j])/2
        for x in "AB":
            for eval_id, y in enumerate("AB", 1):
                key = f"eval_{arm}_{x}{y}"
                res, err = run_cell(arrays, "eval", eval_id, arm, snapshots[x],
                                    saved=saved_cell(f"eval_{x}{y}_"))
                report["max_error"] = max(err, report["max_error"])
                if not dry:
                    if arm == "F" and x == "B":
                        for k, v in res.items():
                            require(np.array_equal(v, traces[f"eval_A{y}_{k}"]), "F mismatch "+k)
                    cells[key] = describe(res, cols, key)
                    traces.update({f"eval_{x}{y}_{k}": v for k, v in res.items()})
        if dry:
            print(arm, "labels", arrays["train_labels"].shape, "noise", arrays["eval_noise"].shape,
                  "weights", res["weights"].shape, res["weights"].dtype)
            continue
        np.savez_compressed(out / f"traces_{arm}.npz", **traces)
        aa, ab, ba, bb = [cols[f"eval_{arm}_{pair}"] for pair in ("AA", "AB", "BA", "BB")]
        cols[arm+"_match"] = match(aa, ab, ba, bb)
        cols[arm+"_same"] = (aa+bb)/2
        cols[arm+"_opposite"] = (ab+ba)/2
        cols[arm+"_life"] = (cols[f"train_{arm}_A"] + cols[f"train_{arm}_B"])/2
    if dry:
        return
    require(np.all(cols["F_match"] == 0), "fixed transfer effect")
    cols["D_minus_S_match"] = cols["D_match"] - cols["S_match"]
    for ctrl in "SF":
        cols["life_D_minus_"+ctrl] = cols["D_life"] - cols[ctrl+"_life"]
    report["primary"] = compare(*(cols[k] for k in PRIMARY))
    report["secondary"] = {k: stats(v) for k, v in cols.items()
                           if not k.startswith(("train_", "eval_")) and k != "index"}
    if stage == "pilot":
        report["design"] = design([report["primary"][k]["sd"] for k in PRIMARY])
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(cols)
        writer.writerows(zip(*cols.values(), strict=True))
    from fluctlight.nutrient_plot import plot
    plot(report, out / "intake.png")
    print(report["design"], report["primary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--stage", choices=("pilot", "confirm"))
    mode.add_argument("--resume", action="store_true", help="Continue the archived confirmation using saved F and S")
    args = parser.parse_args()
    stage = "dry" if args.dry_run else ("confirm" if args.resume else args.stage)
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"] / 2**20, 2)

    report = dict(stage=stage, dtype="float32", tf32_disabled=jax.config.jax_default_matmul_precision == "highest",
                  jax=jax.__version__, numpy=np.__version__, device=device.device_kind,
                  seed_bases=BASES[stage], bootstrap_seed=BOOT_SEED, draws=DRAWS,
                  god_experiment=False, status="failed")
    if args.dry_run:
        report.update(n=2)
        experiment(None, report)
        print("dry-run peak MiB", peak(), "max error", report["max_error"])
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp12_{stage}_%Y%m%d_%H%M%S")
    sha = git("rev-parse", "HEAD")
    out = ROOT / "runs" / eid
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    stamp = now.isoformat(timespec="seconds")
    report.update(exp_id=eid, git_commit=sha, timestamp=stamp, steps=96, snapshot_step=14)
    print(eid, sha, flush=True)
    try:
        report["n"] = stage_design(stage, report)
        if args.resume:
            previous = json.loads((INTERRUPTED / "summary.json").read_text())
            require(previous["stage"] == "confirm" and previous["status"] == "failed"
                    and previous["n"] == report["n"] and previous["design"] == report["design"]
                    and previous["seed_bases"] == list(report["seed_bases"])
                    and "primary" not in previous, "not an unfinished confirmation")
            report.update(resumed_from=previous["exp_id"], reuse=["F", "S"],
                          batch_rows=[s.stop-s.start for s in batch_slices(report["n"])])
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
        a, b = BASES[stage]
        with (ROOT / "runs/registry.csv").open("a", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerow([
                eid, stamp, sha[:7], "exp12_nutrient_jax", report["status"],
                f"train={a}+i;eval={b}+i ({stage};N={report.get('n','?')})", "float32",
                report["tf32_disabled"], vram, seconds, f"host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"
            ])


if __name__ == "__main__":
    main()
