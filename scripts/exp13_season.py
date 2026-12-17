"""Experiment 13. Run with scripts/run_jax.sh on a clean Linux checkout."""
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

from exp12_nutrient import batch_slices
from exp05_forager import ROOT, git
from fluctlight.models.nutrient import rollout
from fluctlight.nutrient_reference import check_batch
from fluctlight.nutrient_stats import DRAWS, compare, design, require, stats

PLAN = ROOT / "docs/experiments/phase1-season.md"
PILOT = ROOT / "docs/results/season/pilot"
BASES = {"dry": 27_000_000, "pilot": 28_000_000, "confirm": 29_000_000}
MODES = ("full", "hold", "common")
PRIMARY = ("flip_minus_hold", "flip_minus_common")
BOOT_SEED = 130918


def inputs(stage, n, steps):
    seeds = BASES[stage] + np.arange(n)
    labels = np.empty((n, 16, 16), np.int32)
    noise = np.empty((n, steps, 5), np.float32)
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        u = rng.random((16, 16))
        labels[i] = np.where(u < .2, 1, np.where(u < .4, 2, 0))
        labels[i, 8, 8] = 0
        noise[i] = rng.gumbel(size=(steps, 5))
    return dict(seed=seeds, labels=labels, noise=noise)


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


@partial(jax.jit, static_argnums=(2, 3))
def batch(labels, noise, nutrient, season):
    return jax.vmap(lambda a, b: rollout(a, b, nutrient, "D", season=season))(labels, noise)


def run_cell(labels, noise, nutrient, season):
    chunks = [jax.device_get(batch(labels[sl], noise[sl], nutrient, season))
              for sl in batch_slices(len(labels))]
    res = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    err = check_batch(labels, noise, nutrient, "D", res, season=season)
    require(np.isfinite(err) and err <= 5e-5, "reference mismatch")
    require(np.max(res["trace_max"]) <= 5.001, "trace bound")
    total = res["food_total"] + res["body"] + res["reserve"] + res["spent"].cumsum(1)
    require((total == (8 + 3*(labels == nutrient).sum((1, 2)))[:, None]).all(), "balance")
    cut = season[0]
    require(res["alive"][:, cut-1].all(), "early death")
    if season[2] == "hold":
        require((res["weights"][:, cut:] == res["weights"][:, cut-1:cut]).all(), "hold")
    return res, err


def describe(res, cols, key, nutrient):
    post = res["eaten"][:, 14:].cumsum(1, dtype=float)
    cols[key] = post[:, -1]
    cols[key+"_alive"] = res["alive"][:, -1].astype(int)
    for end in (16, 24, 32, 48, 64, 96):
        cols[f"{key}_{end}"] = post[:, end-15]
    # Counterfactual left/right comparison at B=6, reserve=2. No action is fed back.
    w = res["weights"].astype(float)
    diff = w[:, :, 6] - w[:, :, 0] + .4*(w[:, :, 8]-w[:, :, 4]) + .2*(w[:, :, 9]-w[:, :, 5])
    if nutrient == 2:
        diff = -diff
    old = diff[:, 13] < 0
    crossed = (diff[:, 14:] > 0) & res["alive"][:, 14:]
    reversal = old & crossed.any(1)
    cols[key+"_old"] = old.astype(int)
    cols[key+"_first_reverse"] = np.where(reversal, crossed.argmax(1)+15, 0)
    return dict(intake=stats(post[:, -1]), survived=int(res["alive"][:, -1].sum()),
                no_intake=int((post[:, -1] == 0).sum()), clips=int(res["clipped"].sum()),
                old=int(old.sum()), reversed_alive=int(reversal.sum()))


def experiment(out, report):
    n, stage = report["n"], report["stage"]
    dry = stage == "dry"
    cut = 1 if dry else 14
    data = inputs(stage, n, 2 if dry else 96)
    old = {}
    if stage == "confirm":
        with np.load(PILOT / "inputs.npz") as z:
            old = dict(z)
        for k, v in inputs("pilot", 128, 96).items():
            require(np.array_equal(old[k], v), "altered pilot inputs")
    for k, v in data.items():
        both = np.concatenate([old[k], v]) if old else v
        require(np.isfinite(both).all() and len({a.tobytes() for a in both}) == len(both),
                "invalid or duplicate "+k)
    if not dry:
        np.savez_compressed(out / "inputs.npz", **data)
    cols = dict(index=np.arange(n), seed=data["seed"])
    cells = report["cells"] = {}
    report["max_error"] = 0.
    for nutrient, x in enumerate("AB", 1):
        prefix = None
        for world in ("flip", "stable"):
            traces = {}
            for mode in MODES:
                key = f"{world}_{x}_{mode}"
                res, err = run_cell(data["labels"], data["noise"], nutrient,
                                    (cut, world == "flip", mode))
                report["max_error"] = max(err, report["max_error"])
                if prefix is None:
                    prefix = {k: v[:, :cut].copy() for k, v in res.items()}
                for k, v in res.items():
                    require(np.array_equal(prefix[k], v[:, :cut]), "pre-switch mismatch "+key+" "+k)
                if mode == "full":
                    first = res["action"][:, cut]
                require(np.array_equal(res["action"][:, cut], first), "first action mismatch")
                if not dry:
                    cells[key] = describe(res, cols, key, nutrient)
                    traces.update({mode+"_"+k: v for k, v in res.items()})
            if not dry:
                np.savez_compressed(out / f"traces_{world}_{x}.npz", **traces)
    if dry:
        print("labels", data["labels"].shape, "noise", data["noise"].shape,
              "weights", res["weights"].shape, res["weights"].dtype)
        return
    for world in ("flip", "stable"):
        for mode in MODES:
            cols[f"{world}_{mode}"] = (cols[f"{world}_A_{mode}"] + cols[f"{world}_B_{mode}"])/2
        for mode in MODES[1:]:
            cols[f"{world}_minus_{mode}"] = cols[world+"_full"] - cols[f"{world}_{mode}"]
    for mode in MODES[1:]:
        cols["interaction_"+mode] = cols["flip_minus_"+mode] - cols["stable_minus_"+mode]
    report["primary"] = compare(*(cols[k] for k in PRIMARY), keys=PRIMARY, seed=BOOT_SEED)
    report["secondary"] = {k: stats(v) for k, v in cols.items()
                           if "_A_" not in k and "_B_" not in k and k not in ("index", "seed")}
    if stage == "pilot":
        report["design"] = design([report["primary"][k]["sd"] for k in PRIMARY])
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(cols)
        writer.writerows(zip(*cols.values(), strict=True))
    from fluctlight.season_plot import plot
    plot(report, out / "intake.png")
    print(report["design"], report["primary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--stage", choices=("pilot", "confirm"))
    args = parser.parse_args()
    stage = "dry" if args.dry_run else args.stage
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"] / 2**20, 2)

    report = dict(stage=stage, dtype="float32", tf32_disabled=jax.config.jax_default_matmul_precision == "highest",
                  jax=jax.__version__, numpy=np.__version__, device=device.device_kind,
                  seed_base=BASES[stage], bootstrap_seed=BOOT_SEED, draws=DRAWS,
                  god_experiment=False, status="failed")
    if args.dry_run:
        report.update(n=2)
        experiment(None, report)
        print("dry-run peak MiB", peak(), "max error", report["max_error"])
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp13_{stage}_%Y%m%d_%H%M%S")
    sha = git("rev-parse", "HEAD")
    out = ROOT / "runs" / eid
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    stamp = now.isoformat(timespec="seconds")
    report.update(exp_id=eid, git_commit=sha, timestamp=stamp, steps=96, switch_after=14, modes=MODES)
    print(eid, sha, flush=True)
    try:
        report["n"] = stage_design(stage, report)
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
        base = BASES[stage]
        with (ROOT / "runs/registry.csv").open("a", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerow([
                eid, stamp, sha[:7], "exp13_season_jax", report["status"],
                f"world={base}+i ({stage};N={report.get('n','?')})", "float32",
                report["tf32_disabled"], vram, seconds, f"host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"
            ])


if __name__ == "__main__":
    main()
