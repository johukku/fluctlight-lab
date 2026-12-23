"""Experiment 14. Run with scripts/run_jax.sh on a clean Linux checkout."""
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
from fluctlight.models.paid_cue import MODES, rollout
from fluctlight.cue_reference import check_batch
from fluctlight.cue_stats import (
    BASES, BOOT_SEED, DRAWS, PRIMARY, compare, design, inputs, paired_looks, probe,
)
from fluctlight.nutrient_stats import require, stats

PLAN = ROOT / "docs/experiments/phase1-paid-cue.md"
PILOT = ROOT / "docs/results/paid-cue/pilot"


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


@partial(jax.jit, static_argnums=(3, 4))
def batch(target, cue, noise, mode, gate="off"):
    return jax.vmap(lambda t, c, z: rollout(t, c, z, mode, gate=gate))(target, cue, noise)


def run_cell(data, world, mode, *, gate="off"):
    target, cue, noise = data["target"], data[world], data["noise"]
    parts = []
    for i in range(0, len(target), 256):
        sl = slice(i, i+256)
        parts.append(jax.device_get(batch(target[sl], cue[sl], noise[sl], mode, gate)))
    res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    require(all(np.isfinite(v).all() for v in res.values()) and res["finite"].all(), "nonfinite")
    require(np.abs(res["trace"]).max() <= 5.001, "trace bound")
    total = res["body"] + res["reserve"] + res["spent"].cumsum(1) + res["food_total"]
    require((total == 8 + 3*cue.shape[1]).all(), "energy imbalance")
    require((res["food_total"] + res["eaten"].cumsum(1) == 3*cue.shape[1]).all(), "stock")
    require(res["alive"][:, :4].all(), "early death")
    available = 8 + (res["eaten"]-res["spent"]).cumsum(1) - res["eaten"] + res["spent"]
    extra = np.where((res["look"] == 1) & (mode != "free"), np.clip(available-.5625, 0, .5625), 0)
    require(np.array_equal(res["extra"], extra), "incorrect observation fee")
    for k in ("weights", "baseline", "trace", "body", "reserve", "food_total"):
        require((np.diff(res[k], axis=1)[~res["alive"][:, :-1]] == 0).all(), "dead drift "+k)
    err = check_batch(target, cue, noise, mode, res, gate=gate)
    require(np.isfinite(err) and err <= 5e-5, "independent reference mismatch")
    return res, float(err)


def describe(key, res, cols, code):
    look = res["look"]
    paid = look == 1
    y = res["eaten"].sum(1, dtype=float)
    q = probe(res["weights"][:, 3, :3], code)
    cols[key+"_q"] = q
    cols[key+"_intake"] = y
    cols[key+"_alive"] = res["alive"][:, -1].astype(int)
    cols[key+"_looks"] = paid.sum(1)
    cols[key+"_early"] = paid[:, :5].sum(1)
    cols[key+"_cost"] = res["extra"].sum(1)
    cols[key+"_entered"] = (look >= 0).sum(1)
    return dict(intake=stats(y), survived=int(res["alive"][:, -1].sum()),
                no_intake=int((y==0).sum()), clips=int(res["clips"].sum()),
                q=stats(q), looks=stats(paid.sum(1)), early=stats(paid[:, :5].sum(1)),
                entered=stats((look >= 0).sum(1)), cost=stats(res["extra"].sum(1)),
                steps=int((look>=0).sum()+(res["side"]>=0).sum()+(res["extra"]>0).sum()))


def experiment(out, report):
    n, stage = report["n"], report["stage"]
    dry = stage == "dry"
    data = inputs(stage, n)
    pilot = {}
    if stage == "confirm":
        with np.load(PILOT / "inputs.npz") as z:
            pilot = dict(z)
        for k, v in inputs("pilot", 128).items():
            require(np.array_equal(pilot[k], v), "pilot changed "+k)
    for k in ("seed", "target", "random", "noise"):
        a = data[k] if not pilot else np.concatenate([pilot[k], data[k]])
        require(np.isfinite(a).all(), "nonfinite "+k)
        if not dry:
            require(len({v.tobytes() for v in a}) == len(a), "duplicate "+k)
    if not dry:
        np.savez_compressed(out / "inputs.npz", **data)
    cols = dict(index=np.arange(n), seed=data["seed"], code=data["code"])
    cells = report["cells"] = {}
    report["max_error"] = 0.
    for mode in MODES:
        pair = {}
        for world in ("signal", "random"):
            key = mode+"_"+world
            r, err = run_cell(data, world, mode)
            report["max_error"] = max(report["max_error"], err)
            pair[world] = r
            if not dry:
                cells[key] = describe(key, r, cols, data["code"])
        a, b = pair.values()
        if mode in ("blind", "fixed", "direct"):
            for k in a:
                if mode != "fixed" or k not in ("trace", "seen"):
                    require(np.array_equal(a[k], b[k]), "control mismatch "+mode+" "+k)
        if dry:
            print(mode, "target", data["target"].shape, "weights", a["weights"].shape,
                  a["weights"].dtype, "steps", int((a["look"]>=0).sum()+(a["side"]>=0).sum()))
            continue
        np.savez_compressed(out / f"traces_{mode}.npz",
                            **{x+"_"+k: v for x, r in pair.items() for k, v in r.items()})
        common, diff = paired_looks(a["look"], b["look"])
        require(common[:, :5].all(), "common early gates")
        cols[mode+"_common"] = common.sum(1)
        cols[mode+"_delta"] = diff.sum(1)
        if mode == "learn":
            cols["use_pt"] = (cols["learn_signal_q"] - cols["learn_random_q"])*100
            cols["look_pt"] = 100*diff.sum(1)/32
            report["blocks"] = []
            for j in range(0, 32, 8):
                mask = common[:, j:j+8]
                report["blocks"].append(dict(start=j+1, common=int(mask.sum()),
                    **{x: int(((r["look"][:, j:j+8] == 1) & mask).sum()) for x,r in pair.items()}))
    if dry:
        return
    report["primary"] = compare(cols)
    report["by_code"] = {str(c): stats(cols["use_pt"][cols["code"] == c]) for c in (-1, 1)}
    if stage == "pilot":
        report["design"] = design([report["primary"][k]["sd"] for k in PRIMARY])
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(cols)
        writer.writerows(zip(*cols.values(), strict=True))
    from fluctlight.cue_plot import plot
    plot(report, out / "effects.png")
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
    eid = now.strftime(f"exp14_{stage}_%Y%m%d_%H%M%S")
    sha = git("rev-parse", "HEAD")
    out = ROOT / "runs" / eid
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    stamp = now.isoformat(timespec="seconds")
    report.update(exp_id=eid, git_commit=sha, timestamp=stamp, rooms=32, max_steps=96, modes=MODES)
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
                eid, stamp, sha[:7], "exp14_paid_cue_jax", report["status"],
                f"world={base}+i ({stage};N={report.get('n','?')})", "float32",
                report["tf32_disabled"], vram, seconds, f"host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"
            ])


if __name__ == "__main__":
    main()
