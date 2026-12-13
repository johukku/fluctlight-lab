"""Phase 1 diagnostic A. Run via scripts/run_jax.sh python scripts/exp06_readout.py."""
import argparse
import csv
import datetime as dt
from functools import partial
import json
import resource
import shutil
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

import exp05_forager as base
from fluctlight.forager_metrics import paired_stats, per_world
from fluctlight.forager_plot import plot_pairs
from fluctlight.forager_reference import check_numpy
from fluctlight.models import forager as f

SEEDS = tuple(range(20000, 20256))
FIXED = ("reflex", "reflex_cut")
ARMS = FIXED + ("learn", "learn_cut")
PROTOCOL = base.ROOT / "docs/experiments/phase1-readout.md"


@partial(jax.jit, static_argnums=(2, 3))
def batch(foods, noise, arm, cut):
    return jax.vmap(lambda g, z: f.rollout(g, z, arm, cut_empty=cut))(foods, noise)


def collect(foods, noise):
    results, weights, probes = {}, {}, {}
    for name in ARMS:
        arm, cut = name.removesuffix("_cut"), name.endswith("_cut")
        w = f.initial_weights(arm)
        weights[name] = np.asarray(w)
        probes[name] = float(f.probe(w, arm, cut_empty=cut))
        results[name] = jax.device_get(jax.block_until_ready(batch(foods, noise, arm, cut)))
    return results, weights, probes


def verify(results, foods, noises, weights, probes, report):
    checks = base.evaluate_checks(results, weights, probes, foods, SEEDS, arms=ARMS, fixed_arms=FIXED)
    report["checks"] = checks
    mismatches = [key for key in base.OUT_KEYS if not np.array_equal(
        results["reflex"][key], results["reflex_cut"][key])]
    checks["fixed_identity"] = dict(passed=not mismatches, mismatches=mismatches)
    if not all(item["passed"] for item in checks.values()):
        raise RuntimeError("Trajectory invariants failed: see summary.json")
    errs = {}
    checks["numpy"] = dict(passed=False, max_errors=errs)
    for arm, res in results.items():
        peak = 0.
        for i, seed in enumerate(SEEDS):
            try:
                peak = max(peak, check_numpy(foods[i], noises[i], {k: v[i] for k, v in res.items()},
                                             arm.startswith("learn"), arm.endswith("_cut")))
            except AssertionError as exc:
                raise RuntimeError(f"NumPy mismatch {seed=} {arm=}: {exc}") from exc
        errs[arm] = peak
    checks["numpy"]["passed"] = True


def summarize(results, out, report):
    metrics = {name: per_world(res) for name, res in results.items()}
    diffs = {k: np.asarray(v, dtype=float) - metrics["learn"][k]
             for k, v in metrics["learn_cut"].items()}
    report["differences"] = {k: paired_stats(v) for k, v in diffs.items()}
    report["arms"] = {}
    columns = {"seed": SEEDS}
    for name, measures in metrics.items():
        report["arms"][name] = {}
        for k, v in measures.items():
            columns[f"{name}_{k}"] = v
            valid = v[np.isfinite(v)]
            report["arms"][name][k] = dict(n=len(valid), mean=float(valid.mean()) if valid.size else None,
                                          sd=float(valid.std(ddof=1)) if len(valid)>1 else None)
    columns.update({f"diff_{k}": v for k, v in diffs.items()})
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))
    plot_pairs(diffs["intake"], out / "intake.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError("GPU backend required")

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"] / 2**20, 2)

    if args.dry_run:
        data, _, _ = collect(*base.make_worlds((99999,), 2))
        print("dry-run: 4 arms, weights", data["learn_cut"]["weights"].shape, "JAX peak MiB", peak())
        return
    if base.git("status", "--porcelain"):
        raise RuntimeError("Commit changes before running")
    now = dt.datetime.now().astimezone()
    eid = now.strftime("exp06_readout_%Y%m%d_%H%M%S")
    commit = base.git("rev-parse", "HEAD")
    out = base.ROOT / "runs" / eid
    out.mkdir(exist_ok=False)
    shutil.copyfile(PROTOCOL, out / "prediction.md")
    print(eid, commit, flush=True)
    report = dict(exp_id=eid, git_commit=commit, timestamp=now.isoformat(),
                  seeds=SEEDS, steps=base.STEPS, device=device.device_kind, jax=jax.__version__,
                  numpy=np.__version__, dtype="float32", matmul_precision=jax.config.jax_default_matmul_precision,
                  bootstrap_seed=671203, bootstrap_repeats=10000, status="failed")
    start = time.perf_counter()
    try:
        foods, noises = base.make_worlds(SEEDS, base.STEPS)
        np.savez_compressed(out / "inputs.npz", foods=foods, noises=noises)
        results, weights, probes = collect(jnp.asarray(foods), jnp.asarray(noises))
        np.savez_compressed(out / "traces.npz", **{f"{arm}_{k}": v for arm, res in results.items()
                                                  for k, v in res.items()})
        verify(results, foods, noises, weights, probes, report)
        summarize(results, out, report)
        print(report["differences"]["intake"])
        report["status"] = "ok"
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        seconds = round(time.perf_counter() - start, 4)
        ram = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
        vram = peak()
        report.update(duration_sec=seconds, peak_vram_mib=vram, peak_rss_mib=ram)
        (out / "summary.json").write_text(json.dumps(base.clean_json(report), indent=2, allow_nan=False) + "\n")
        with (base.ROOT / "runs/registry.csv").open("a", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerow([
                eid, now.isoformat(timespec="seconds"), commit[:7], "exp06_readout_jax", report["status"],
                base.format_seeds(SEEDS), "float32", report["matmul_precision"] == "highest", vram,
                seconds, f"host_peak_rss_mib={ram};summary=runs/{eid}/summary.json",
            ])
        print("JAX peak MiB", vram, "RSS MiB", ram, "time", seconds)


if __name__ == "__main__":
    main()
