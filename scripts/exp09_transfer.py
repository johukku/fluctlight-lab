"""Phase 1 experiment 09. Evaluate frozen 14-step snapshots in detached worlds."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import resource
import shutil
import time
import traceback

import jax
import numpy as np

import exp05_forager as base
from fluctlight.forager_reference import check_numpy
from fluctlight.models import forager as f
from fluctlight.transfer import project_weights, precision, compare
from fluctlight.transfer_plot import plot_transfer

SOURCE = base.ROOT / "docs/results/feedback"
PILOT = base.ROOT / "docs/results/transfer/pilot/summary.json"
PROTOCOL = base.ROOT / "docs/experiments/phase1-transfer.md"
DIGEST = "6794a71c1260ce12e5adefdc35af16386a1ee97c8b1d780c9545af7065c20245"
SEED_BASE = {"pilot": 9000000, "confirm": 9100000, "dry": 9200000}
ARMS = ("W", "V", "G")


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def snapshots():
    source = json.loads((SOURCE / "summary.json").read_text())
    require(source["exp_id"] == "exp07_feedback_20261213_232958"
            and source["git_commit"].startswith("4eccf7b")
            and source["seeds"] == list(range(40000, 41024)), "Unexpected source or order")
    path = SOURCE / "traces.npz"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST, "Snapshot hash mismatch")
    with np.load(path) as history:
        require(history["C_alive"][:, 13].all(), "Missing 14th step")
        require((history["C_eaten"][:, :14].sum(axis=1) == 0).sum() == 73, "Source intake")
        w = history["C_weights"][:, 13, :]
    require(w.shape == (1024, 6), "Snapshot shape")
    return w


def design(stage):
    if stage == "confirm":
        pilot = json.loads(PILOT.read_text())
        require(pilot["status"] == "ok" and pilot["stage"] == "pilot"
                and pilot["source_sha256"] == DIGEST, "Invalid pilot")
        k = pilot["precision"]["k"]
        require(k in (1, 2, 4, 8), "Invalid number of replicates")
        indices = np.arange(1024)
    elif stage == "pilot":
        indices, k = np.arange(0, 1024, 8), 8
    else:
        indices, k = np.arange(2), 1
    rows = np.repeat(indices, k)
    reps = np.tile(np.arange(k), len(indices))
    seeds = SEED_BASE[stage] + 8 * rows + reps
    require(len(np.unique(seeds)) == len(rows), "Duplicate evaluation seeds")
    return rows, reps, seeds, k


@jax.jit
def batch(foods, noise, weights):
    return jax.vmap(lambda grid, z, w: f.rollout(grid, z, "reflex", eval_weights=w))(
        foods, noise, weights)


def audit(name, res, foods, noise, weights, seeds):
    require(all(np.isfinite(x).all() for x in res.values()) and res["finite"].all(), "Nonfinite")
    require(np.all(res["weights"] == weights[:, None, :])
            and not res["clipped"].any() and not res["delta_max"].any(), "Weight changed")
    require(all((res[key] >= 0).all() for key in base.NONNEG_KEYS)
            and (res["body"] <= base.BODY_CAP).all()
            and (res["trace_max"] <= base.TRACE_LIMIT).all(), "Physical or trace bound")
    residual = (res["food_total"] + res["body"] + res["reserve"]
                + np.cumsum(res["spent"], axis=1) - foods.sum(axis=(1, 2))[:, None] - 8)
    require(np.all(residual == 0), "Energy imbalance")
    if name == "V":
        old = jax.device_get(base.rollout_batch(foods, noise, "reflex"))
        require(all(np.array_equal(res[key], old[key]) for key in old), "Initial reflex mismatch")
    max_err = 0.
    for i, seed in enumerate(seeds):
        try:
            err = check_numpy(foods[i], noise[i], {key: x[i] for key, x in res.items()},
                              False, False, eval_weights=weights[i])
        except AssertionError as exc:
            raise RuntimeError(f"{name}, evaluation seed {seed}: {exc}") from exc
        max_err = max(max_err, err)
    return dict(trajectories=len(seeds), numpy_max_error=max_err,
                energy_max_residual=float(np.max(np.abs(residual))), weights_fixed=True)


def experiment(out, report):
    stage = report["stage"]
    rows, reps, seeds, k = design(stage)
    n = len(rows) // k
    w = snapshots()[rows]
    gains, projected = project_weights(w)
    weights = dict(W=w, V=np.broadcast_to(np.asarray(f.initial_weights("reflex")), w.shape), G=projected)
    foods, noise = base.make_worlds(seeds, report["steps"])
    if stage != "dry":
        report.update(k=k, n_sources=n, n_maps=len(rows), source_seeds=(40000 + rows[::k]).tolist(),
                      min_gain=gains.min(), max_gain=gains.max())
        np.savez_compressed(out / "inputs.npz", source=40000 + rows, replicate=reps,
                            seed=seeds, foods=foods, noises=noise, gain=gains, **weights)
    results = {}
    for name in ARMS:
        res = jax.device_get(batch(foods, noise, weights[name]))
        results[name] = res
        report["checks"][name] = audit(name, res, foods, noise, weights[name], seeds)
    if stage == "dry":
        print("W,V,G shapes", foods.shape, noise.shape, results["W"]["weights"].shape)
        return

    np.savez_compressed(out / "traces.npz", **{f"{a}_{key}": value for a in ARMS
                                             for key, value in results[a].items()})
    intake = {}
    fields = dict(source=40000 + rows, replicate=reps, seed=seeds, gain=gains)
    for a, res in results.items():
        cumulative = np.cumsum(res["eaten"], axis=1, dtype=float)
        total = cumulative[:, -1]
        intake[a] = total.reshape(n, k)
        by_source = intake[a].mean(axis=1)
        fields[a] = total
        fields[a + "_alive"] = res["alive"][:, -1].astype(int)
        report["arms"][a] = dict(mean=by_source.mean(), sd=by_source.std(ddof=1),
                                 survivors=int(res["alive"][:, -1].sum()),
                                 never_ate=int((total == 0).sum()),
                                 cumulative_mean=cumulative.mean(axis=0).tolist())
    diffs = {"W-" + a: intake["W"] - intake[a] for a in ("V", "G")}
    fields.update({key: val.ravel() for key, val in diffs.items()})
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(zip(*fields.values(), strict=True))
    if stage == "pilot":
        report["precision"] = precision(diffs)
        print(report["precision"])
    else:
        report["pilot_id"] = json.loads(PILOT.read_text())["exp_id"]
        report["comparisons"] = compare(diffs)
        print(report["comparisons"])
        plot_transfer(diffs, report["comparisons"], out / "intake.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag, stage in (("--pilot", "pilot"), ("--confirm", "confirm"), ("--dry-run", "dry")):
        mode.add_argument(flag, dest="stage", action="store_const", const=stage)
    stage = parser.parse_args().stage
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")
    start = time.perf_counter()
    report = dict(stage=stage, steps=2 if stage == "dry" else base.STEPS,
                  checks={}, arms={}, device=device.device_kind, jax=jax.__version__,
                  numpy=np.__version__, dtype="float32", matmul_precision=jax.config.jax_default_matmul_precision,
                  source_sha256=DIGEST, seed_base=SEED_BASE[stage], god_experiment=False,
                  evaluation_only=True, bootstrap_seed=90917, bootstrap_repeats=20000, status="failed")

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"] / 2**20, 2)

    if stage == "dry":
        experiment(None, report)
        print("dry-run: JAX peak MiB", peak(), "seconds", round(time.perf_counter() - start, 3))
        return
    require(not base.git("status", "--porcelain"), "Commit changes before running")
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp09_{stage}_%Y%m%d_%H%M%S")
    commit = base.git("rev-parse", "HEAD")
    out = base.ROOT / "runs" / eid
    out.mkdir(exist_ok=False)
    report.update(exp_id=eid, git_commit=commit, timestamp=now.isoformat())
    print(eid, commit, flush=True)
    try:
        shutil.copyfile(PROTOCOL, out / "prediction.md")
        with (out / "prediction.md").open("a") as stream:
            stream.write(f"\n今回の実行区分　{stage}　{eid}　{commit}\n")
        experiment(out, report)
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
                eid, now.isoformat(timespec="seconds"), commit[:7], "exp09_transfer_jax", report["status"],
                f"{SEED_BASE[stage]}+8*i+j ({stage},K={report.get('k','?')})", "float32",
                report["matmul_precision"] == "highest", vram, seconds,
                f"host_peak_rss_mib={ram};summary=runs/{eid}/summary.json",
            ])
        print("JAX peak MiB", vram, "RSS MiB", ram, "time", seconds)


if __name__ == "__main__":
    main()
