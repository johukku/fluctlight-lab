"""Phase 1: confirm update benefit and compare fixed gain vs own vs other feedback."""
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
from fluctlight.confirmation import compare_intake
from fluctlight.donors import assemble_donors
from fluctlight.forager_metrics import per_world
from fluctlight.forager_plot import plot_confirmation
from fluctlight.forager_reference import check_numpy
from fluctlight.models import forager as f

DEV = tuple(range(30000, 30256))
SEEDS = tuple(range(40000, 41024))
GAINS = (1., 1.25, 1.5, 2., 3., 4.)
ARMS = ("A", "B", "C", "D")
PROTOCOL = base.ROOT / "docs/experiments/phase1-feedback.md"


@partial(jax.jit, static_argnums=2)
def batch(foods, noise, arm, scale=1., signal=None):
    def run(grid, z, supplied):
        return f.rollout(grid, z, arm, reflex_scale=scale if arm == "reflex" else 1.,
                         forced_modulator=supplied)
    return jax.vmap(run)(foods, noise, signal)


@jax.jit
def donor_outputs(foods, noise):
    res = batch(foods, noise, "learn")
    return tuple(res[k] for k in ("action", "modulator", "reward", "finite"))


def generate(seeds, steps):
    return jax.device_get(donor_outputs(*base.make_worlds(seeds, steps)))


def tune(out):
    foods, noise = base.make_worlds(DEV, base.STEPS)
    scores = []
    for gain in GAINS:
        res = jax.device_get(batch(foods, noise, "reflex", gain))
        if not (res["finite"].all() and np.all(res["weights"] == np.asarray(f.initial_weights("reflex")) * gain)):
            raise RuntimeError("Invalid development reflex")
        scores.append(per_world(res)["intake"])
    means = np.mean(scores, axis=1)
    chosen = GAINS[int(np.argmax(means))]  # ordered gains, first wins ties
    with (out / "development.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", *(f"gain_{g:g}" for g in GAINS)])
        writer.writerows(zip(DEV, *scores, strict=True))
    lock = dict(gains=GAINS, means=means.tolist(), chosen=chosen, n=len(DEV))
    (out / "scale.json").write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def collect(foods, noise, scale, signal):
    results, weights, probes = {}, {}, {}
    for name in ARMS:
        arm = "reflex" if name in ("A", "B") else "learn"
        gain = scale if name == "B" else 1.
        w = f.initial_weights(arm) * gain
        weights[name], probes[name] = np.asarray(w), float(f.probe(w, arm))
        results[name] = jax.device_get(batch(foods, noise, arm, gain, signal if name == "D" else None))
    return results, weights, probes


def verify(results, foods, noises, weights, probes, signal, scale, report):
    checks = base.evaluate_checks(results, weights, probes, foods, SEEDS, arms=ARMS, fixed_arms=("A", "B"))
    report["checks"] = checks
    checks["fixed_no_clip"] = dict(passed=all(not np.any(results[a]["clipped"]) for a in ("A", "B")))
    recipient = results["D"]
    applied = np.where(recipient["action"] >= 0, signal, 0)
    checks["feedback"] = dict(passed=np.array_equal(recipient["modulator"], applied))
    if not all(item["passed"] for item in checks.values()):
        raise RuntimeError("Invariant check failed")
    errs = {}
    checks["numpy"] = dict(passed=False, max_errors=errs)
    for arm, res in results.items():
        peak = 0.
        for i, seed in enumerate(SEEDS):
            try:
                err = check_numpy(foods[i], noises[i], {k: v[i] for k, v in res.items()},
                                  arm in ("C", "D"), False, scale=scale if arm == "B" else 1.,
                                  forced=signal[i] if arm == "D" else None)
                peak = max(peak, err)
            except AssertionError as exc:
                raise RuntimeError(f"NumPy mismatch {seed=} {arm=}: {exc}") from exc
        errs[arm] = peak
    checks["numpy"]["passed"] = True


def summarize(results, sources, out, report):
    metrics = {arm: per_world(res) for arm, res in results.items()}
    intake = {arm: m["intake"] for arm, m in metrics.items()}
    diffs = report["comparisons"] = compare_intake(intake)
    columns = {"seed": SEEDS}
    arms = report["arms"] = {}
    for arm, m in metrics.items():
        res = results[arm]
        live = res["action"] != -1
        signal = res["modulator"][live].astype(float)
        arms[arm] = dict(mean=float(m["intake"].mean()), sd=float(m["intake"].std(ddof=1)),
                         ever_ate=int(m["ever_ate"].sum()), survived=int(m["survived"].sum()),
                         miss_rate=float(np.nanmean(m["miss_rate"])), clipped=int(res["clipped"].sum()),
                         mean_abs_signal=float(np.mean(np.abs(signal))), active_steps=int(live.sum()))
        for k, v in m.items():
            columns[f"{arm}_{k}"] = v
    switches = (np.diff(sources, axis=1) != 0) & (results["D"]["action"][:, 1:] >= 0)
    columns["D_switches"] = switches.sum(1)
    report["recipient_switches"] = dict(total=int(switches.sum()), any=int(switches.any(1).sum()),
                                         max=int(switches.sum(1).max()))
    for key in diffs:
        a, b = key.split("-")
        columns[key] = intake[a] - intake[b]
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))
    plot_confirmation(arms, diffs, out / "intake.png")


def experiment(out, report):
    report["development"] = lock = tune(out)
    print("Locked development result", lock, flush=True)
    scale = lock["chosen"]
    signal, sources, lengths = assemble_donors(len(SEEDS), base.STEPS, generate)
    report["donor_candidates"] = int((lengths > 0).sum())
    np.savez_compressed(out / "donors.npz", signal=signal, sources=sources, lengths=lengths)
    foods, noises = base.make_worlds(SEEDS, base.STEPS)
    np.savez_compressed(out / "inputs.npz", foods=foods, noises=noises)
    results, weights, probes = collect(foods, noises, scale, signal)
    np.savez_compressed(out / "traces.npz", **{f"{a}_{k}": v for a, res in results.items()
                                              for k, v in res.items()})
    verify(results, foods, noises, weights, probes, signal, scale, report)
    summarize(results, sources, out, report)
    print(report["comparisons"]["C-A"])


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
        signal, _, _ = assemble_donors(1, 2, generate)
        data, _, _ = collect(*base.make_worlds((99999,), 2), 2., signal)
        print("dry-run: 4 arms, weights", data["D"]["weights"].shape, "JAX peak MiB", peak())
        return
    if base.git("status", "--porcelain"):
        raise RuntimeError("Commit changes before running")
    now = dt.datetime.now().astimezone()
    eid = now.strftime("exp07_feedback_%Y%m%d_%H%M%S")
    commit = base.git("rev-parse", "HEAD")
    out = base.ROOT / "runs" / eid
    out.mkdir(exist_ok=False)
    shutil.copyfile(PROTOCOL, out / "prediction.md")
    print(eid, commit, flush=True)
    report = dict(exp_id=eid, git_commit=commit, timestamp=now.isoformat(),
                  seeds=SEEDS, steps=base.STEPS, device=device.device_kind, jax=jax.__version__,
                  numpy=np.__version__, dtype="float32", matmul_precision=jax.config.jax_default_matmul_precision,
                  bootstrap_seed=71137, bootstrap_repeats=20000, development_seeds=DEV,
                  god_experiment={name: name == "D" for name in ARMS},
                  donor_seed="1000000 + 1024*j + i", status="failed")
    start = time.perf_counter()
    try:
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
                eid, now.isoformat(timespec="seconds"), commit[:7], "exp07_feedback_jax", report["status"],
                base.format_seeds(SEEDS), "float32", report["matmul_precision"] == "highest", vram,
                seconds, f"host_peak_rss_mib={ram};summary=runs/{eid}/summary.json",
            ])
        print("JAX peak MiB", vram, "RSS MiB", ram, "time", seconds)


if __name__ == "__main__":
    main()
