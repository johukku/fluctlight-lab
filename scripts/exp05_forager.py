"""Run from scripts/run_jax.sh. Phase 1 local-policy forager minimal experiment."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from functools import partial
import json
import math
from pathlib import Path
import resource
import shutil
import subprocess
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.models import forager as f

ROOT = Path(__file__).resolve().parents[1]
GRID_SHAPE = (16, 16)
START_POS = (8, 8)
FOOD_PROB = 0.20
FOOD_AMOUNT = 3
N_ACTIONS = 5
STEPS = 96
SEEDS = tuple(range(10))
REPLICATION_SEEDS = tuple(range(10, 40))
INIT_ENERGY = 8.0
BODY_CAP = 10.0
TRACE_LIMIT = 5.001
FIXED_WEIGHT_ARMS = ("random", "blind", "reflex")
N_WEIGHTS = 6
SCALAR_KEYS = (
    "y", "x", "alive", "body", "reserve", "food_total", "action",
    "eaten", "spent", "reward", "baseline", "modulator",
    "trace_max", "delta_max", "clipped", "finite",
    "seen_here", "seen_adj", "accessible", "p_eat", "aligned", "probe",
)
OUT_KEYS = SCALAR_KEYS + ("weights",)
WEIGHT_COLS = tuple(f"w{i}" for i in range(N_WEIGHTS))
TRACE_COLUMNS = ("seed", "arm", "t") + SCALAR_KEYS + WEIGHT_COLS
NONNEG_KEYS = ("body", "reserve", "food_total", "eaten", "spent")


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def make_worlds(seeds: tuple[int, ...], steps: int) -> tuple[np.ndarray, np.ndarray]:
    foods, noises = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        food = ((rng.random(GRID_SHAPE) < FOOD_PROB) * FOOD_AMOUNT).astype(np.float32)
        food[START_POS] = 0.0
        noise = rng.gumbel(size=(steps, N_ACTIONS)).astype(np.float32)
        foods.append(food)
        noises.append(noise)
    return np.stack(foods, axis=0), np.stack(noises, axis=0)


@partial(jax.jit, static_argnums=(2,))
def rollout_batch(foods: jax.Array, noises: jax.Array, arm: str) -> dict[str, jax.Array]:
    return jax.vmap(lambda food, noise: f.rollout(food, noise, arm))(foods, noises)


def cell(val) -> int | float:
    if isinstance(val, (bool, np.bool_)):
        return int(val)
    if isinstance(val, np.integer):
        return int(val)
    return float(val)


def clean_json(obj):
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def summarize_metric(values: np.ndarray, *, as_int: bool = False) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return dict(
        mean=float(np.mean(arr)),
        sd=sd,
        values=[int(v) for v in values] if as_int else [float(v) for v in arr],
    )


def format_seeds(seeds: tuple[int, ...]) -> str:
    if seeds and list(seeds) == list(range(seeds[0], seeds[0] + len(seeds))):
        return f"{seeds[0]}-{seeds[-1]}(n={len(seeds)})"
    return f"{','.join(str(s) for s in seeds)}(n={len(seeds)})"


def evaluate_checks(
    results: dict[str, dict[str, np.ndarray]],
    init_weights: dict[str, np.ndarray],
    init_probes: dict[str, float],
    foods: np.ndarray,
    seeds: tuple[int, ...] = SEEDS,
    *,
    arms: tuple[str, ...] = f.ARMS,
    fixed_arms: tuple[str, ...] = FIXED_WEIGHT_ARMS,
) -> dict[str, dict]:
    n_seeds, n_steps = len(seeds), STEPS
    shape_bad = []
    for arm in arms:
        res = results[arm]
        if set(res.keys()) != set(OUT_KEYS):
            shape_bad.append(f"{arm}:keys")
            continue
        for k in SCALAR_KEYS:
            if res[k].shape != (n_seeds, n_steps):
                shape_bad.append(f"{arm}.{k}:{list(res[k].shape)}")
        if res["weights"].shape != (n_seeds, n_steps, N_WEIGHTS):
            shape_bad.append(f"{arm}.weights:{list(res['weights'].shape)}")
        if init_weights[arm].shape != (N_WEIGHTS,):
            shape_bad.append(f"{arm}.init_weights:{list(init_weights[arm].shape)}")
    if shape_bad:
        return {"shapes": dict(passed=False, mismatches=shape_bad)}

    arrays_finite = True
    preclip_finite = True
    finite_bad = []
    trace_ok = True
    max_trace = -math.inf
    nonneg_ok = True
    min_vals = {k: math.inf for k in NONNEG_KEYS}
    body_ok = True
    max_body = -math.inf
    cons_ok = True
    max_res = 0.0
    init_total = foods.astype(np.float64).sum(axis=(1, 2))[:, None] + INIT_ENERGY
    fixed_ok = True
    max_w_diff = 0.0
    resurrections = 0

    for arm in arms:
        res = results[arm]
        arm_arr_fin = (
            all(bool(np.isfinite(arr).all()) for arr in res.values())
            and bool(np.isfinite(init_weights[arm]).all())
            and math.isfinite(init_probes[arm])
        )
        arm_pre_fin = bool(np.all(res["finite"].astype(bool)))
        if not (arm_arr_fin and arm_pre_fin):
            finite_bad.append(arm)
        arrays_finite = arrays_finite and arm_arr_fin
        preclip_finite = preclip_finite and arm_pre_fin

        tm = res["trace_max"]
        trace_ok = trace_ok and bool(np.all(np.isfinite(tm) & (tm <= TRACE_LIMIT)))
        max_trace = float(np.maximum(max_trace, np.max(tm)))

        for k in NONNEG_KEYS:
            arr = res[k]
            nonneg_ok = nonneg_ok and bool(np.all(np.isfinite(arr) & (arr >= 0.0)))
            min_vals[k] = float(np.minimum(min_vals[k], np.min(arr)))

        body = res["body"]
        body_ok = body_ok and bool(np.all(np.isfinite(body) & (body <= BODY_CAP)))
        max_body = float(np.maximum(max_body, np.max(body)))

        lhs = (
            res["food_total"].astype(np.float64)
            + res["body"].astype(np.float64)
            + res["reserve"].astype(np.float64)
            + np.cumsum(res["spent"].astype(np.float64), axis=1)
        )
        diff = np.abs(lhs - init_total)
        cons_ok = cons_ok and bool(np.all(np.isfinite(diff) & (diff == 0.0)))
        max_res = float(np.maximum(max_res, np.max(diff)))

        alive = res["alive"].astype(bool)
        resurrections += int(np.sum((~alive[:, :-1]) & alive[:, 1:]))

    for arm in fixed_arms:
        if arm not in results:
            fixed_ok = False
            continue
        w = results[arm]["weights"]
        w0 = init_weights[arm]
        fixed_ok = fixed_ok and bool(np.isfinite(w).all() and np.all(w == w0))
        max_w_diff = float(np.maximum(max_w_diff, np.max(np.abs(w.astype(np.float64) - w0.astype(np.float64)))))

    return {
        "shapes": dict(passed=True, mismatches=[]),
        "finite": dict(
            passed=bool(arrays_finite and preclip_finite),
            all_arrays_finite=arrays_finite,
            all_preclip_finite=preclip_finite,
            failed_arms=finite_bad,
        ),
        "trace_bound": dict(passed=trace_ok, limit=TRACE_LIMIT, max_trace_max=max_trace),
        "nonnegative": dict(passed=nonneg_ok, min_values=min_vals),
        "body_cap": dict(passed=body_ok, limit=BODY_CAP, max_body=max_body),
        "conservation": dict(passed=cons_ok, max_abs_residual=max_res),
        "fixed_weights": dict(passed=fixed_ok, arms=list(fixed_arms), max_abs_diff=max_w_diff),
        "no_resurrection": dict(passed=resurrections == 0, resurrections=resurrections),
    }


def summarize_arms(
    results: dict[str, dict[str, np.ndarray]],
    init_probes: dict[str, float],
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, dict[str, dict]]:
    n_seeds = len(seeds)
    metrics = {}
    for arm in f.ARMS:
        res = results[arm]
        alive = res["alive"].astype(bool)
        alive_before = np.concatenate([np.ones((n_seeds, 1), dtype=bool), alive[:, :-1]], axis=1)
        alive_actions = alive_before.sum(axis=1)
        total_eaten = res["eaten"].astype(np.float64).sum(axis=1)
        final_alive = alive[:, -1].astype(np.int64)
        probe_init = np.full(n_seeds, init_probes[arm], dtype=np.float64)
        probe_final = res["probe"][:, -1].astype(np.float64)
        probe_delta = probe_final - probe_init
        max_trace_max = res["trace_max"].astype(np.float64).max(axis=1)
        max_delta_max = res["delta_max"].astype(np.float64).max(axis=1)
        total_clipped = res["clipped"].astype(np.int64).sum(axis=1)
        metrics[arm] = dict(
            alive_actions=summarize_metric(alive_actions, as_int=True),
            total_eaten=summarize_metric(total_eaten),
            final_alive=summarize_metric(final_alive, as_int=True),
            probe_init=summarize_metric(probe_init),
            probe_final=summarize_metric(probe_final),
            probe_delta=summarize_metric(probe_delta),
            max_trace_max=summarize_metric(max_trace_max),
            max_delta_max=summarize_metric(max_delta_max),
            total_clipped=summarize_metric(total_clipped, as_int=True),
        )
    return metrics


def save_trace(
    results: dict[str, dict[str, np.ndarray]],
    path: Path,
    seeds: tuple[int, ...] = SEEDS,
) -> None:
    with path.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(TRACE_COLUMNS)
        for arm in f.ARMS:
            res = results[arm]
            scalars = [res[k] for k in SCALAR_KEYS]
            weights = res["weights"]
            for s_idx, seed in enumerate(seeds):
                for t_idx in range(STEPS):
                    row = [seed, arm, t_idx + 1]
                    row.extend(cell(arr[s_idx, t_idx]) for arr in scalars)
                    row.extend(float(v) for v in weights[s_idx, t_idx])
                    writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    seeds = REPLICATION_SEEDS if args.replicate else SEEDS
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError("GPU backend required")

    def peak() -> float:
        return round(device.memory_stats()["peak_bytes_in_use"] / 2**20, 2)

    if args.dry_run:
        foods, noises = make_worlds(seeds[:1], steps=2)
        foods_j, noises_j = jnp.asarray(foods), jnp.asarray(noises)
        shapes = {}
        for arm in f.ARMS:
            res = jax.block_until_ready(rollout_batch(foods_j, noises_j, arm))
            shapes = {k: (tuple(v.shape), str(v.dtype)) for k, v in res.items()}
        print(
            f"dry-run: 1 seed x 2 steps x {len(f.ARMS)} arms (seed={seeds[0]}),",
            f"body={shapes['body']} weights={shapes['weights']} probe={shapes['probe']},",
            "JAX peak MiB:", peak(),
        )
        return

    if git("status", "--porcelain", "--", ".", ":(exclude)runs"):
        raise RuntimeError("Commit source and protocol before the full run.")
    now = dt.datetime.now().astimezone()
    prefix = "exp05_replication_" if args.replicate else "exp05_forager_"
    track = "exp05_replication_jax" if args.replicate else "exp05_forager_jax"
    pred_doc = (
        "docs/experiments/phase1-replication.md"
        if args.replicate
        else "docs/experiments/phase1-forager.md"
    )
    eid = now.strftime(f"{prefix}%Y%m%d_%H%M%S")
    commit = git("rev-parse", "HEAD")
    out = ROOT / "runs" / eid
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(ROOT / pred_doc, out / "prediction.md")
    print(eid, commit, flush=True)
    report = dict(
        exp_id=eid, git_commit=commit, device=device.device_kind, jax=jax.__version__,
        timestamp=now.isoformat(), seeds=list(seeds), arms=list(f.ARMS), steps=STEPS,
        dtype="float32", matmul_precision=jax.config.jax_default_matmul_precision,
        status="failed",
    )
    start = time.perf_counter()
    try:
        foods, noises = make_worlds(seeds, steps=STEPS)
        np.save(out / "food.npy", foods)
        foods_j, noises_j = jnp.asarray(foods), jnp.asarray(noises)
        results, init_weights, init_probes = {}, {}, {}
        for arm in f.ARMS:
            w0 = f.initial_weights(arm)
            init_weights[arm] = np.asarray(jax.device_get(w0), dtype=np.float32)
            init_probes[arm] = float(np.asarray(jax.device_get(f.probe(w0, arm))).item())
            results[arm] = jax.device_get(jax.block_until_ready(rollout_batch(foods_j, noises_j, arm)))

        checks = evaluate_checks(results, init_weights, init_probes, foods, seeds)
        report["checks"] = checks
        if checks["shapes"]["passed"]:
            save_trace(results, out / "trace.csv", seeds)
            report["metrics"] = summarize_arms(results, init_probes, seeds)
        for name, check in checks.items():
            print(name, check["passed"])
        if not all(c["passed"] for c in checks.values()):
            raise RuntimeError("Implementation check failed; see summary.json")
        report["status"] = "ok"
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        seconds = round(time.perf_counter() - start, 4)
        ram = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
        vram = peak()
        report.update(duration_sec=seconds, peak_vram_mib=vram, peak_rss_mib=ram)
        with (ROOT / "runs/registry.csv").open("a", newline="") as fp:
            csv.writer(fp).writerow([
                eid, now.isoformat(timespec="seconds"), commit[:7],
                track, report["status"], format_seeds(seeds),
                "float32", report["matmul_precision"] == "highest", vram,
                seconds, f"host_peak_rss_mib={ram};summary=runs/{eid}/summary.json",
            ])
        (out / "summary.json").write_text(
            json.dumps(clean_json(report), indent=2, allow_nan=False) + "\n"
        )
        print("JAX peak MiB:", vram, "Peak RSS MiB:", ram, "Time:", seconds)


if __name__ == "__main__":
    main()
