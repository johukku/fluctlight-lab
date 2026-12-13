"""Run from scripts/run_jax.sh. Post-hoc single-world (seed 7) suffix diagnostic."""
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

from fluctlight.dynamics import phase1 as p
from fluctlight.models import forager as f

ROOT = Path(__file__).resolve().parents[1]
WORLD_SEED = 7
GRID_SHAPE = (16, 16)
START_POS = (8, 8)
FOOD_PROB = 0.20
FOOD_AMOUNT = 3
INIT_ENERGY = 8.0
N_ACTIONS = 5
STEPS = 96
BRANCH_STEP = 15
PREFIX_STEPS = 16
SUFFIX_BASE = 10000
N_SUFFIX = 128

CONDITIONS = (
    ("reflex_down", "reflex", 0, p.DOWN),
    ("reflex_eat", "reflex", 1, p.EAT),
    ("learn_down", "learn", -1, p.DOWN),
    ("learn_eat", "learn", 0, p.EAT),
)
CSV_COLUMNS = (
    "seed", "reflex_down", "reflex_eat", "learn_down", "learn_eat",
    "steps_reflex_down", "steps_reflex_eat", "steps_learn_down", "steps_learn_eat",
)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def make_seed7(steps: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(WORLD_SEED)
    food = ((rng.random(GRID_SHAPE) < FOOD_PROB) * FOOD_AMOUNT).astype(np.float32)
    food[START_POS] = 0.0
    noise = rng.gumbel(size=(steps, N_ACTIONS)).astype(np.float32)
    return food, noise


def make_suffixes() -> np.ndarray:
    tail = STEPS - PREFIX_STEPS
    return np.stack(
        [
            np.random.default_rng(SUFFIX_BASE + j).gumbel(size=(tail, N_ACTIONS)).astype(np.float32)
            for j in range(N_SUFFIX)
        ],
        axis=0,
    )


@partial(jax.jit, static_argnums=(2,))
def rollout_batch(food: jax.Array, noises: jax.Array, arm: str) -> dict[str, jax.Array]:
    return jax.vmap(lambda noise: f.rollout(food, noise, arm))(noises)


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


def summarize_diff(eat_vals: np.ndarray, down_vals: np.ndarray) -> dict:
    diff = np.asarray(eat_vals, dtype=np.float64) - np.asarray(down_vals, dtype=np.float64)
    return dict(
        mean=float(np.mean(diff)),
        sd=float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0,
        wins=int(np.sum(diff > 0.0)),
        ties=int(np.sum(diff == 0.0)),
        losses=int(np.sum(diff < 0.0)),
    )


def evaluate_checks(
    results: dict[str, dict[str, np.ndarray]],
    food: np.ndarray,
    base_prefix_actions: np.ndarray,
) -> dict[str, dict]:
    init_total = float(food.astype(np.float64).sum()) + INIT_ENERGY
    prefix_ok, choice_ok, state_ok, cons_ok, fin_ok = True, True, True, True, True
    max_res = 0.0
    for name, _, _, expected_act in CONDITIONS:
        res = results[name]
        prefix_ok = prefix_ok and bool(np.all(res["action"][:, :BRANCH_STEP] == base_prefix_actions[None, :]))
        choice_ok = choice_ok and bool(np.all(res["action"][:, BRANCH_STEP] == expected_act))
        state_ok = (
            state_ok
            and bool(np.all(~res["seen_here"][:, BRANCH_STEP].astype(bool)))
            and bool(np.all(~res["seen_adj"][:, BRANCH_STEP].astype(bool)))
            and bool(np.all(res["eaten"][:, BRANCH_STEP] == 0.0))
        )
        lhs = (
            res["food_total"].astype(np.float64)
            + res["body"].astype(np.float64)
            + res["reserve"].astype(np.float64)
            + np.cumsum(res["spent"].astype(np.float64), axis=1)
        )
        diff = np.abs(lhs - init_total)
        cons_ok = cons_ok and bool(np.all(np.isfinite(diff) & (diff == 0.0)))
        max_res = float(np.maximum(max_res, np.max(diff)))
        fin_ok = (
            fin_ok
            and all(bool(np.isfinite(arr).all()) for arr in res.values())
            and bool(np.all(res["finite"].astype(bool)))
        )
    return {
        "prefix_actions": dict(passed=prefix_ok),
        "branch_choice": dict(passed=choice_ok),
        "branch_empty_no_adj_zero_eaten": dict(passed=state_ok),
        "conservation": dict(passed=cons_ok, max_abs_residual=max_res),
        "finite": dict(passed=fin_ok),
    }


def save_suffix_csv(eaten: dict[str, np.ndarray], steps: dict[str, np.ndarray], path: Path) -> None:
    with path.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(CSV_COLUMNS)
        for j in range(N_SUFFIX):
            writer.writerow([
                SUFFIX_BASE + j,
                float(eaten["reflex_down"][j]), float(eaten["reflex_eat"][j]),
                float(eaten["learn_down"][j]), float(eaten["learn_eat"][j]),
                int(steps["reflex_down"][j]), int(steps["reflex_eat"][j]),
                int(steps["learn_down"][j]), int(steps["learn_eat"][j]),
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError("GPU backend required")

    def peak() -> float:
        return round(device.memory_stats()["peak_bytes_in_use"] / 2**20, 2)

    if args.dry_run:
        food, base_noise = make_seed7(steps=2)
        food_j, noise_j = jnp.asarray(food), jnp.asarray(base_noise[None])
        w_shapes = {}
        for arm in ("reflex", "learn"):
            res = jax.block_until_ready(rollout_batch(food_j, noise_j, arm))
            w_shapes[arm] = (tuple(res["weights"].shape), str(res["weights"].dtype))
        print(f"dry-run: world={WORLD_SEED}, 2 steps, weights={w_shapes}, JAX peak MiB:", peak())
        return

    if git("status", "--porcelain", "--", ".", ":(exclude)runs"):
        raise RuntimeError("Commit source and protocol before the full run.")
    now = dt.datetime.now().astimezone()
    eid = now.strftime("exp05_suffix_%Y%m%d_%H%M%S")
    commit = git("rev-parse", "HEAD")
    out = ROOT / "runs" / eid
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(ROOT / "docs/experiments/phase1-suffix.md", out / "prediction.md")
    print(eid, commit, flush=True)
    report = dict(
        exp_id=eid, git_commit=commit, device=device.device_kind, jax=jax.__version__,
        timestamp=now.isoformat(), diagnostic="post_hoc_single_world", n_worlds=1,
        world_seed=WORLD_SEED, suffix_seed_start=SUFFIX_BASE, n_suffix=N_SUFFIX, steps=STEPS,
        dtype="float32", matmul_precision=jax.config.jax_default_matmul_precision, status="failed",
    )
    start = time.perf_counter()
    try:
        food, base_noise = make_seed7(STEPS)
        food_j = jnp.asarray(food)
        base_learn = jax.device_get(
            jax.block_until_ready(rollout_batch(food_j, jnp.asarray(base_noise[None]), "learn"))
        )
        w3 = np.float32(base_learn["weights"][0, BRANCH_STEP - 1, 3])
        base_prefix_actions = np.asarray(base_learn["action"][0, :BRANCH_STEP])
        suffixes = make_suffixes()

        results = {}
        for name, arm, sign, _ in CONDITIONS:
            prefix = base_noise[:PREFIX_STEPS].copy()
            if sign > 0:
                prefix[BRANCH_STEP, p.EAT] += w3
            elif sign < 0:
                prefix[BRANCH_STEP, p.EAT] -= w3
            noises = np.concatenate(
                [np.broadcast_to(prefix, (N_SUFFIX, PREFIX_STEPS, N_ACTIONS)), suffixes], axis=1
            )
            results[name] = jax.device_get(
                jax.block_until_ready(rollout_batch(food_j, jnp.asarray(noises), arm))
            )

        checks = evaluate_checks(results, food, base_prefix_actions)
        eaten = {name: results[name]["eaten"].astype(np.float64).sum(axis=1) for name, *_ in CONDITIONS}
        steps = {name: (results[name]["action"] >= 0).sum(axis=1) for name, *_ in CONDITIONS}
        save_suffix_csv(eaten, steps, out / "suffix.csv")
        report.update(
            w3=float(w3),
            checks=checks,
            within_policy={
                arm: dict(
                    eaten_eat_minus_down=summarize_diff(eaten[f"{arm}_eat"], eaten[f"{arm}_down"]),
                    steps_eat_minus_down=summarize_diff(steps[f"{arm}_eat"], steps[f"{arm}_down"]),
                )
                for arm in ("reflex", "learn")
            },
        )
        for name, check in checks.items():
            print(name, check["passed"])
        if not all(c["passed"] for c in checks.values()):
            raise RuntimeError("Suffix diagnostic check failed; see summary.json")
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
                "exp05_suffix_jax", report["status"],
                f"world={WORLD_SEED};suffix={SUFFIX_BASE}-{SUFFIX_BASE + N_SUFFIX - 1}(n={N_SUFFIX})",
                "float32", report["matmul_precision"] == "highest", vram,
                seconds, f"host_peak_rss_mib={ram};summary=runs/{eid}/summary.json",
            ])
        (out / "summary.json").write_text(
            json.dumps(clean_json(report), indent=2, allow_nan=False) + "\n"
        )
        print("JAX peak MiB:", vram, "Peak RSS MiB:", ram, "Time:", seconds)


if __name__ == "__main__":
    main()
