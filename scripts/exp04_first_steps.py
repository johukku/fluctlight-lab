"""Run from scripts/run_jax.sh. Phase 1 single-world, single-agent physics check."""
import argparse
import csv
import datetime as dt
import json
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

ROOT = Path(__file__).resolve().parents[1]
GRID_SHAPE = (16, 16)
START_POS = (8, 8)
INITIAL_FOOD = {(8, 8): 1.0, (8, 10): 3.0, (5, 10): 2.0, (5, 7): 4.0}
ACTION_SEQ = [1, 1, 4, 0, 0, 0, 4, 3, 3, 3, 4] + [4] * 25
DELTAS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
EAT = 4
INIT_BODY, INIT_RESERVE, CAPACITY, METABOLISM, REFILL = 6.0, 2.0, 10.0, 0.5, 1.0
TRACE_COLUMNS = [
    "t", "action", "y", "x", "alive", "body", "reserve",
    "eaten", "spent", "local_food", "food_total",
]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def make_food_grid() -> np.ndarray:
    food = np.zeros(GRID_SHAPE, dtype=np.float32)
    for (y, x), amount in INITIAL_FOOD.items():
        food[y, x] = amount
    return food


def initial_world():
    food = jnp.asarray(make_food_grid(), dtype=jnp.float32)
    pos = jnp.array(START_POS, dtype=jnp.int32)
    return p.initial(food, pos)


@jax.jit
def rollout(w0, actions):
    def advance(state, action):
        next_state, eaten, spent = p.step(state, action)
        food3x3, _ = p.observe(next_state)
        local_food = jnp.reshape(food3x3, (3, 3))[1, 1]
        return next_state, (next_state, eaten, spent, local_food)

    _, (states, eaten, spent, step_local) = jax.lax.scan(advance, w0, actions)
    states = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), w0, states)
    init_food3x3, _ = p.observe(w0)
    init_local = jnp.reshape(init_food3x3, (3, 3))[1, 1]
    local_food = jnp.concatenate([init_local[None], step_local])
    return states, eaten, spent, local_food


def reference_rollout(init_food: np.ndarray, start_pos: tuple[int, int], actions: list[int]):
    food = init_food.astype(np.float32, copy=True)
    y, x = start_pos
    alive = True
    body, reserve = INIT_BODY, INIT_RESERVE
    rows = [dict(
        t=0, y=y, x=x, alive=alive, body=body, reserve=reserve,
        eaten=0.0, spent=0.0, local_food=float(food[y, x]), food=food.copy(),
    )]
    for t, act in enumerate(actions, start=1):
        eaten = spent = 0.0
        if alive:
            if act in DELTAS:
                dy, dx = DELTAS[act]
                ny, nx = y + dy, x + dx
                if 0 <= ny < GRID_SHAPE[0] and 0 <= nx < GRID_SHAPE[1]:
                    y, x = ny, nx
            elif act == EAT:
                eaten = float(food[y, x])
                food[y, x] = 0.0
                to_body = min(eaten, max(CAPACITY - body, 0.0))
                body += to_body
                reserve += eaten - to_body
            else:
                raise ValueError(f"Unknown action: {act}")
            spent = min(body + reserve, METABOLISM)
            if body + reserve <= METABOLISM:
                body = reserve = 0.0
                alive = False
            else:
                after = body - spent
                refill = min(reserve, max(REFILL - after, 0.0))
                body = after + refill
                reserve -= refill
        rows.append(dict(
            t=t, y=y, x=x, alive=alive, body=body, reserve=reserve,
            eaten=eaten, spent=spent, local_food=float(food[y, x]), food=food.copy(),
        ))
    return rows


def evaluate_and_save(states, eaten, spent, local_food, out: Path):
    n_steps = len(ACTION_SEQ)
    n_states = n_steps + 1
    ref = reference_rollout(make_food_grid(), START_POS, ACTION_SEQ)

    shapes_ok = (
        states.pos.shape == (n_states, 1, 2)
        and states.pos.dtype == np.int32
        and states.uid.shape == (n_states, 1)
        and states.alive.shape == (n_states, 1)
        and states.body.shape == (n_states, 1)
        and states.reserve.shape == (n_states, 1)
        and states.food.shape == (n_states, *GRID_SHAPE)
        and eaten.shape == (n_steps,)
        and spent.shape == (n_steps,)
        and local_food.shape == (n_states,)
    )

    pos = states.pos[:, 0, :]
    alive_arr = states.alive[:, 0].astype(bool)
    body = states.body[:, 0]
    reserve = states.reserve[:, 0]
    food_total = states.food.sum(axis=(1, 2))

    pos_bad, fov_bad, intake_bad, bal_bad, map_bad, death_bad = [], [], [], [], [], []
    trace = []
    for t, r in enumerate(ref):
        y, x = int(pos[t, 0]), int(pos[t, 1])
        is_alive = bool(alive_arr[t])
        b, s = float(body[t]), float(reserve[t])
        e = float(eaten[t - 1]) if t else 0.0
        sp = float(spent[t - 1]) if t else 0.0
        lf = float(local_food[t])
        ft = float(food_total[t])

        if (y, x) != (r["y"], r["x"]):
            pos_bad.append(t)
        if r["alive"] and (not np.isfinite(lf) or lf != r["local_food"]):
            fov_bad.append(t)
        if t and e != r["eaten"]:
            intake_bad.append(t)
        if b != r["body"] or s != r["reserve"] or (t and sp != r["spent"]):
            bal_bad.append(t)
        if not np.array_equal(states.food[t], r["food"]):
            map_bad.append(t)
        if is_alive != r["alive"]:
            death_bad.append(t)

        trace.append(dict(
            t=t, action=ACTION_SEQ[t - 1] if t else "", y=y, x=x,
            alive=int(is_alive), body=b, reserve=s, eaten=e, spent=sp,
            local_food=lf, food_total=ft,
        ))

    with (out / "trace.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRACE_COLUMNS)
        writer.writeheader()
        writer.writerows(trace)

    moves = int(np.any(np.diff(pos, axis=0) != 0, axis=1).sum())
    meal_steps = [t for t in range(1, n_steps + 1) if float(eaten[t - 1]) > 0.0]
    meal_amounts = [float(eaten[t - 1]) for t in meal_steps]
    dead_steps = [t for t in range(n_states) if not bool(alive_arr[t])]
    death_step = dead_steps[0] if dead_steps else None

    energy = body.astype(np.float64) + reserve.astype(np.float64)
    ft64 = states.food.astype(np.float64).sum(axis=(1, 2))
    e64 = eaten.astype(np.float64)
    sp64 = spent.astype(np.float64)
    stock = energy + ft64
    residuals = [
        np.diff(stock) + sp64,
        np.diff(energy) - e64 + sp64,
        np.diff(ft64) + e64,
    ]
    max_residual = max(float(np.abs(a).max()) for a in residuals)
    agent_budget_res = float(abs((energy[0] + e64.sum() - sp64.sum()) - energy[-1]))
    food_budget_res = float(abs((ft64[0] - e64.sum()) - ft64[-1]))
    world_budget_res = float(abs((stock[0] - sp64.sum()) - stock[-1]))
    finite_nonneg = (
        all(bool(np.isfinite(a).all() and (a >= 0).all())
            for a in (states.body, states.reserve, states.food, eaten, spent))
        and bool(np.isfinite(local_food[alive_arr]).all() and (local_food[alive_arr] >= 0).all())
    )

    checks = {
        "shapes": dict(
            passed=bool(shapes_ok),
            pos=list(states.pos.shape), uid=list(states.uid.shape),
            alive=list(states.alive.shape), body=list(states.body.shape),
            reserve=list(states.reserve.shape), food=list(states.food.shape),
            eaten=list(eaten.shape), spent=list(spent.shape),
            local_food=list(local_food.shape),
        ),
        "position": dict(passed=bool(not pos_bad and moves == 8), moves=moves, mismatches=pos_bad),
        "local_food": dict(passed=bool(not fov_bad), mismatches=fov_bad),
        "intake": dict(
            passed=bool(not intake_bad and meal_steps == [3, 7, 11] and meal_amounts == [3.0, 2.0, 4.0]),
            meal_steps=meal_steps, meal_amounts=meal_amounts,
            total_eaten=float(e64.sum()), mismatches=intake_bad,
        ),
        "balances": dict(passed=bool(not bal_bad), total_spent=float(sp64.sum()), mismatches=bal_bad),
        "food_map": dict(passed=bool(not map_bad and float(ft64[-1]) == 1.0),
                         final_food_total=float(ft64[-1]), mismatches=map_bad),
        "death": dict(
            passed=bool(not death_bad and death_step == 34 and dead_steps == [34, 35, 36]),
            death_step=death_step, dead_steps=dead_steps, mismatches=death_bad,
        ),
        "conservation": dict(
            passed=bool(
                finite_nonneg and max_residual == 0.0
                and agent_budget_res == 0.0 and food_budget_res == 0.0 and world_budget_res == 0.0
            ),
            finite_nonneg=finite_nonneg, max_abs_residual=max_residual,
            agent_budget_residual=agent_budget_res,
            food_budget_residual=food_budget_res,
            world_budget_residual=world_budget_res,
        ),
    }
    metrics = dict(
        steps=n_steps,
        moves=moves,
        meal_steps=meal_steps,
        meal_amounts=meal_amounts,
        death_step=death_step,
        initial_body=float(body[0]),
        initial_reserve=float(reserve[0]),
        initial_food_total=float(ft64[0]),
        total_eaten=float(e64.sum()),
        total_spent=float(sp64.sum()),
        final_pos=[int(pos[-1, 0]), int(pos[-1, 1])],
        final_alive=bool(alive_arr[-1]),
        final_body=float(body[-1]),
        final_reserve=float(reserve[-1]),
        final_food_total=float(ft64[-1]),
        max_abs_residual=max_residual,
    )
    return metrics, checks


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

    actions = jnp.array(ACTION_SEQ, dtype=jnp.int32)
    if args.dry_run:
        states, _, _, _ = jax.block_until_ready(rollout(initial_world(), actions[:2]))
        print("2 steps + initial, shape:", states.pos.shape, states.body.shape,
              states.body.dtype, "JAX peak MiB:", peak())
        return

    if git("status", "--porcelain", "--", ".", ":(exclude)runs"):
        raise RuntimeError("Commit source and protocol before the full run.")
    now = dt.datetime.now().astimezone()
    eid = now.strftime("exp04_first_steps_%Y%m%d_%H%M%S")
    commit = git("rev-parse", "HEAD")
    out = ROOT / "runs" / eid
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(ROOT / "docs/experiments/phase1-first-steps.md", out / "prediction.md")
    print(eid, commit, flush=True)
    report = dict(
        exp_id=eid, git_commit=commit, device=device.device_kind, jax=jax.__version__,
        timestamp=now.isoformat(), seed=None, dtype="float32",
        matmul_precision=jax.config.jax_default_matmul_precision, status="failed",
    )
    start = time.perf_counter()
    try:
        states, eaten, spent, local_food = jax.device_get(rollout(initial_world(), actions))
        metrics, checks = evaluate_and_save(states, eaten, spent, local_food, out)
        report["metrics"] = metrics
        report["checks"] = checks
        for name, check in checks.items():
            print(name, check["passed"])
        if not all(c["passed"] for c in checks.values()):
            raise RuntimeError("Physics check failed; see summary.json")
        report["status"] = "ok"
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        seconds = round(time.perf_counter() - start, 4)
        ram = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
        report.update(duration_sec=seconds, peak_vram_mib=peak(), peak_rss_mib=ram)
        with (ROOT / "runs/registry.csv").open("a", newline="") as f:
            csv.writer(f).writerow([
                eid, now.isoformat(timespec="seconds"), commit[:7],
                "exp04_first_steps_jax", report["status"], "none",
                "float32", report["matmul_precision"] == "highest", peak(),
                seconds, f"host_peak_rss_mib={ram};summary=runs/{eid}/summary.json",
            ])
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("JAX peak MiB:", peak(), "Peak RSS MiB:", ram, "Time:", seconds)


if __name__ == "__main__":
    main()
