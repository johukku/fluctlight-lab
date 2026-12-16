"""Phase 1 experiment 10. Compare shared (S), half-LR shared (H), and split (D) approach weights."""
from __future__ import annotations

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
import numpy as np

import exp05_forager as base
from fluctlight.models import forager as f
from fluctlight.models import sharing as s_mod
from fluctlight.sharing import (
    BOOT_RESAMPLES,
    BOOT_SEED,
    SEED_BASES,
    check_unique_inputs,
    choose_confirm_n,
    compare,
    make_seed_pairs,
    summarize_rollout,
    summarize_vector,
)
from fluctlight.sharing_plot import plot_secondary, plot_sharing
from fluctlight.sharing_reference import check_numpy_sharing

PILOT_SUMMARY = base.ROOT / "docs/results/sharing/pilot/summary.json"
PROTOCOL = base.ROOT / "docs/experiments/phase1-sharing.md"
ARMS = s_mod.TRAIN_ARMS
PILOT_N = 128
DRY_N = 2
SNAPSHOT_STEP = 14
_EVAL_ORIG_KEYS = tuple(k for k in base.SCALAR_KEYS if k != "trace_max")


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise RuntimeError(reason)


@partial(jax.jit, static_argnums=2)
def train_batch(foods, noises, arm: str):
    return jax.vmap(lambda grid, z: s_mod.rollout(grid, z, arm))(foods, noises)


@jax.jit
def eval_batch(foods, noises, weights):
    return jax.vmap(lambda grid, z, w: s_mod.rollout(grid, z, "eval", eval_weights=w))(
        foods, noises, weights
    )


@jax.jit
def eval_orig_batch(foods, noises, weights6):
    return jax.vmap(lambda grid, z, w: f.rollout(grid, z, "reflex", eval_weights=w))(
        foods, noises, weights6
    )


def design(stage: str) -> tuple[int, dict | None, dict | None]:
    if stage == "pilot":
        return PILOT_N, None, None
    if stage == "dry":
        return DRY_N, None, None
    pilot = json.loads(PILOT_SUMMARY.read_text())
    require(
        pilot.get("status") == "ok"
        and pilot.get("stage") == "pilot"
        and pilot.get("n_pairs") == PILOT_N,
        "Invalid pilot summary",
    )
    comps = pilot["comparisons"]
    sd_ds = float(comps["D-S"]["sd"])
    sd_dh = float(comps["D-H"]["sd"])
    sizing = choose_confirm_n(sd_ds, sd_dh)
    if "sample_size" in pilot:
        require(
            pilot["sample_size"]["confirm_n"] == sizing["confirm_n"],
            "Pilot sample_size confirm_n mismatch",
        )
    n_pairs = sizing["confirm_n"]
    require(256 <= n_pairs <= 2048 and n_pairs % 64 == 0, "Invalid confirm pair count")
    pilot_meta = {
        "pilot_id": pilot["exp_id"],
        "pilot_commit": pilot["git_commit"],
    }
    return n_pairs, sizing, pilot_meta


def audit_batch(
    phase: str,
    arm: str,
    res: dict[str, np.ndarray],
    foods: np.ndarray,
    noises: np.ndarray,
    seeds: np.ndarray,
    *,
    eval_weights: np.ndarray | None = None,
) -> dict:
    require(
        all(np.isfinite(x).all() for x in res.values()) and bool(np.all(res["finite"])),
        f"{phase}/{arm}: Nonfinite value",
    )
    require(
        all((res[key] >= 0).all() for key in base.NONNEG_KEYS)
        and bool((res["body"] <= base.BODY_CAP).all())
        and bool((res["trace_max"] <= base.TRACE_LIMIT).all()),
        f"{phase}/{arm}: Physical or trace bound violated",
    )
    alive = np.asarray(res["alive"], dtype=bool)
    if alive.shape[1] > 1:
        require(
            not bool(np.any((~alive[:, :-1]) & alive[:, 1:])),
            f"{phase}/{arm}: Resurrection detected",
        )
    residual = (
        res["food_total"].astype(np.float64)
        + res["body"].astype(np.float64)
        + res["reserve"].astype(np.float64)
        + np.cumsum(res["spent"].astype(np.float64), axis=1)
        - foods.astype(np.float64).sum(axis=(1, 2))[:, None]
        - base.INIT_ENERGY
    )
    require(bool(np.all(residual == 0.0)), f"{phase}/{arm}: Energy imbalance")

    if arm in ("S", "H"):
        require(
            bool(np.array_equal(res["weights"][:, :, 0], res["weights"][:, :, 6])),
            f"{phase}/{arm}: Shared approach weights diverged",
        )
    if eval_weights is not None:
        require(
            bool(np.all(res["weights"] == eval_weights[:, None, :]))
            and not bool(res["clipped"].any())
            and not bool(res["delta_max"].any()),
            f"{phase}/{arm}: Evaluation weights changed",
        )

    check_arm = "eval" if eval_weights is not None else arm
    max_err = 0.0
    for i, seed in enumerate(seeds):
        traj = {key: val[i] for key, val in res.items()}
        try:
            err = check_numpy_sharing(
                foods[i],
                noises[i],
                traj,
                check_arm,
                eval_weights=None if eval_weights is None else eval_weights[i],
            )
        except AssertionError as exc:
            raise RuntimeError(f"{phase}/{arm}, seed {int(seed)}: {exc}") from exc
        if err > max_err:
            max_err = err

    return {
        "trajectories": int(len(seeds)),
        "numpy_max_error": float(max_err),
        "energy_max_residual": float(np.max(np.abs(residual))),
        "weights_fixed": eval_weights is not None,
    }


def check_regressions(
    train_results: dict[str, dict[str, np.ndarray]],
    eval_results: dict[str, dict[str, np.ndarray]],
    snapshots: dict[str, np.ndarray],
    train_foods: np.ndarray,
    train_noises: np.ndarray,
    eval_foods: np.ndarray,
    eval_noises: np.ndarray,
) -> dict:
    # 1. S training rollout must reproduce original forager arm "learn" (exp07 C) bit-for-bit.
    old_c = jax.device_get(base.rollout_batch(train_foods, train_noises, "learn"))
    res_s = train_results["S"]
    for key in base.SCALAR_KEYS:
        require(np.array_equal(res_s[key], old_c[key]), f"S training mismatch vs C on {key}")
    require(
        np.array_equal(res_s["weights"][:, :, :6], old_c["weights"]),
        "S training weights[:6] mismatch vs C",
    )
    require(
        np.array_equal(res_s["weights"][:, :, 6], res_s["weights"][:, :, 0]),
        "S training wB != wA",
    )

    # 2. S evaluation clone must reproduce original forager frozen-weight reflex rollout.
    old_eval_s = jax.device_get(eval_orig_batch(eval_foods, eval_noises, snapshots["S"][:, :6]))
    ev_s = eval_results["S"]
    for key in _EVAL_ORIG_KEYS:
        require(np.array_equal(ev_s[key], old_eval_s[key]), f"S eval mismatch vs orig on {key}")
    require(
        np.array_equal(ev_s["weights"][:, :, :6], old_eval_s["weights"]),
        "S eval weights[:6] mismatch vs orig",
    )

    # 3. Initial step (t=0) behavior and physiology must match identically across S, H, D.
    init_keys = (
        "action", "p_eat", "eaten", "spent", "body", "reserve",
        "y", "x", "alive", "reward", "baseline", "modulator",
    )
    for arm in ("H", "D"):
        for key in init_keys:
            require(
                np.array_equal(train_results[arm][key][:, 0], res_s[key][:, 0]),
                f"Initial t=0 mismatch between {arm} and S on {key}",
            )

    return {
        "train_S_matches_orig_C": True,
        "eval_S_matches_orig_fixed": True,
        "initial_step_identical_SHD": True,
    }


def experiment(out, report: dict) -> None:
    stage = report["stage"]
    steps = report["steps"]
    n_pairs, confirm_sizing, pilot_meta = design(stage)
    train_seeds, eval_seeds = make_seed_pairs(stage, n_pairs)
    train_foods, train_noises = base.make_worlds(tuple(int(s) for s in train_seeds), steps)
    eval_foods, eval_noises = base.make_worlds(tuple(int(s) for s in eval_seeds), steps)

    report["checks"]["inputs"] = check_unique_inputs(
        train_seeds, eval_seeds, train_foods, train_noises, eval_foods, eval_noises
    )
    report["n_pairs"] = int(n_pairs)
    if pilot_meta is not None:
        report.update(pilot_meta)
    if confirm_sizing is not None:
        report["sample_size"] = confirm_sizing

    snapshot_idx = min(SNAPSHOT_STEP, steps) - 1
    train_results = {}
    snapshots = {}
    for arm in ARMS:
        res = jax.device_get(train_batch(train_foods, train_noises, arm))
        require(bool(res["alive"][:, snapshot_idx].all()), f"train/{arm}: death before snapshot")
        train_results[arm] = res
        snapshots[arm] = np.array(res["weights"][:, snapshot_idx, :], dtype=np.float32, copy=True)

    eval_results = {}
    for arm in ARMS:
        eval_results[arm] = jax.device_get(eval_batch(eval_foods, eval_noises, snapshots[arm]))

    report["checks"]["regression"] = check_regressions(
        train_results, eval_results, snapshots, train_foods, train_noises, eval_foods, eval_noises
    )
    report["checks"]["train"] = {}
    report["checks"]["eval"] = {}
    for arm in ARMS:
        report["checks"]["train"][arm] = audit_batch(
            "train", arm, train_results[arm], train_foods, train_noises, train_seeds
        )
        report["checks"]["eval"][arm] = audit_batch(
            "eval",
            arm,
            eval_results[arm],
            eval_foods,
            eval_noises,
            eval_seeds,
            eval_weights=snapshots[arm],
        )

    if stage == "dry":
        print(
            "dry-run shapes:",
            f"foods={train_foods.shape}",
            f"noises={train_noises.shape}",
            f"train_weights={train_results['D']['weights'].shape}",
            f"eval_weights={eval_results['D']['weights'].shape}",
        )
        return

    np.savez_compressed(
        out / "inputs.npz",
        pair_index=np.arange(n_pairs, dtype=np.int64),
        train_seed=train_seeds,
        eval_seed=eval_seeds,
        train_foods=train_foods,
        train_noises=train_noises,
        eval_foods=eval_foods,
        eval_noises=eval_noises,
        snapshot_S=snapshots["S"],
        snapshot_H=snapshots["H"],
        snapshot_D=snapshots["D"],
    )
    trace_payload = {}
    for arm in ARMS:
        for key, val in train_results[arm].items():
            trace_payload[f"train_{arm}_{key}"] = val
        for key, val in eval_results[arm].items():
            trace_payload[f"eval_{arm}_{key}"] = val
    np.savez_compressed(out / "traces.npz", **trace_payload)

    train_pw = {}
    eval_pw = {}
    w14_info = {}
    probes_info = {}
    for arm in ARMS:
        t_pair, t_sum = summarize_rollout(train_results[arm], snapshot_steps=SNAPSHOT_STEP)
        e_pair, e_sum = summarize_rollout(eval_results[arm])
        train_pw[arm] = t_pair
        eval_pw[arm] = e_pair

        w14 = snapshots[arm]
        wa = w14[:, 0].astype(np.float64)
        wb = w14[:, 6].astype(np.float64)
        wdiff = wa - wb
        w14_info[arm] = {"wA": wa, "wB": wb, "diff": wdiff}

        pr = jax.device_get(s_mod.probe_probs(w14))
        pr_f64 = {k: np.asarray(v, dtype=np.float64) for k, v in pr.items()}
        probes_info[arm] = pr_f64

        report["arms"][arm] = {
            "eval": e_sum,
            "train": t_sum,
            "w14": {
                "wA": summarize_vector(wa),
                "wB": summarize_vector(wb),
                "diff": summarize_vector(wdiff),
            },
            "probes": {k: summarize_vector(v) for k, v in pr_f64.items()},
        }

    diffs = {
        "D-S": eval_pw["D"]["intake"] - eval_pw["S"]["intake"],
        "D-H": eval_pw["D"]["intake"] - eval_pw["H"]["intake"],
    }
    report["comparisons"] = compare(diffs)
    if stage == "pilot":
        report["sample_size"] = choose_confirm_n(
            report["comparisons"]["D-S"]["sd"],
            report["comparisons"]["D-H"]["sd"],
        )

    fields = {
        "pair": np.arange(n_pairs, dtype=np.int64),
        "train_seed": train_seeds,
        "eval_seed": eval_seeds,
        "eval_S": eval_pw["S"]["intake"],
        "eval_H": eval_pw["H"]["intake"],
        "eval_D": eval_pw["D"]["intake"],
        "D-S": diffs["D-S"],
        "D-H": diffs["D-H"],
    }
    for arm in ARMS:
        tp = train_pw[arm]
        ep = eval_pw[arm]
        wi = w14_info[arm]
        pi = probes_info[arm]
        fields[f"train_{arm}_intake"] = tp["intake"]
        fields[f"train_{arm}_died"] = tp["died"]
        fields[f"train_{arm}_never_ate"] = tp["never_ate"]
        fields[f"train_{arm}_misses"] = tp["misses"]
        fields[f"train_{arm}_empty_steps"] = tp["empty_steps"]
        fields[f"train_{arm}_miss_rate"] = tp["miss_rate"]
        fields[f"train_{arm}_clipped_14"] = tp["clipped_14"]
        fields[f"train_{arm}_clipped_total"] = tp["clipped_total"]
        fields[f"train_{arm}_both_ctx_14"] = tp["both_contexts_14"]
        fields[f"train_{arm}_both_ctx_total"] = tp["both_contexts"]
        fields[f"w14_{arm}_wA"] = wi["wA"]
        fields[f"w14_{arm}_wB"] = wi["wB"]
        fields[f"w14_{arm}_diff"] = wi["diff"]
        fields[f"probe_{arm}_empty_approach"] = pi["empty_approach"]
        fields[f"probe_{arm}_empty_eat"] = pi["empty_eat"]
        fields[f"probe_{arm}_occupied_approach"] = pi["occupied_approach"]
        fields[f"probe_{arm}_occupied_eat"] = pi["occupied_eat"]
        fields[f"eval_{arm}_died"] = ep["died"]
        fields[f"eval_{arm}_never_ate"] = ep["never_ate"]
        fields[f"eval_{arm}_misses"] = ep["misses"]
        fields[f"eval_{arm}_empty_steps"] = ep["empty_steps"]
        fields[f"eval_{arm}_miss_rate"] = ep["miss_rate"]
        fields[f"eval_{arm}_both_ctx"] = ep["both_contexts"]

    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(zip(*fields.values(), strict=True))

    plot_sharing(report["comparisons"], stage, n_pairs, out / "intake.png")
    plot_secondary(report["arms"], stage, n_pairs, out / "weights_probes.png")
    print("comparisons:", report["comparisons"])
    if stage == "pilot":
        print("sample_size:", report["sample_size"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", choices=("pilot", "confirm"))
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    stage = "dry" if args.dry_run else args.stage

    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")

    start = time.perf_counter()
    train_base, eval_base = SEED_BASES[stage]
    report = {
        "stage": stage,
        "steps": 2 if stage == "dry" else base.STEPS,
        "snapshot_step": min(SNAPSHOT_STEP, 2 if stage == "dry" else base.STEPS),
        "train_seed_base": int(train_base),
        "eval_seed_base": int(eval_base),
        "checks": {},
        "arms": {},
        "device": device.device_kind,
        "jax": jax.__version__,
        "numpy": np.__version__,
        "dtype": "float32",
        "matmul_precision": jax.config.jax_default_matmul_precision,
        "tf32_disabled": jax.config.jax_default_matmul_precision == "highest",
        "god_experiment": False,
        "evaluation_clone_frozen": True,
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_repeats": BOOT_RESAMPLES,
        "status": "failed",
    }

    def peak() -> float:
        return round(device.memory_stats()["peak_bytes_in_use"] / 2**20, 2)

    if stage == "dry":
        experiment(None, report)
        print("dry-run: JAX peak MiB", peak(), "seconds", round(time.perf_counter() - start, 3))
        return

    require(
        not base.git("status", "--porcelain", "--", ".", ":(exclude)runs"),
        "Commit changes before running",
    )
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp10_{stage}_%Y%m%d_%H%M%S")
    commit = base.git("rev-parse", "HEAD")
    out = base.ROOT / "runs" / eid
    out.mkdir(parents=True, exist_ok=False)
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
        (out / "summary.json").write_text(
            json.dumps(base.clean_json(report), indent=2, allow_nan=False) + "\n"
        )
        n_str = report.get("n_pairs", "?")
        seed_desc = f"train={train_base}+i;eval={eval_base}+i ({stage};N={n_str})"
        with (base.ROOT / "runs/registry.csv").open("a", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerow([
                eid,
                now.isoformat(timespec="seconds"),
                commit[:7],
                "exp10_sharing_jax",
                report["status"],
                seed_desc,
                "float32",
                report["matmul_precision"] == "highest",
                vram,
                seconds,
                f"host_peak_rss_mib={ram};summary=runs/{eid}/summary.json",
            ])
        print("JAX peak MiB", vram, "RSS MiB", ram, "time", seconds)


if __name__ == "__main__":
    main()
