"""Phase 1 experiment 11: effect of initial reflex gain on lifetime learning benefit."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from functools import partial
import json
from pathlib import Path
import resource
import shutil
import time
import traceback

import jax
import numpy as np

import exp05_forager as base
from fluctlight.gain import (
    BOOT_RESAMPLES,
    BOOT_SEED,
    CHECKPOINT_STEPS,
    CONDITION_SPECS,
    DRY_N,
    GAIN_LABELS,
    GAIN_WEIGHT_CLIP,
    GAINS,
    PILOT_N,
    SEED_BASES,
    SNAPSHOT_STEP,
    check_unique_inputs,
    choose_confirm_n,
    compare,
    init_weights_for_gain,
    make_seeds,
    probe_fixed_observations,
    summarize_condition,
    summarize_cumulative_diffs,
)
from fluctlight.gain_plot import plot_gain_comparison, plot_gain_mechanics
from fluctlight.gain_reference import check_numpy_gain_batch
from fluctlight.models import forager as f

DEFAULT_PILOT_SUMMARY = base.ROOT / "docs/results/gain/pilot/summary.json"
PROTOCOL = base.ROOT / "docs/experiments/phase1-gain.md"
CHUNK_SIZE = 256


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise RuntimeError(reason)


def _validate_exp_id(exp_id: str) -> str:
    if not exp_id or "/" in exp_id or "\\" in exp_id or exp_id in (".", "..") or ".." in exp_id:
        raise ValueError(f"Invalid --exp-id: {exp_id!r}")
    return exp_id


@partial(jax.jit, static_argnums=(2, 3, 4))
def _rollout_gain_chunk(
    foods: jax.Array,
    noises: jax.Array,
    gain: float,
    learn: bool,
    weight_clip: float,
) -> dict[str, jax.Array]:
    return jax.vmap(
        lambda grid, z: f.rollout_gain(
            grid, z, gain=gain, learn=learn, weight_clip=weight_clip, log_raw_weights=True
        )
    )(foods, noises)


@partial(jax.jit, static_argnums=(2, 3))
def _rollout_orig_chunk(
    foods: jax.Array,
    noises: jax.Array,
    arm: str,
    reflex_scale: float,
) -> dict[str, jax.Array]:
    return jax.vmap(
        lambda grid, z: f.rollout(grid, z, arm, reflex_scale=reflex_scale)
    )(foods, noises)


def run_gain_batched(
    foods: np.ndarray,
    noises: np.ndarray,
    *,
    gain: float,
    learn: bool,
    weight_clip: float = GAIN_WEIGHT_CLIP,
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, np.ndarray]:
    """Run rollout_gain in bounded-VRAM chunks and concatenate on host."""
    n = int(foods.shape[0])
    chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        res = jax.device_get(
            _rollout_gain_chunk(
                foods[start:end], noises[start:end], float(gain), bool(learn), float(weight_clip)
            )
        )
        chunks.append({k: np.asarray(v) for k, v in res.items()})
    if len(chunks) == 1:
        return chunks[0]
    keys = chunks[0].keys()
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in keys}


def run_orig_batched(
    foods: np.ndarray,
    noises: np.ndarray,
    *,
    arm: str,
    reflex_scale: float = 1.0,
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, np.ndarray]:
    """Run legacy forager.rollout in bounded-VRAM chunks for regression audits."""
    n = int(foods.shape[0])
    chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        res = jax.device_get(
            _rollout_orig_chunk(foods[start:end], noises[start:end], arm, float(reflex_scale))
        )
        chunks.append({k: np.asarray(v) for k, v in res.items()})
    if len(chunks) == 1:
        return chunks[0]
    keys = chunks[0].keys()
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in keys}


def design(
    stage: str,
    pilot_summary_path: Path = DEFAULT_PILOT_SUMMARY,
) -> tuple[int, dict | None, dict | None]:
    if stage == "pilot":
        return PILOT_N, None, None
    if stage == "dry":
        return DRY_N, None, None
    require(pilot_summary_path.exists(), f"Pilot summary not found: {pilot_summary_path}")
    pilot = json.loads(pilot_summary_path.read_text(encoding="utf-8"))
    require(
        pilot.get("status") == "ok"
        and pilot.get("stage") == "pilot"
        and pilot.get("n_maps") == PILOT_N,
        "Invalid pilot summary",
    )
    by_gain = pilot["comparisons"]["by_gain"]
    sds = {label: float(by_gain[label]["sd"]) for label in GAIN_LABELS}
    sizing = choose_confirm_n(sds)
    if "sample_size" in pilot:
        require(
            int(pilot["sample_size"]["confirm_n"]) == sizing["confirm_n"],
            "Pilot sample_size confirm_n mismatch",
        )
    n_maps = sizing["confirm_n"]
    require(256 <= n_maps <= 2048 and n_maps % 64 == 0, "Invalid confirm map count")
    pilot_meta = {
        "pilot_id": pilot["exp_id"],
        "pilot_commit": pilot["git_commit"],
        "pilot_summary_path": str(pilot_summary_path),
    }
    return n_maps, sizing, pilot_meta


def write_prediction(
    out: Path,
    *,
    stage: str,
    exp_id: str,
    commit: str,
    n_maps: int,
    seed_base: int,
    sizing: dict | None = None,
    pilot_meta: dict | None = None,
    protocol_path: Path = PROTOCOL,
) -> None:
    """Copy the protocol to runs/<exp_id>/prediction.md and append run-specific metadata."""
    dest = out / "prediction.md"
    shutil.copyfile(protocol_path, dest)
    lines = [
        "",
        "---",
        "",
        f"今回の実行区分　{stage}　{exp_id}　{commit}",
        f"地図数 N = {n_maps}、シード範囲 = {seed_base}..{seed_base + n_maps - 1}",
    ]
    if stage == "confirm" and sizing is not None and pilot_meta is not None:
        sd_parts = ", ".join(
            f"g={label}: {sizing['sds'][label]:.6f}" for label in GAIN_LABELS
        )
        lines.extend(
            [
                "",
                "## 確認用Nの算出根拠（実行前記録）",
                f"- 参照した開発実行: {pilot_meta['pilot_id']} (commit {pilot_meta['pilot_commit']})",
                f"- 開発各倍率の対応差標本SD: {sd_parts}",
                f"- 最大SD s = {sizing['max_sd']:.6f}、係数 z = {sizing['z']:.2f}",
                f"- 64単位の切り上げ後・上下限制約前 raw_n = {sizing['raw_n']} → 確定 N = {sizing['confirm_n']}",
                f"- 予想半幅 = {sizing['predicted_halfwidth']:.6f}（目標1.0以下: {sizing['adequate']}、上限精度不足: {sizing['precision_shortfall']}）",
            ]
        )
    with dest.open("a", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def audit_batch(
    name: str,
    res: dict[str, np.ndarray],
    foods: np.ndarray,
    noises: np.ndarray,
    *,
    gain: float,
    learn: bool,
    weight_clip: float = GAIN_WEIGHT_CLIP,
) -> dict:
    require(
        all(np.isfinite(x).all() for x in res.values()) and bool(np.all(res["finite"])),
        f"{name}: Nonfinite value",
    )
    require(
        all((res[key] >= 0).all() for key in base.NONNEG_KEYS)
        and bool((res["body"] <= base.BODY_CAP).all())
        and bool((res["trace_max"] <= base.TRACE_LIMIT).all()),
        f"{name}: Physical or trace bound violated",
    )
    alive = np.asarray(res["alive"], dtype=bool)
    if alive.shape[1] > 1:
        require(
            not bool(np.any((~alive[:, :-1]) & alive[:, 1:])),
            f"{name}: Resurrection detected",
        )
    residual = (
        res["food_total"].astype(np.float64)
        + res["body"].astype(np.float64)
        + res["reserve"].astype(np.float64)
        + np.cumsum(res["spent"].astype(np.float64), axis=1)
        - foods.astype(np.float64).sum(axis=(1, 2))[:, None]
        - base.INIT_ENERGY
    )
    require(bool(np.all(residual == 0.0)), f"{name}: Energy imbalance")

    w0 = init_weights_for_gain(gain)
    if not learn:
        require(
            bool(np.all(res["weights"] == w0[None, None, :]))
            and bool(np.all(res["raw_weights"] == w0[None, None, :]))
            and not bool(res["clipped"].any())
            and not bool(res["delta_max"].any()),
            f"{name}: Fixed weights mutated",
        )
    else:
        require(
            bool(np.all(np.abs(res["weights"]) <= float(weight_clip))),
            f"{name}: Weights exceeded clip bound",
        )

    try:
        max_err = check_numpy_gain_batch(
            foods, noises, res, gain=gain, learn=learn, weight_clip=weight_clip
        )
    except AssertionError as exc:
        raise RuntimeError(f"{name}: NumPy cross-check failed: {exc}") from exc

    return {
        "trajectories": int(foods.shape[0]),
        "numpy_max_error": float(max_err),
        "energy_max_residual": float(np.max(np.abs(residual))),
        "weights_fixed": not learn,
        "clipped_total": int(np.asarray(res["clipped"], dtype=np.int64).sum()),
        "max_abs_raw_weight": float(np.max(np.abs(res["raw_weights"]))),
    }


def check_regressions(
    results: dict[str, dict[str, np.ndarray]],
    foods: np.ndarray,
    noises: np.ndarray,
) -> dict:
    """Verify legacy F(1), F(4), and L(1) clip-4 boundary compatibility, plus t=0 F/L agreement."""
    # 1. F_1 reproduces legacy reflex (1x), F_4 reproduces legacy reflex (4x) bit-for-bit.
    orig_f1 = run_orig_batched(foods, noises, arm="reflex", reflex_scale=1.0)
    for key in base.OUT_KEYS:
        require(
            np.array_equal(results["F_1"][key], orig_f1[key]),
            f"F_1 mismatch vs legacy reflex on {key}",
        )

    orig_f4 = run_orig_batched(foods, noises, arm="reflex", reflex_scale=4.0)
    for key in base.OUT_KEYS:
        require(
            np.array_equal(results["F_4"][key], orig_f4[key]),
            f"F_4 mismatch vs legacy reflex(4x) on {key}",
        )

    # 2. L_1 (±16) must match legacy learn (±4) strictly before the first ±4 clip on each map.
    orig_c = run_orig_batched(foods, noises, arm="learn", reflex_scale=1.0)
    l1 = results["L_1"]
    hit_mask = np.asarray(orig_c["clipped"], dtype=np.int64) > 0
    hit_any = hit_mask.any(axis=1)
    n_maps, steps = hit_mask.shape

    hit_map_indices: list[int] = []
    first_clip4_steps: list[int] = []
    first_diff_steps: list[int] = []
    diff_steps_total = 0
    diff_worlds = 0

    for i in range(n_maps):
        if not bool(hit_any[i]):
            for key in base.OUT_KEYS:
                require(
                    np.array_equal(l1[key][i], orig_c[key][i]),
                    f"L_1 mismatch vs legacy C on map {i} key {key} without clip4",
                )
        else:
            t0 = int(np.argmax(hit_mask[i]))
            hit_map_indices.append(int(i))
            first_clip4_steps.append(t0 + 1)
            if t0 > 0:
                for key in base.OUT_KEYS:
                    require(
                        np.array_equal(l1[key][i, :t0], orig_c[key][i, :t0]),
                        f"L_1 diverged from legacy C before clip4 (map={i}, t0={t0}, key={key})",
                    )
            # At t0 itself, pre-update quantities must still match exactly.
            for key in (
                "action", "p_eat", "eaten", "spent", "body", "reserve",
                "y", "x", "alive", "reward", "baseline", "modulator",
                "trace_max", "delta_max",
            ):
                require(
                    np.array_equal(l1[key][i, t0], orig_c[key][i, t0]),
                    f"L_1 pre-clip mismatch at clip4 step (map={i}, t0={t0}, key={key})",
                )
            w_diff = np.any(l1["weights"][i] != orig_c["weights"][i], axis=1)
            a_diff = l1["action"][i] != orig_c["action"][i]
            any_diff = w_diff | a_diff
            require(
                not bool(any_diff[:t0].any()),
                f"L_1 differed before clip4 on map {i}",
            )
            if bool(any_diff.any()):
                diff_worlds += 1
                diff_steps_total += int(any_diff.sum())
                first_diff_steps.append(int(np.argmax(any_diff)) + 1)

    # 3. Initial step (t=0) pre-update quantities must match between F(g) and L(g) for every gain.
    init_keys = (
        "action", "p_eat", "eaten", "spent", "body", "reserve",
        "y", "x", "alive", "reward", "baseline", "modulator",
    )
    for label in GAIN_LABELS:
        f_res = results[f"F_{label}"]
        l_res = results[f"L_{label}"]
        for key in init_keys:
            require(
                np.array_equal(f_res[key][:, 0], l_res[key][:, 0]),
                f"Initial t=0 mismatch between F_{label} and L_{label} on {key}",
            )

    return {
        "F_1_matches_orig_reflex": True,
        "F_4_matches_orig_reflex_4x": True,
        "L_1_matches_orig_C_before_clip4": True,
        "initial_step_F_eq_L_all_gains": True,
        "orig_C_clip4_total": int(np.asarray(orig_c["clipped"], dtype=np.int64).sum()),
        "orig_C_clip4_worlds": int(hit_any.sum()),
        "hit_map_indices": hit_map_indices,
        "first_clip4_steps_1based": first_clip4_steps,
        "diff_worlds_vs_orig_C": int(diff_worlds),
        "diff_steps_vs_orig_C": int(diff_steps_total),
        "first_diff_steps_1based": first_diff_steps,
    }


def _load_pilot_inputs_if_available(pilot_summary_path: Path) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    inputs_path = pilot_summary_path.parent / "inputs.npz"
    require(inputs_path.is_file(), "Pilot inputs are required for the cross-stage comparison")
    with np.load(inputs_path) as data:
        return (
            np.asarray(data["seed"], dtype=np.int64),
            np.asarray(data["foods"]),
            np.asarray(data["noises"]),
        )


def experiment(
    out: Path | None,
    report: dict,
    *,
    n_maps: int,
    pilot_summary_path: Path = DEFAULT_PILOT_SUMMARY,
) -> None:
    stage = report["stage"]
    steps = int(report["steps"])
    seeds = make_seeds(stage, n_maps)
    foods, noises = base.make_worlds(tuple(int(s) for s in seeds), steps)

    other_seeds = other_foods = other_noises = None
    if stage == "confirm":
        other_seeds, other_foods, other_noises = _load_pilot_inputs_if_available(pilot_summary_path)
        require(np.array_equal(other_seeds, make_seeds("pilot", PILOT_N)), "Unexpected pilot seeds")
    elif stage == "pilot":
        other_seeds = make_seeds("confirm", 2048)

    report["checks"]["inputs"] = check_unique_inputs(
        seeds,
        foods,
        noises,
        other_seeds=other_seeds,
        other_foods=other_foods,
        other_noises=other_noises,
    )

    results: dict[str, dict[str, np.ndarray]] = {}
    for name, _label, gain, learn in CONDITION_SPECS:
        results[name] = run_gain_batched(
            foods, noises, gain=gain, learn=learn, weight_clip=GAIN_WEIGHT_CLIP
        )

    if stage != "dry":
        # Full 96-step runs must stay alive through step 14 (resource 8 - 14*0.5625 = 0.125 > 0).
        snap_idx = min(SNAPSHOT_STEP, steps) - 1
        for name, _label, _gain, _learn in CONDITION_SPECS:
            require(
                bool(np.asarray(results[name]["alive"][:, snap_idx], dtype=bool).all()),
                f"{name}: unexpected death before step {SNAPSHOT_STEP}",
            )

    report["checks"]["regression"] = check_regressions(results, foods, noises)
    report["checks"]["conditions"] = {}
    for name, _label, gain, learn in CONDITION_SPECS:
        report["checks"]["conditions"][name] = audit_batch(
            name, results[name], foods, noises, gain=gain, learn=learn, weight_clip=GAIN_WEIGHT_CLIP
        )

    if stage == "dry":
        sample = results["L_4"]
        print(
            "dry-run shapes:",
            f"foods={foods.shape} ({foods.dtype})",
            f"noises={noises.shape} ({noises.dtype})",
            f"weights={sample['weights'].shape} ({sample['weights'].dtype})",
            f"raw_weights={sample['raw_weights'].shape} ({sample['raw_weights'].dtype})",
            f"conditions={len(CONDITION_SPECS)}",
        )
        return

    assert out is not None
    init_weights_mat = np.stack([init_weights_for_gain(g) for g in GAINS], axis=0)
    np.savez_compressed(
        out / "inputs.npz",
        map_index=np.arange(n_maps, dtype=np.int64),
        seed=seeds,
        foods=foods,
        noises=noises,
        gains=np.asarray(GAINS, dtype=np.float32),
        init_weights=init_weights_mat,
        weight_clip=np.float32(GAIN_WEIGHT_CLIP),
    )

    trace_payload = {}
    for name, _label, _gain, _learn in CONDITION_SPECS:
        for key, val in results[name].items():
            trace_payload[f"{name}_{key}"] = val
    np.savez_compressed(out / "traces.npz", **trace_payload)

    per_map: dict[str, dict[str, np.ndarray]] = {}
    for name, _label, gain, learn in CONDITION_SPECS:
        pm, summary = summarize_condition(
            results[name], gain=gain, learn=learn, weight_clip=GAIN_WEIGHT_CLIP
        )
        per_map[name] = pm
        report["conditions"][name] = summary

    diffs = {
        label: per_map[f"L_{label}"]["intake"] - per_map[f"F_{label}"]["intake"]
        for label in GAIN_LABELS
    }
    report["comparisons"] = compare(diffs)
    report["comparisons"]["cumulative_checkpoints"] = summarize_cumulative_diffs(per_map, steps)

    if stage == "pilot":
        pilot_sds = {
            label: report["comparisons"]["by_gain"][label]["sd"] for label in GAIN_LABELS
        }
        report["sample_size"] = choose_confirm_n(pilot_sds)

    fields: dict[str, np.ndarray] = {
        "map_index": np.arange(n_maps, dtype=np.int64),
        "seed": seeds,
    }
    for label in GAIN_LABELS:
        fields[f"F_{label}_intake"] = per_map[f"F_{label}"]["intake"]
        fields[f"L_{label}_intake"] = per_map[f"L_{label}"]["intake"]
        fields[f"diff_{label}"] = diffs[label]
    fields["diff_4_minus_1"] = diffs["4"] - diffs["1"]

    for label in GAIN_LABELS:
        for cp in CHECKPOINT_STEPS:
            if cp <= steps:
                fields[f"diff_{label}_cum{cp}"] = (
                    per_map[f"L_{label}"][f"cum{cp}"] - per_map[f"F_{label}"][f"cum{cp}"]
                )

    for name, _label, _gain, _learn in CONDITION_SPECS:
        pm = per_map[name]
        fields[f"{name}_survived"] = pm["survived"]
        fields[f"{name}_died"] = pm["died"]
        fields[f"{name}_ever_ate"] = pm["ever_ate"]
        fields[f"{name}_never_ate"] = pm["never_ate"]
        fields[f"{name}_last_step"] = pm["last_step"]
        for cp in CHECKPOINT_STEPS:
            if cp <= steps:
                fields[f"{name}_cum{cp}"] = pm[f"cum{cp}"]
        fields[f"{name}_misses"] = pm["misses"]
        fields[f"{name}_empty_steps"] = pm["empty_steps"]
        fields[f"{name}_miss_rate"] = pm["miss_rate"]
        fields[f"{name}_clipped_total"] = pm["clipped_total"]
        fields[f"{name}_clipped_steps"] = pm["clipped_steps"]
        fields[f"{name}_clipped_pos"] = pm["clipped_pos"]
        fields[f"{name}_clipped_neg"] = pm["clipped_neg"]
        for prefix in ("s14", "end"):
            fields[f"{name}_{prefix}_move_logit"] = pm[f"{prefix}_move_logit"]
            fields[f"{name}_{prefix}_w3"] = pm[f"{prefix}_w3"]
            fields[f"{name}_{prefix}_p_right_only"] = pm[f"{prefix}_p_right_only"]
            fields[f"{name}_{prefix}_p_here_only"] = pm[f"{prefix}_p_here_only"]
            fields[f"{name}_{prefix}_p_here_right"] = pm[f"{prefix}_p_here_right"]
            fields[f"{name}_{prefix}_p_here_all4"] = pm[f"{prefix}_p_here_all4"]

    with (out / "paired.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(zip(*fields.values(), strict=True))

    plot_gain_comparison(report["comparisons"], stage, n_maps, out / "intake.png")
    plot_gain_mechanics(report["conditions"], stage, n_maps, out / "mechanics.png")
    print("comparisons:", report["comparisons"]["by_gain"])
    print("delta_4_minus_1:", report["comparisons"]["delta_4_minus_1"])
    if stage == "pilot":
        print("sample_size:", report["sample_size"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", choices=("pilot", "confirm"))
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--exp-id", type=str, default=None)
    parser.add_argument("--pilot-summary", type=Path, default=DEFAULT_PILOT_SUMMARY)
    args = parser.parse_args()
    stage = "dry" if args.dry_run else args.stage

    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")

    start = time.perf_counter()
    seed_base = SEED_BASES[stage]
    init_probes = {
        label: {
            k: float(v)
            for k, v in probe_fixed_observations(init_weights_for_gain(gain)).items()
        }
        for label, gain in zip(GAIN_LABELS, GAINS, strict=True)
    }
    report: dict = {
        "stage": stage,
        "steps": 2 if stage == "dry" else base.STEPS,
        "snapshot_step": min(SNAPSHOT_STEP, 2 if stage == "dry" else base.STEPS),
        "seed_base": int(seed_base),
        "gains": list(GAINS),
        "gain_labels": list(GAIN_LABELS),
        "init_weights": {
            label: init_weights_for_gain(gain).tolist()
            for label, gain in zip(GAIN_LABELS, GAINS, strict=True)
        },
        "initial_probes": init_probes,
        "weight_clip": float(GAIN_WEIGHT_CLIP),
        "checks": {},
        "conditions": {},
        "device": device.device_kind,
        "jax": jax.__version__,
        "numpy": np.__version__,
        "dtype": "float32",
        "matmul_precision": jax.config.jax_default_matmul_precision,
        "tf32_disabled": jax.config.jax_default_matmul_precision == "highest",
        "god_experiment": False,
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_repeats": BOOT_RESAMPLES,
        "status": "failed",
    }

    def peak() -> float:
        return round(device.memory_stats()["peak_bytes_in_use"] / 2**20, 2)

    if stage == "dry":
        n_maps, _sizing, _pilot_meta = design("dry")
        report["n_maps"] = int(n_maps)
        experiment(None, report, n_maps=n_maps)
        print("dry-run: JAX peak MiB", peak(), "seconds", round(time.perf_counter() - start, 3))
        return

    require(
        not base.git("status", "--porcelain", "--", ".", ":(exclude)runs"),
        "Commit changes before running",
    )
    now = dt.datetime.now().astimezone()
    eid = (
        _validate_exp_id(args.exp_id)
        if args.exp_id is not None
        else now.strftime(f"exp11_{stage}_%Y%m%d_%H%M%S")
    )
    commit = base.git("rev-parse", "HEAD")
    out = base.ROOT / "runs" / eid
    out.mkdir(parents=True, exist_ok=False)
    report.update(exp_id=eid, git_commit=commit, timestamp=now.isoformat())
    print(eid, commit, flush=True)
    try:
        n_maps, confirm_sizing, pilot_meta = design(stage, args.pilot_summary)
        report["n_maps"] = int(n_maps)
        if pilot_meta is not None:
            report.update(pilot_meta)
        if confirm_sizing is not None:
            report["sample_size"] = confirm_sizing
        write_prediction(
            out,
            stage=stage,
            exp_id=eid,
            commit=commit,
            n_maps=n_maps,
            seed_base=seed_base,
            sizing=confirm_sizing,
            pilot_meta=pilot_meta,
        )
        experiment(out, report, n_maps=n_maps, pilot_summary_path=args.pilot_summary)
        report["status"] = "ok"
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        seconds = round(time.perf_counter() - start, 4)
        ram = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
        vram = peak()
        report.update(duration_sec=seconds, peak_vram_mib=vram, peak_rss_mib=ram)
        (out / "summary.json").write_text(
            json.dumps(base.clean_json(report), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        n_str = report.get("n_maps", "?")
        seed_desc = f"{seed_base}+i ({stage};N={n_str})"
        with (base.ROOT / "runs/registry.csv").open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream, lineterminator="\n").writerow(
                [
                    eid,
                    now.isoformat(timespec="seconds"),
                    commit[:7],
                    "exp11_gain_jax",
                    report["status"],
                    seed_desc,
                    "float32",
                    report["matmul_precision"] == "highest",
                    vram,
                    seconds,
                    f"host_peak_rss_mib={ram};summary=runs/{eid}/summary.json",
                ]
            )
        print("JAX peak MiB", vram, "RSS MiB", ram, "time", seconds)


if __name__ == "__main__":
    main()
