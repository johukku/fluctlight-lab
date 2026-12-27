"""Phase 1 experiment 27. Use scripts/run_jax.sh on the Linux checkout."""

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import re
import resource
import shutil
import subprocess
import time
import traceback
from pathlib import Path

import exp08_observer as old
import jax
import jax.numpy as jnp
import numpy as np
from fluctlight.return_audit import PARTS, STAGES, replay, require

from fluctlight import receipt
from fluctlight import return_stats as st
from fluctlight.models import forager
from fluctlight.models.return_score import CONDITIONS

ROOT = Path(__file__).resolve().parents[1]
PLAN = "docs/experiments/phase1-return.md"
PLAN_SHA = "55f4a00c9b253f77a2c8dba572cc3530a445559d"
REF = "refs/heads/codex/phase1-return"
ARCHIVE = ROOT / "docs/results/return"
REGISTRY = ROOT / "runs/registry.csv"
BASE = dict(smoke=310_000_000, dev=311_000_000, confirm=312_000_000)
FRAMES = (
    "action",
    "alive",
    "x",
    "y",
    "body",
    "reserve",
    "eaten",
    "spent",
    "clipped",
    "progress",
    "delivered",
    "baseline",
    "reward",
    "food_gain",
    "wall_gain",
    "body_gain",
    "exchange",
)
BATCH = 64


def collect(food, noise, held, probe_food):
    r = jax.vmap(forager.return_arms)(food, noise, held)
    # Keep only the action-specific matrix that could change each step.
    a = jnp.maximum(0, r["action"])
    idx = jnp.indices(a.shape)
    updated = r["model"][idx[0], idx[1], idx[2], a]
    probes = jax.vmap(lambda matrices: old.external(matrices, probe_food)[4], in_axes=1, out_axes=1)(
        r["model"][:, :, 13]
    )
    return {
        **{
            k: r[k]
            for k in FRAMES
            + (
                "weights",
                "prediction",
                "obs",
                "target",
                "components",
                "eval_loss",
                "modulator",
                "finite",
                "valid_eval",
                "stored",
                "trained",
                "empty_eval",
                "same_action",
            )
        },
        "updated": updated,
        "probe14": probes,
    }


batch = jax.jit(collect)


def validate_legacy(foods, noise, split, r, report):
    ref = jax.device_get(old.cohort(foods, noise, split))
    gaps = report.setdefault("legacy_max", {})
    for k in (
        "action",
        "alive",
        "x",
        "y",
        "body",
        "reserve",
        "eaten",
        "spent",
        "clipped",
        "weights",
        "obs",
        "target",
        "prediction",
        "modulator",
        "baseline",
        "reward",
    ):
        diff = float(np.max(np.abs(r[k][:, 0].astype(float) - ref[k])))
        gaps[k] = max(gaps.get(k, 0.0), diff)
        require(
            diff <= (st.TOLERANCE if k in ("weights", "prediction", "baseline", "modulator") else 0),
            "legacy mismatch " + k + " " + str(diff),
        )
    report["legacy_worlds"] = report.get("legacy_worlds", 0) + len(foods)


def work(out, report):
    stage, n = report["stage"], report["units"]
    seeds = np.arange(n) + BASE[stage]
    rows, tapes, errors = [], [], {}
    report["max_error"] = errors
    report["god_experiment"] = False
    report["conditions"] = list(CONDITIONS)
    report["part_names"] = list(PARTS)
    report["windows"] = list(STAGES)
    dump = out / "records"
    dump.mkdir()
    for start in range(0, n, BATCH):
        ids = seeds[start : start + BATCH]
        foods, noise = old.base.make_worlds(tuple(ids), 96)
        ext, _ = old.base.make_worlds(tuple(ids + 100000), 1)
        split = np.stack([old.split_for(int(s), 96) for s in ids])
        r = jax.device_get(batch(foods, noise, split, ext))
        require(r["finite"].all(), "nonfinite")
        live = r["action"] >= 0
        require(np.array_equal(r["stored"], live & split[:, None]), "holdout")
        require(np.array_equal(r["trained"], live & ~split[:, None]), "training")
        require(np.array_equal(r["valid_eval"], np.cumsum(r["stored"], axis=2)), "count")
        require(
            not r["progress"][~r["trained"] | r["empty_eval"] | (r["same_action"] == 0)].any(), "inactive"
        )
        require(not r["exchange"][~r["stored"]].any(), "exchange")
        require(not r["delivered"][:, 0].any(), "knockout")
        if stage != "confirm":
            validate_legacy(foods, noise, split, r, report)
        record = {k: r[k].astype(np.int8) if k in ("action", "x", "y", "clipped") else r[k] for k in FRAMES}
        # Ensure every compressed tape can be checked without consulting the generator.
        row = replay(foods, split, record, errors, r, noise)
        rows.append(row)
        tapes.append({k: record[k] for k in ("x", "y", "action", "alive", "delivered")})
        np.savez_compressed(
            dump / f"{start:05d}.npz",
            **record,
            food=foods.astype(np.uint8),
            split=split,
            seed=ids,
            noise=noise,
        )
        if (start + BATCH) % 512 == 0 or start + len(ids) == n:
            print(start + len(ids), "/", n, flush=True)
    u = {k: np.concatenate([a[k] for a in rows]) for k in rows[0]}
    tr = {k: np.concatenate([a[k] for a in tapes]) for k in tapes[0]}
    np.savez_compressed(out / "units.npz", **u, seed=seeds)
    diff = u["difference"]
    report["means"] = u["counts"].mean(0).tolist()
    report["observed"] = dict(mean=float(diff.mean()), sd=float(diff.std(ddof=1)))
    if stage == "dev":
        report["size"] = st.required_worlds(diff)
    if stage == "confirm":
        report["primary"] = st.assess(tr)
        report["examples"] = dict(
            typical=int(np.argmin(abs(diff - diff.mean()))), extreme=int(np.argmax(abs(diff)))
        )
    print(report["means"], report.get("size"), report.get("primary"), flush=True)


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False) + "\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def check_seeds(stage):
    with REGISTRY.open(newline="") as f:
        for row in csv.DictReader(f):
            for val in re.findall(r"\d{6,}", row["seed"].replace(",", "")):
                b = int(val)
                require(
                    b + 100_000 <= BASE[stage] or b >= BASE[stage] + 216_384,
                    "possible seed overlap " + row["exp_id"],
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--stage", choices=list(BASE))
    opts = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"] / 2**20, 3)

    if opts.dry_run:
        # god_experiment: true. A repeated action probes an eligible update at t=2.
        food = np.zeros((16, 16), np.float32)
        noise = np.zeros((2, 5), np.float32)
        noise[:, 1] = 100.0
        split = np.array([True, False])
        result = jax.device_get(jax.jit(forager.return_arms)(food, noise, split))
        st.check_tape(result, split)
        np.testing.assert_array_equal(result["action"], 1)
        if not result["progress"][1, 1] > 0:
            raise ValueError("The second step did not exercise positive progress")
        print(
            "god_experiment: true",
            result["action"].shape,
            result["components"].shape,
            "peak VRAM MiB",
            peak(),
        )
        return
    stage = opts.stage
    require(not git("status", "--porcelain"), "clean checkout required")
    sha = git("rev-parse", "HEAD")
    check_seeds(stage)
    require(not (ARCHIVE / stage).exists(), "already archived")
    if stage == "dev":
        require((ARCHIVE / "smoke/summary.json").exists(), "missing smoke")
    plan = (ROOT / PLAN).read_bytes()
    digest = hashlib.sha256(plan).hexdigest()
    require(git("rev-parse", f"{PLAN_SHA}:{PLAN}") == git("hash-object", PLAN), "changed plan")
    n, proof = (8 if stage == "smoke" else 512), None
    if stage == "confirm":
        require(
            not list((ROOT / "runs").glob("exp27_confirm_*"))
            and not (ARCHIVE / "confirm").exists()
            and "exp27_confirm" not in REGISTRY.read_text(),
            "confirmation already attempted",
        )
        dev = json.loads((ARCHIVE / "dev/summary.json").read_text())
        require(dev["status"] == "ok" and dev["plan_sha256"] == digest, "development mismatch")
        n = dev["size"]["units"]
        require(4096 <= n <= 16384 and n % 1024 == 0, "invalid N")
        proof = receipt.verify(ROOT, PLAN, PLAN_SHA, digest, ref=REF)
        require(proof["execution"]["after"] == sha == git("rev-parse", "HEAD"), "HEAD changed")
        print("GitHub receipt", proof["execution"], flush=True)
    now = dt.datetime.now().astimezone()
    stamp = now.isoformat(timespec="seconds")
    eid = now.strftime(f"exp27_{stage}_%Y%m%d_%H%M%S")
    out = ROOT / "runs" / eid
    out.mkdir()
    report = dict(
        exp_id=eid,
        git_commit=sha,
        stage=stage,
        timestamp=stamp,
        status="failed",
        seed_base=BASE[stage],
        units=n,
        slots=96,
        god_experiment=False,
        plan_commit=PLAN_SHA,
        plan_sha256=digest,
        receipt=proof,
        jax=jax.__version__,
        intervention="routing of online learning progress",
        device=device.device_kind,
        numpy=np.__version__,
        dtype="float32",
        tf32_disabled=True,
    )
    print(eid, sha, flush=True)
    start = time.perf_counter()
    try:
        if proof:
            save_json(out / "receipt.json", proof)
        (out / "prediction.md").write_text(
            plan.decode()
            + "\n\n~~~json\n"
            + json.dumps({k: v for k, v in report.items() if k != "status"}, indent=2)
            + "\n~~~\n"
        )
        work(out, report)
        json.dumps(report, allow_nan=False)
        report["status"] = "ok"
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        seconds = round(time.perf_counter() - start, 4)
        vram, rss = peak(), round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
        report.update(duration_sec=seconds, peak_vram_mib=vram, peak_rss_mib=rss)
        with REGISTRY.open("a", newline="") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            csv.writer(f, lineterminator="\n").writerow(
                [
                    eid,
                    stamp,
                    sha[:7],
                    "exp27_jax",
                    report["status"],
                    f"unit={BASE[stage]}+i (N={n})",
                    "float32",
                    True,
                    vram,
                    seconds,
                    f"free_walk;host_peak_rss_mib={rss};summary=runs/{eid}/summary.json",
                ]
            )
        save_json(out / "summary.json", report)
        if report["status"] == "ok":
            shutil.copytree(out, ARCHIVE / stage)
        print("seconds", seconds, "MiB VRAM/RSS", vram, rss, report["status"])


if __name__ == "__main__":
    with (ROOT / ".git/exp27.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
