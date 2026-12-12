"""Run from scripts/run_jax.sh. The full run is a deterministic check, not training."""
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

from fluctlight.dynamics import phase0 as p
from fluctlight.phase0_checks import batch, run_trials

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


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
        states, _, _ = jax.block_until_ready(batch(jnp.arange(1), 5., jnp.ones((2, p.N), bool)))
        print("2 steps + initial, shape:", states.body.shape, states.body.dtype, "JAX peak MiB:", peak())
        return

    if git("status", "--porcelain", "--", ".", ":(exclude)runs"):
        raise RuntimeError("Commit source and protocol before the full run.")
    now = dt.datetime.now().astimezone()
    eid = now.strftime("exp03_phase0_%Y%m%d_%H%M%S")
    commit = git("rev-parse", "HEAD")
    out = ROOT / "runs" / eid
    out.mkdir()
    shutil.copyfile(ROOT / "docs/experiments/phase0-protocol.md", out / "prediction.md")
    print(eid, commit, flush=True)
    report = dict(exp_id=eid, git_commit=commit, device=device.device_kind, jax=jax.__version__,
                  timestamp=now.isoformat(), seeds=list(range(10)), dtype="float32",
                  matmul_precision=jax.config.jax_default_matmul_precision, status="failed")
    start = time.perf_counter()
    try:
        checks = run_trials(out)
        report["checks"] = checks
        for name, check in checks.items():
            print(name, check["passed"])
        if len(checks) != 7 or not all(c["passed"] for c in checks.values()):
            raise RuntimeError("Invariant violation; see summary.json")
        report["status"] = "ok"
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        seconds = round(time.perf_counter() - start, 4)
        ram = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
        report.update(duration_sec=seconds, peak_vram_mib=peak(), peak_rss_mib=ram)
        with (ROOT / "runs/registry.csv").open("a", newline="") as f:
            csv.writer(f).writerow([eid, now.isoformat(timespec="seconds"), commit[:7],
                                    "exp03_phase0_jax", report["status"], "0-9(n=10)",
                                    "float32", report["matmul_precision"] == "highest", peak(),
                                    seconds, f"host_peak_rss_mib={ram};summary=runs/{eid}/summary.json"])
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("JAX peak MiB:", peak(), "Peak RSS MiB:", ram, "Time:", seconds)


if __name__ == "__main__":
    main()
