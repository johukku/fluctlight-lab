"""Experiment 08: a passive, action-conditioned next-observation predictor."""
import argparse
import csv
import datetime as dt
import json
import resource
import shutil
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import ttest_1samp

import exp05_forager as base
from fluctlight.dynamics import phase1 as env
from fluctlight.forager_reference import check_numpy
from fluctlight.models import forager as f, observer
from fluctlight.observer_audit import audit_world, components, controls
from fluctlight.observer_plot import plot_probe
from fluctlight.probe_stats import intervals, probe_scores

PROTOCOL = base.ROOT / "docs/experiments/phase1-observer.md"
DEV = tuple(range(50000, 50064))
CHECKPOINT = 14
TOL = 5e-5


def split_for(seed, steps):
    idx = np.arange(steps)
    choice = np.random.default_rng(seed+200000).integers(4, size=(steps+3)//4)
    return idx % 4 == choice[idx//4]


@jax.jit
def cohort(foods, noises, split=None):
    def one(food, noise, held):
        return f.rollout(food, noise, "learn", observer_holdout=held, log_grid=True)
    return jax.vmap(one)(foods, noises, split)


def probe_one(food):
    def task(side, action):
        grid = food.at[7:10, 7:10].set(0).at[8, 8+side].set(3)
        world = env.initial(grid, jnp.array([8, 8]))
        obs = observer.observation(*env.observe(world), world.body[0], world.reserve[0])
        after, _, _ = env.step(world, action, brain_cost=f.BRAIN_COST)
        return obs, action, env.observe(after)[0][1, 1]/3
    return jax.vmap(task)(jnp.array([1, 1, -1, -1]), jnp.array([1, 3, 1, 3]))


@jax.jit
def external(weights, foods):
    x, a, y = jax.vmap(probe_one)(foods)
    def one(w, obs, acts):
        return jax.vmap(lambda o, act: observer.predict(w, o, act)[1][4])(obs, acts)
    evaluate = jax.vmap(one)
    return x, a, y, evaluate(jnp.zeros_like(weights), x, a), evaluate(weights, x, a)


def verify_actor(r, baseline, foods, noises, split, seeds):
    mismatches = [k for k in baseline if not np.array_equal(baseline[k], r[k])]
    if mismatches:
        raise RuntimeError(f"Observer changed trajectory: {mismatches}")
    arm = "learn"
    w = f.initial_weights(arm)
    checks = base.evaluate_checks({arm: {k: r[k] for k in base.OUT_KEYS}}, {arm: np.asarray(w)},
                                  {arm: float(f.probe(w, arm))}, foods, seeds, arms=(arm,), fixed_arms=())
    checks.pop("fixed_weights", None)  # Neither copy has fixed policy weights.
    if not all(c["passed"] for c in checks.values()):
        raise RuntimeError(checks)
    if not all(np.isfinite(v).all() for v in r.values()):
        raise RuntimeError("Nonfinite observer or actor")
    if not np.all(split.reshape(len(seeds), -1, 4).sum(2) == 1):
        raise RuntimeError("Bad split")
    audits, errors, residuals, actor_err = [], [], [], []
    for i, seed in enumerate(seeds):
        single = {k: v[i] for k, v in r.items()}
        actor_err.append(check_numpy(foods[i], noises[i], single, True, False))
        audit, err, residual = audit_world(seed, foods[i], single, split[i])
        audits.append(audit)
        errors.append(err)
        residuals.append(residual)
    if max(errors+residuals) > TOL:
        raise RuntimeError(f"Observer error {max(errors)} or identity residual {max(residuals)}")
    return {k: np.stack([a[k] for a in audits]) for k in audits[0]}, dict(
        invariants=checks, identical_arrays=sorted(baseline), max_policy_error=max(actor_err),
        max_observer_error=max(errors), max_residual=max(residuals))


def regression():
    root = base.ROOT / "docs/results/feedback"
    with np.load(root / "inputs.npz") as old:
        food, noise = old["foods"][:16], old["noises"][:16]
    split = np.stack([split_for(i, base.STEPS) for i in range(40000, 40016)])
    got = jax.device_get(cohort(food, noise, split))
    with np.load(root / "traces.npz") as old:
        for k in ("action", "alive", "x", "y", "body", "reserve", "eaten", "food_total", "weights"):
            if not np.array_equal(got[k], old["C_"+k][:16]):
                raise RuntimeError("Experiment 07 regression: "+k)
    return 16


def assess(r, split, seeds):
    k = CHECKPOINT
    probe_food, _ = base.make_worlds(tuple(i+100000 for i in seeds), 1)
    x, a, y, prior, pred = jax.device_get(external(r["model"][:, k-1], probe_food))
    if not (prior == np.float32(.2)).all():
        raise RuntimeError("Untrained prediction changed")
    if not np.all(y == np.array([1, 0, 0, 1])):
        raise RuntimeError("Probe labels disagree with physics")
    obs, actions, targets = (r[key][:, :k] for key in ("obs", "action", "target"))
    if not r["alive"][:, k-1].all():
        raise RuntimeError("Death before primary checkpoint")
    train = ~split[:, :k]
    models = controls(obs, actions, targets, train, x, a)
    shifted = np.take_along_axis(x, np.where(a == env.RIGHT, 5, 3)[..., None], axis=2)[..., 0]
    models.update(observer=pred, prior=prior, empty=np.zeros_like(y), shift=shifted, physics=y)
    if not np.array_equal(shifted, y):
        raise RuntimeError("Shift baseline mismatch")
    scores = probe_scores(prior, pred)
    for name, guess in models.items():
        loss = np.mean((guess.astype(float)-y)**2, axis=1)
        if name in ("only_action", "no_action", "bias", "additive") and loss.min() < .25-1e-9:
            raise RuntimeError("Impossible control loss: " + name)
        scores["loss_"+name] = loss
    scores["gain_over_bias"] = scores["loss_bias"] - scores["final"]
    matches = (actions[:, :, None] == a[:, None, :]) & train[:, :, None]
    equal = obs[:, :, None, :] == x[:, None, :, :]
    scores["seen_full"] = (matches & equal.all(3)).any(1).mean(1)
    scores["seen_visual"] = (matches & equal[:, :, :, :18].all(3)).any(1).mean(1)
    for j, key in enumerate(("RR", "RL", "LR", "LL")):
        scores[key] = pred[:, j]
    return scores, dict(x=x, actions=a, truth=y, **models)


def save(out, seeds, r, split, audit, scores, predictions):
    with (out/"paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", *scores])
        writer.writerows(zip(seeds, *scores.values(), strict=True))
    np.savez_compressed(out/"probes.npz", **predictions)
    np.savez_compressed(out/"audit.npz", **audit)
    # Exact snapshots: only the action-specific matrix can change in one step.
    weights = r["model"]
    live = r["action"] >= 0
    rows, times = np.nonzero(live & ~split)
    values = weights[rows, times, r["action"][rows, times]]
    np.savez_compressed(out/"snapshots.npz", rows=rows, times=times, values=values)
    w = np.zeros_like(weights[:, 0])
    for t in range(base.STEPS):
        idx = times == t
        w[rows[idx], r["action"][rows[idx], t]] = values[idx]
        if not np.array_equal(w, weights[:, t]):
            raise RuntimeError("Snapshot reconstruction failed")
    np.savez_compressed(out/"traces.npz", split=split, **{k:v for k,v in r.items() if k != "model"})
    labels = {"observer":"Action-specific", "prior":"Initial", "empty":"Always empty", "bias":"Bias only",
              "no_action":"No action", "only_action":"Action only", "additive":"Additive",
              "shift":"Shift", "physics":"Physics"}
    plot_probe(predictions["observer"].mean(0), {label: scores["loss_"+key].mean()
                                               for key,label in labels.items()}, out/"probe.png")


def experiment(out, report, seeds):
    report["regression_worlds"] = regression()
    foods, noise = base.make_worlds(seeds, base.STEPS)
    split = np.stack([split_for(i, base.STEPS) for i in seeds])
    np.savez_compressed(out/"inputs.npz", foods=foods, noises=noise)
    timings = report["time_with_compile_sec"] = {}
    start = time.perf_counter()
    baseline = jax.device_get(cohort(foods, noise))
    timings["without"] = time.perf_counter()-start
    start = time.perf_counter()
    r = jax.device_get(cohort(foods, noise, split))
    timings["with"] = time.perf_counter()-start
    report["observer_bytes"] = int(r["model"][:, 0].nbytes // len(seeds))
    audit, report["checks"] = verify_actor(r, baseline, foods, noise, split, seeds)
    report["components"] = components(r, audit, split)
    scores, predictions = assess(r, split, seeds)
    report["scores"] = intervals(scores)
    report["t_p"] = float(ttest_1samp(scores["gain"], popmean=.01).pvalue)
    report["n_by_precision"] = int(64*np.clip(np.ceil((1.96*scores["gain"].std(ddof=1)/.01)**2/64), 4, 16))
    save(out, seeds, r, split, audit, scores, predictions)
    print("Gain", report["scores"]["gain"], "N by precision", report["n_by_precision"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("dry-run", "pilot", "confirm"):
        modes.add_argument("--"+mode, action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError("GPU backend required")

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"] / 2**20, 2)

    if args.dry_run:
        food, noise = base.make_worlds((99999,), 2)
        orig = jax.device_get(cohort(food, noise))
        r = jax.device_get(cohort(food, noise, np.stack([split_for(99999, 2)])))
        if not all(np.array_equal(r[k], v) for k, v in orig.items()):
            raise RuntimeError("Observer changed trajectory")
        print("dry-run: model", r["model"].shape, "JAX peak MiB", peak())
        return
    if args.pilot:
        stage, seeds = "pilot", DEV
    else:
        pilot = json.loads((base.ROOT / "docs/results/observer/pilot/summary.json").read_text())
        if pilot["status"] != "ok" or tuple(pilot["seeds"]) != DEV:
            raise RuntimeError("Missing pilot results")
        stage = "confirm"
        seeds = tuple(range(51000, 51000 + pilot["n_by_precision"]))
    if base.git("status", "--porcelain"):
        raise RuntimeError("Commit changes before running")
    now = dt.datetime.now().astimezone()
    eid = now.strftime("exp08_"+stage+"_%Y%m%d_%H%M%S")
    commit = base.git("rev-parse", "HEAD")
    out = base.ROOT / "runs" / eid
    out.mkdir(exist_ok=False)
    shutil.copyfile(PROTOCOL, out / "prediction.md")
    print(eid, commit, flush=True)
    report = dict(exp_id=eid, git_commit=commit, timestamp=now.isoformat(),
                  seeds=seeds, steps=base.STEPS, device=device.device_kind, jax=jax.__version__,
                  numpy=np.__version__, dtype="float32", matmul_precision=jax.config.jax_default_matmul_precision,
                  bootstrap_seed=80817, bootstrap_repeats=10000, stage=stage, beta=0,
                  checkpoint=CHECKPOINT, god_experiment=False, external_probes_only=True, status="failed")
    start = time.perf_counter()
    try:
        experiment(out, report, seeds)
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
                eid, now.isoformat(timespec="seconds"), commit[:7], "exp08_observer_jax", report["status"],
                base.format_seeds(seeds), "float32", report["matmul_precision"] == "highest", vram,
                seconds, f"host_peak_rss_mib={ram};summary=runs/{eid}/summary.json",
            ])
        print("JAX peak MiB", vram, "RSS MiB", ram, "time", seconds)


if __name__ == "__main__":
    main()
