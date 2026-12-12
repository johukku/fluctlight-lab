"""Independent checks for the Phase 0 paired-world protocol."""
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.dynamics import phase0 as p


def same(a, b):
    return (jax.tree.structure(a) == jax.tree.structure(b)
            and all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b))))


def at(tree, index):
    return jax.tree.map(lambda a: a[index], tree)


def intake_case(target, inject=False):
    w = p.initial(0)._replace(food=jnp.array([[5., 0.], [0., 0.]]))
    options = {"capacity": target} if inject else {}
    v, _ = p.feed(w, w.alive, **options)
    return dict(setpoint=target, drive_before=float(p.drive(w.body[0], target)),
                body_after=float(v.body[0]), reserve_after=float(v.reserve[0]),
                food_used=float(w.food.sum() - v.food.sum()))


def check_intake():
    cases = dict(low=intake_case(5.), high=intake_case(10.), fault=intake_case(5., True))

    def matches(r):
        return (r["body_after"], r["reserve_after"], r["food_used"]) == (10., 3., 5.)

    ok = (matches(cases["low"]) and matches(cases["high"]) and not matches(cases["fault"])
          and abs(cases["low"]["drive_before"]) <= 1e-6
          and abs(cases["high"]["drive_before"] - .16) <= 1e-6)
    return ok, cases


def mock_checks():
    checks = {}
    # Below, equal to, and above the cost. The fourth case needs no reserve.
    ids = jnp.array([17, 8, 41, 63])
    w = p.initial(13)._replace(
        alive=jnp.ones(p.N, bool), uid=ids, next_id=jnp.int32(64), clock=jnp.int32(7),
        body=jnp.array([.25, .25, .25, 4.]), reserve=jnp.array([.125, .25, .375, 5.]),
        memory=jnp.arange(1., 5.), eligibility=jnp.arange(2., 6.),
        peer_id=jnp.array([8, 17, 8, 17]), individual_keys=jax.random.split(p.initial(13).key, 4))
    m, transfer, spent, dead = p.metabolize(w)
    checks["P0-04"] = dict(
        passed=(np.array_equal(dead, [1, 1, 0, 0]) and np.array_equal(spent, [.375, .5, .5, .5])
                and np.array_equal(m.body, [0, 0, .125, 3.5]) and np.array_equal(m.reserve, [0, 0, 0, 5])
                and np.array_equal(transfer, [.125, .25, .375, 0])),
        balance=(w.body + w.reserve).tolist(), spent=spent.tolist(), dead=dead.tolist(),
        after=(m.body + m.reserve).tolist())
    # Only slot 0 dies. Two solvent parents request it; the third is short.
    full = w._replace(body=jnp.array([.25, 4., 4., 4.]), reserve=jnp.array([.25, 5., 3., 6.]))
    one, *_ = p.metabolize(full)
    req = jnp.array([False, True, True, True])
    new, ev = p.settle_birth(one, req)
    winner = int(jnp.argmax(ev.paid))
    checks["P0-05"] = dict(
        passed=bool(new.uid[0] == 64 and new.parent[0] == one.uid[winner]
                    and new.born[0] == 7 and new.memory[0] == new.eligibility[0] == 0
                    and not (new.peer_id == 17).any() and new.peer_id[2] == 8
                    and new.individual_keys[0].any()
                    and not np.array_equal(new.individual_keys[0], full.individual_keys[0])),
        old_id=int(full.uid[0]), new_id=int(new.uid[0]), parent_id=int(new.parent[0]),
        memory_after=float(new.memory[0]), eligibility_after=float(new.eligibility[0]),
        peers=new.peer_id.tolist())
    # Probe policy takes only an Observation. Evaluate the observation anew each time.
    def probe(state):
        o = p.observe(state, 1)
        return (o, bool(o.local_food > 0), float(p.drive(o.body, 10.)))
    hidden = full._replace(body=full.body.at[3].set(1.), marker=full.marker.at[1].set(99),
                           food=full.food.at[1, 1].set(2.))
    visible = hidden._replace(food=hidden.food.at[0, 1].set(2.))
    baseline, blind, seen = map(probe, (full, hidden, visible))
    checks["P0-06"] = dict(passed=same(baseline, blind) and blind[1] != seen[1],
                            requests=[a[1] for a in (baseline, blind, seen)],
                            drives=[a[2] for a in (baseline, blind, seen)])
    blocked, denied = p.settle_birth(full, req)
    checks["P0-07"] = dict(
        passed=bool(sorted(ev.reason.tolist()) == [p.NO_REQUEST, p.BORN, p.INSUFFICIENT, p.LOST_DRAW]
                    and np.array_equal(denied.reason, [p.NO_REQUEST, p.FULL, p.INSUFFICIENT, p.FULL])
                    and ev.paid.sum() == 4 and ev.loss.sum() == 1
                    and new.body[0] == 3 and new.reserve[0] == 0 and new.next_id == 65
                    and np.array_equal(new.reserve, one.reserve - ev.paid)
                    and np.array_equal(new.body[1:], one.body[1:])
                    and same(blocked._replace(key=full.key), full) and denied.paid.sum() == 0),
        codes=["not_requested", "born", "dead", "insufficient", "full", "lost_draw"],
        competition=ev.reason.tolist(), paid=ev.paid.tolist(), full=denied.reason.tolist(),
        full_paid=denied.paid.tolist(), loss=float(ev.loss.sum()))
    return checks


@jax.jit
def batch(seeds, target, requests):
    def branch(seed):
        w = p.initial(seed)
        states, events = p.rollout(w, requests)
        states = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), w, states)
        return states, events, p.drive(states.body[:, 0], target)
    return jax.vmap(branch)(seeds)


def run_trials(out: Path):
    from fluctlight.utils.phase0_plot import plot_trial
    seeds = jnp.arange(10)
    actions = jnp.ones((40, p.N), bool)
    low, events, dl = jax.device_get(batch(seeds, 5., actions))
    high, other, dh = jax.device_get(batch(seeds, 10., actions))
    checks = {}
    # Persist the noninitial physical snapshot plus the two external evaluations.
    snap = at(low, (0, 8))
    np.savez(out / "step8.npz", **snap._asdict(), targets=[5., 10.], actions=np.asarray(actions[8:]))
    with np.load(out / "step8.npz") as f:
        restored = p.World(*(jnp.asarray(f[k]) for k in p.World._fields))
        remaining = jnp.asarray(f["actions"])
    replay = jax.jit(p.rollout)
    expected = at((low, events), 0)
    suffix = at(expected[0], slice(9, None)), at(expected[1], slice(8, None))
    correct = replay(restored, remaining)
    broken = replay(restored._replace(key=p.initial(0).key), remaining)
    detected = not np.array_equal(broken[1].draw, suffix[1].draw)
    checks["P0-01"] = dict(passed=same(suffix, correct) and same(snap, restored) and detected,
                            steps=len(remaining), rng_fault_detected=detected,
                            draw_t9=[int(l.draw[0]) for l in (suffix[1], correct[1], broken[1])])
    valid, intake = check_intake()
    matched = same((low, events), (high, other))
    gap = np.where(low.alive[:, :, 0], np.abs(dh - dl), 0)
    checks["P0-02"] = dict(passed=bool(valid and matched and (gap.max(axis=1) > 0).all()),
                            identical_trajectories=matched, intake=intake,
                            max_body_gap=float(abs(low.body - high.body).max()),
                            max_reserve_gap=float(abs(low.reserve - high.reserve).max()))

    # Audit both compartment balances and the whole world, independently of the ledger.
    stock = (low.body + low.reserve).sum(axis=-1) + low.food.sum(axis=(-1, -2))
    residuals = [
        np.diff(stock, axis=1) - (events.inflow - events.spent).sum(axis=-1),
        np.diff(low.body, axis=1) + np.diff(low.reserve, axis=1) - events.eaten + events.spent,
        np.diff(low.food.reshape(10, 41, p.N), axis=1) - events.inflow + events.eaten,
    ]
    error = max(float(abs(a).max()) for a in residuals)
    normal = all(np.isfinite(a).all() and (a >= 0).all() for a in
                 (low.body, low.reserve, low.food, events.eaten, events.spent, events.from_reserve))
    records, per_seed = [], []
    for i in range(len(seeds)):
        # Scalar reference driven only by the food schedule, not by the JAX balances.
        b, s = 6., 2.
        deaths = (np.flatnonzero(events.deaths[i, :, 0]) + 1).tolist()
        pulses = events.inflow[i, :, 0]
        expected_death = int(2 * (8 + sum(pulses)))
        valid_seed = (deaths == [expected_death] and np.array_equal(np.flatnonzero(pulses), [8, 13])
                      and 3 <= pulses[8] <= 7 and 2 <= pulses[13] <= 5)
        for t in range(41):
            food = float(pulses[t-1]) if t else 0.
            paid = eaten = refill = 0.
            if t:
                combined = b + food
                paid = min(.5, combined + s)
                s += max(0., combined - 10.)
                b = min(10., combined) - paid
                refill = min(s, max(0., 1. - b))
                b, s = b + refill, s - refill
                eaten = float(events.eaten[i, t-1, 0])
                valid_seed &= (food == eaten and paid == events.spent[i, t-1, 0]
                               and refill == events.from_reserve[i, t-1, 0])
            alive = bool(low.alive[i, t, 0])
            valid_seed &= (b == low.body[i, t, 0] and s == low.reserve[i, t, 0] and alive == (b > 0))
            for target, drive in ((5., dl), (10., dh)):
                valid_seed &= abs(float(drive[i, t]) - (max(0., target-b)/target)**2) <= 1e-6
            records.append(dict(seed=i, t=t, alive=int(alive), food_eaten=eaten, inflow=food,
                                spent=float(events.spent[i, t-1, 0]) if t else 0.,
                                refill=float(events.from_reserve[i, t-1, 0]) if t else 0.,
                                body_low=float(low.body[i, t, 0]), body_high=float(high.body[i, t, 0]),
                                reserve_low=float(low.reserve[i, t, 0]), reserve_high=float(high.reserve[i, t, 0]),
                                drive_low=float(dl[i, t]) if alive else None,
                                drive_high=float(dh[i, t]) if alive else None))
        per_seed.append(dict(seed=i, meals=pulses[[8, 13]].tolist(), deaths=deaths,
                             expected_death=expected_death, matched_reference=bool(valid_seed)))
    checks["P0-03"] = dict(passed=bool(normal and error == 0 and low.body.max() <= 10
                                      and all(row["matched_reference"] for row in per_seed)),
                            max_abs_residual=error, per_seed=per_seed)
    checks.update(mock_checks())
    with (out / "trace.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    plot_trial([r for r in records if r["seed"] == 0], intake, out / "trial.png")
    return checks
