"""Phase 1 experiment 20 (core) and its extensions 20B (fade) and 20C (tally). Run on Linux via scripts/run_jax.sh."""
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import re
import resource
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from exp05_forager import ROOT, git
from fluctlight import durable_reference as ref, durable_stats as st, receipt
from fluctlight.models import durable as m
from fluctlight.nutrient_stats import require

PLAN, NOTES = "docs/experiments/phase1-durable-change.md", "docs/experiments/phase1-durable-change-execution.md"
PLAN_COMMIT = "257c4619b013377ce3fb6ba6d6ad59f12e833216"
REF = "refs/heads/claude/phase1-durable-change"
ARCHIVE = ROOT/"docs/results/durable-change"
STUDY = dict(core="20", fade="20B", tally="20C")
BASE = dict(core=(201, 202, 203), fade=(204, 205, 206), tally=(207, 208, 209))
UNITS = dict(core=(8, 1024, None), fade=(8, 512, 8192), tally=(8, 1024, 16384))      # core confirm: from development
FUTURES = dict(core=(4, 128, 128), fade=(64, 8192, 8192), tally=(4, 128, 128))
STAGES = ("smoke", "dev", "confirm")
CHECKED, CHECKED_FUTURES, BATCH = 64, 8, 64
TOLERANCE = 1e-5
RATES = ((.1, .8), (.2, .95), (.05, .95), (.1, .95), (.3, .95), (.4, .95))           # lasting, fading, four more
KEEP = (1, 2, 4, 8, 16, 32, 64)
LIVED = 8                                                                          # periods in a 20C life


# ---- draws made before any decision: NumPy, one stream per unit and purpose ----

def stream(seed, purpose):
    return np.random.default_rng([int(seed), purpose])


def rooms(rng, n, role):
    x = rng.integers(0, 2, n, dtype=np.int32)*2-1
    y = np.zeros((n, 3), np.int32)
    y[:, role[0]], y[:, role[2]] = role[1]*x, rng.integers(0, 2, n, dtype=np.int32)*2-1
    return dict(marks=x, labels=y, noise=np.concatenate(
        [rng.gumbel(size=(n, 3)), rng.logistic(size=(n, 1))], 1).astype(np.float32))


def begin(seed, n):
    """Gate roles, the fresh layout of the coming period, the past and the coin."""
    rng = stream(seed, 0)
    rule, _, wild = rng.permutation(3)
    role = np.int32([rule, rng.integers(0, 2)*2-1, wild])
    lean = np.int32([1, 0, -1])[rng.permutation(3)]
    return dict(rooms(stream(seed, 1), n, role), role=role, lean=lean, coin=np.int8(stream(seed, 3).integers(0, 2)))


def uniforms(seed, purpose, periods):
    rng = stream(seed, purpose)
    return dict(u=rng.random((periods, 63)), hi=rng.random((periods, 16)), lo=rng.random((periods, 47)))


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def paired(signs):
    """The worlds share what the plan says they share. signs: [..., 4, 64]."""
    s, i, e, l = np.moveaxis(signs, -2, 0)
    gone = np.minimum.accumulate(s, -1) < 0
    ok = np.array_equal(gone, i < 0) and np.array_equal(e[..., -1], l[..., -1])
    ok = ok and all(np.array_equal(s[..., :2], v[..., :2]) for v in (i, e, l)) and bool((signs[..., 0] == 1).all())
    return ok and all((np.diff(v, axis=-1) <= 0).all() for v in (i, e, l))


def records(seeds):
    """64 finished periods per unit: signs [unit, period, world, room], checked against a second construction."""
    d = stack([uniforms(s, 2, m.PERIODS) for s in seeds])
    signs = m.seasons(d["u"], d["hi"], d["lo"], np)
    require(np.array_equal(signs, ref.seasons(d["u"], d["hi"], d["lo"])), "two constructions of the past differ")
    require(paired(signs), "past worlds are not paired")
    return signs


# ---- helpers ----

def keys(seeds, futures):
    return jax.vmap(lambda s: jax.vmap(lambda i: jax.random.fold_in(jax.random.fold_in(jax.random.key(s), 20), i))(
        jnp.arange(futures)))(jnp.asarray(seeds, jnp.uint32))


def part(tree, s):
    return jax.tree.map(lambda a: a[s], tree)


def join(parts):
    return jax.tree.map(lambda *a: np.concatenate(a), *parts)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def close(a, b, audit, name):
    gap = float(np.abs(np.asarray(a, float)-np.asarray(b, float)).max()) if np.size(a) else 0.
    require(gap <= TOLERANCE, f"{name} differs from the reference by {gap}")
    audit["max_error"] = max(audit.get("max_error", 0.), gap)


def check_history(z, seen, own, ready, at, meals, audit, sync=True):
    """Every room of every past, and the state each decision starts from."""
    require(seen["finite"].all(), "invalid step in the past")
    r = ref.history(z, seen, meals, sync=sync)
    require(np.array_equal(r["ready"], ready) and np.array_equal(r["at"], at), "opening differs")
    require(r["worst"] <= TOLERANCE, f"past differs by {r['worst']}")
    s = r["state"]
    for k, a, b in (("weights", own["weights"], s.w), ("trace", own["trace"], s.e), ("base", own["base"], s.r),
                    ("phys", own["phys"], s.gain), ("point", own["point"], s.point), ("body", own["body"], s.b),
                    ("reserve", own["reserve"], s.s)):
        close(a, b, audit, k)
    audit["max_error"] = max(audit["max_error"], r["worst"])
    audit["near"] = audit.get("near", 0)+r["near"]
    audit["choices"] = audit.get("choices", 0)+int((seen["gate"] >= 0).sum()+(seen["side"] >= 0).sum())
    return r


def check_choices(own, lean, record, other, share, coin, got, see, audit):
    """Every rule of every unit in float64. A sign may differ only within 1e-6 of a tie."""
    want, x = ref.decide(own, lean.astype(float), record.astype(float), other.astype(float), share, coin)
    loose = np.min(np.abs([x["delta"], x["update"], x["first_order"]]), 0)[:, None] <= ref.LOOSE
    loose = loose | (np.abs(x["long"]) <= ref.LOOSE) | (np.abs(other@share) <= ref.LOOSE)
    differ = np.stack([want[k] for k in m.RULES], -1) != got
    require(not (differ & ~loose[..., None]).any(), "a decision differs from the reference")
    audit["decisions"] = audit.get("decisions", 0)+int(got.size)
    audit["decisions_split_near_tie"] = audit.get("decisions_split_near_tie", 0)+int(differ.sum())
    for k in ("delta", "update", "first_order"):
        close(see[k], x[k], audit, k)


def state_of(pend):
    life = pend.life
    return dict(weights=life.weights, trace=life.trace, base=life.base, phys=pend.phys, point=pend.point,
                body=life.body, reserve=life.reserve, gate=pend.gate)


past_batch = jax.jit(jax.vmap(m.past))


def openings(z, audit):
    """Live every past, check it, and return the states to decide from."""
    (pend, after), ready, at, seen = jax.device_get(past_batch(z["marks"], z["labels"], z["noise"]))
    own = state_of(pend)
    flat = np.full((len(ready), 3), 1.125)
    r = check_history(z, seen, own, ready, at, lambda t: flat, audit)
    on = jax.device_get(jax.vmap(lambda p, ok: m.start(p, ok, 1.)[0])(pend, ready))
    require(all(np.array_equal(a, b) for a, b in zip(on, after)), "letting the point through is not the untouched path")
    first = part((dict(z), seen), slice(0, CHECKED))
    whole = ref.history(first[0], first[1], lambda t: flat[:CHECKED], sync=False) if audit.pop("from_birth", False) else None
    if whole:
        require(whole["worst"] <= TOLERANCE, f"past from birth differs by {whole['worst']}")
        audit["from_birth_error"] = whole["worst"]
    return pend, own, ready, at, r, whole


# ---- 20: the core ----

@jax.jit
def propose(pend, lean, record, coin):
    share = jnp.asarray(m.fading(m.STANDARD, m.ROOMS, np), jnp.float32)
    other = record[:, jnp.array([1, 0, 3, 2])]
    return jax.vmap(lambda p, l, r, o, c: jax.vmap(lambda a, b: m.decide(m.own_side(p), l.astype(jnp.float32), a, b, share, c))(
        r, o))(pend, lean, record, other, coin)


@jax.jit
def run_core(pend, ready, lean, role, key):
    return jax.vmap(lambda p, ok, l, r, ks: jax.vmap(lambda k: m.summary(m.branches(p, ok, l, r, k)))(ks))(
        pend, ready, lean, role, key)


noise_of = jax.jit(lambda role, key: jax.vmap(lambda r, ks: jax.vmap(lambda k: m.draws(k, m.ROOMS, r)[:3])(ks))(role, key))
noise_block = jax.jit(lambda role, key: jax.vmap(lambda r, ks: jax.vmap(lambda k: m.draws(k, m.BLOCK, r)[:3])(ks))(role, key))


def core(out, report):
    seeds, futures, audit = report["_seeds"], report["futures"], dict(from_birth=True)
    share = m.fading(m.STANDARD, m.ROOMS, np)
    require(np.allclose(share, ref.fading(.1, .8, m.ROOMS), atol=1e-12), "fading formula differs")
    parts, pends, curve, whole = [], [], [], None
    for i in range(0, len(seeds), 1024):
        s = seeds[i:i+1024]
        z = stack([begin(x, 63) for x in s])
        pend, own, ready, at, _, w = openings(z, audit)
        whole = whole or w
        signs = records(s)
        total = signs.sum(1, dtype=np.int16)
        record = total/m.PERIODS
        choice, see = jax.device_get(propose(pend, z["lean"], record.astype(np.float32), z["coin"]))
        see = {k: v[:, 0] if k in ("delta", "update", "first_order") else v for k, v in see.items()}
        check_choices(own, z["lean"], record, record[:, [1, 0, 3, 2]], share, z["coin"], choice, see, audit)
        way = np.where(np.abs(see["delta"]) <= m.TIE, 0, np.sign(see["delta"]))[:, None]
        early = []
        for k in KEEP:                                                   # the same rule given fewer past periods
            ahead = signs[:, :k].sum(1, dtype=np.int16)@share
            early.append(np.where(way*ahead > 0, 1, np.where(way*ahead < 0, 0, z["coin"][:, None])))
        curve.append(np.stack(early, -1).astype(np.int8))
        parts.append(dict(own, seed=s, ready=ready, at=at, lean=z["lean"], role=z["role"], coin=z["coin"],
                          record=total, choice=choice, **{"see_"+k: v for k, v in see.items()}))
        pends.append(pend)
    a, pend, curve = join(parts), join(pends), np.concatenate(curve)
    if out:
        np.savez_compressed(out/"decisions.npz", **a)
        report["decisions"] = dict(sha256=hashlib.sha256((out/"decisions.npz").read_bytes()).hexdigest(),
                                   written_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"))
    print("decisions fixed", {k: v for k, v in audit.items()}, flush=True)
    sums, final, lines, checks = [], [], [], dict(clips=0, dead=0)
    for i in range(0, len(seeds), BATCH):
        s = slice(i, i+BATCH)
        key = keys(seeds[s], futures)
        r = jax.device_get(run_core(part(pend, s), a["ready"][s], a["lean"][s], a["role"][s], key))
        for k, v in r["checks"].items():
            require(v.all(), f"{k} check failed")
        require(paired(r["signs"]), "future worlds are not paired")
        checks["clips"] += int(r["clips"].sum())
        checks["dead"] += int((r["lived"] < m.ROOMS).sum())
        if i == 0:
            report["core_checks"] = checked_core(a, whole, r, key, audit)
            if out:
                n = (slice(0, CHECKED), slice(0, CHECKED_FUTURES))
                np.savez_compressed(out/"checked.npz", **{k: r[k][n] for k in ("signs", "gate", "side")})
        y = r["food"][..., -1]
        sums.append(dict(food=r["food"].sum(1, dtype=np.int32), need=r["need"].mean(1, dtype=float).astype(np.float32),
                         square=((y[:, :, 0]-y[:, :, 1]).astype(np.int64)**2).sum(1), dead=(r["lived"] < 64).sum(1),
                         signs=r["signs"].sum(1, dtype=np.int16), stock=r["stock"].mean(1, dtype=float)))
        final.append(dict(off=y[:, :, 1], gain=y[:, :, 0]-y[:, :, 1], lived=r["lived"].min(2)))
        lines.append(" ".join(map(str, (seeds[s][0], len(seeds[s]), digest(r["signs"], r["gate"], r["side"]),
                                       digest(r["food"], r["need"], r["end"])))))
    a.update(join(sums))
    report["checks"] = dict(audit, **checks, futures=int(len(seeds)*futures))
    if out:
        np.savez_compressed(out/"futures.npz", **join(final))
        np.savez_compressed(out/"units.npz", **{k: v for k, v in a.items() if k != "choice"}, choice=a["choice"])
        (out/"digest.txt").write_text("first_seed units sha256(signs,gate,side) sha256(food,need,end weights)\n"+"\n".join(lines)+"\n")
    report.update(core_table(a, curve, futures))
    report["proceed"] = bool(a["ready"].mean() >= .5)


def checked_core(a, whole, r, key, audit):
    """First units, first futures, every world and both arms, from birth to the last room in float64."""
    n, f = min(CHECKED, len(a["seed"])), min(CHECKED_FUTURES, r["gate"].shape[1])
    x, y, z = (np.asarray(v)[:n, :f].reshape(n*f, *v.shape[2:]) for v in jax.device_get(noise_of(a["role"][:n], key[:n])))
    who, lean = ref.pick(whole["state"], f), np.repeat(a["lean"][:n], f, 0)
    passes = np.repeat(a["ready"][:n], f)
    marks, worst, near = np.array([0, 1, 3, 7, 15, 31, 63]), 0., 0
    for arm in (0, 1):
        for w in range(4):
            food, need, end = ref.follow(who, np.where(passes & (arm == 1), 0., 1.), (.1, .8), x, y, z,
                                         r["signs"][:n, :f, w].reshape(n*f, -1), lean,
                                         r["gate"][:n, :f, arm, w].reshape(n*f, -1), r["side"][:n, :f, arm, w].reshape(n*f, -1))
            near += end.near
            require(np.array_equal(np.cumsum(food, 1)[:, marks]*8, r["food"][:n, :f, arm, w].reshape(n*f, -1)), "food differs")
            worst = max(worst, float(np.abs(np.cumsum(need, 1)[:, marks]-r["need"][:n, :f, arm, w].reshape(n*f, -1)).max()),
                        float(np.abs(end.w-r["end"][:n, :f, arm, w].reshape(n*f, -1)).max()))
    require(worst <= 1e-4, f"a future differs by {worst}")
    return dict(units=n, futures=f, paths=n*f*8, max_error=worst, near=near)


def core_table(a, curve, futures):
    food = a["food"].astype(float)/8/futures                              # [unit, arm, world, mark]
    y = np.moveaxis(food[..., -1], 1, -1)
    rule = {k: a["choice"][..., i] for i, k in enumerate(m.RULES)}
    short = rule["short"][:, 0]
    x, z = st.six(y, short, rule["long"]), st.z_value(6)
    names = ("S short-reverse", "I reverse-short", "E reverse-short", "L short-reverse", "long-short", "long-common")
    low, high = st.resample(x, 6)
    main = [dict(st.describe(x[:, i], z, st.LIMITS[i]), name=names[i], resampled=[float(low[i]), float(high[i])])
            for i in range(6)]
    for r in main:
        r["resampled_verdict"] = st.verdict(dict(lower=r["resampled"][0], upper=r["resampled"][1]), r["limit"])
    base = st.value(y, short)
    table = {}
    for k, c in rule.items():
        g = st.value(y, c)-base
        table[k] = dict(over_short=st.describe(g.mean(1), 1.96), by_world=g.mean(0).tolist(),
                        on=c.mean(0).tolist(), not_short=(c != short[:, None]).mean(0).tolist(),
                        long_minus=st.describe((st.value(y, rule["long"])-st.value(y, c)).mean(1), 1.96))
    s = np.where(short == 1, 1., -1.)
    turn = s[:, None, None]
    steps = {}
    for j, h in enumerate((1, 2, 4, 8, 16, 32, 64)):
        steps[h] = {w: dict(food=st.describe(s*(food[:, 0, i, j]-food[:, 1, i, j]), 1.96),
                            need=st.describe(-s*(a["need"][:, 0, i, j].astype(float)-a["need"][:, 1, i, j]), 1.96))
                    for i, w in enumerate(m.WORLDS)}
    share = m.fading(m.STANDARD, m.ROOMS, np)
    guess = .125*a["see_delta"][:, None]*(a["signs"]/futures@share)      # the formula, given the signs that came
    real, fit = y[..., 0]-y[..., 1], {}
    for i, w in enumerate(m.WORLDS):
        g, r = guess[:, i], real[:, i]
        fit[w] = dict(slope=float((g*r).sum()/(g*g).sum()), correlation=float(np.corrcoef(g, r)[0, 1]),
                      same_sign=float((np.sign(g) == np.sign(r))[a["ready"]].mean()))
    room = food[:, 0, 0, 0]-food[:, 1, 0, 0]-.125*a["see_delta"]*a["ready"]
    groups = {}
    for name, pick in (("toward the rich place", a["see_delta"] > 0), ("away from it", a["see_delta"] < 0)):
        groups[name] = dict(units=int((pick & a["ready"]).sum()),
                            on_minus_off=(real[pick & a["ready"]].mean(0)).tolist())
    truth = np.where(np.array([1, -1, -1, 1]) > 0, short[:, None], 1-short[:, None])
    periods = {k: dict(over_short=float((st.value(y, curve[..., j])-base).mean()),
                       by_world=(st.value(y, curve[..., j])-base).mean(0).tolist(),
                       as_truth=(curve[..., j] == truth).mean(0).tolist()) for j, k in enumerate(KEEP)}
    return dict(main=main, rules=table, steps=steps, fit=fit, groups=groups, periods=periods,
                truth_over_short=float((st.value(y, truth)-base).mean()), size=st.units(x),
                first_room_gap=st.describe(room, 1.96), ready=int(a["ready"].sum()), units=len(short),
                ties=dict(delta=int((np.abs(a["see_delta"]) <= m.TIE).sum()), count=(a["see_count"] == 0).sum(0).tolist()),
                level=dict(food=y.mean(0).tolist(), dead=(a["dead"].sum(0)/len(short)/futures).tolist()),
                mean_abs_delta=float(np.abs(a["see_delta"])[a["ready"]].mean()))


# ---- 20B: the same step, lived by learners that fade differently ----

@jax.jit
def run_fade(pend, ready, lean, role, key):
    def unit(p, ok, l, r, ks):
        signs, o = jax.vmap(lambda k: m.fade(p, ok, l, r, k, jnp.asarray(RATES, jnp.float32)))(ks)
        first = jnp.stack([(o[k][..., 0] == o[k][:, :1, :1, :, 0]).all() for k in ("gate", "food")]).all()
        gain = jnp.cumsum(o["food"][..., 0, :]-o["food"][..., 1, :], -1)
        return dict(food=o["food"].sum((0, -1)), gain=gain.sum(0), signs=signs.astype(jnp.int32).sum(0),
                    square=(gain[..., -1].astype(jnp.float32)**2).sum(0), first=first, finite=o["finite"].all(),
                    dead=(~o["alive"][..., -1]).sum(), clips=o["clips"].sum())
    return jax.vmap(unit)(pend, ready, lean, role, key)


raw_fade = jax.jit(lambda pend, ready, lean, role, key: jax.vmap(lambda p, ok, l, r, ks: jax.vmap(
    lambda k: m.fade(p, ok, l, r, k, jnp.asarray(RATES, jnp.float32)))(ks))(pend, ready, lean, role, key))


def fade(out, report):
    seeds, futures, audit = report["_seeds"], report["futures"], dict(from_birth=True)
    share = np.stack([m.fading(r, m.BLOCK, np) for r in RATES])
    require(np.allclose(share, [ref.fading(*r, m.BLOCK) for r in RATES], atol=1e-12), "fading formula differs")
    parts, pends, whole = [], [], None
    for i in range(0, len(seeds), 1024):
        s = seeds[i:i+1024]
        z = stack([begin(x, 63) for x in s])
        pend, own, ready, at, _, w = openings(z, audit)
        whole = whole or w
        good = np.stack([stream(x, 2).integers(3, 6, m.PERIODS) for x in s])
        signs = m.blocks(good, np)
        require(np.array_equal(signs, ref.blocks(good)), "two constructions of the past differ")
        require(np.array_equal(signs[:, :, 0].sum(-1), signs[:, :, 1].sum(-1)) and (signs[..., -1] == -1).all(),
                "P and Q are not matched")
        total = signs.sum(1, dtype=np.int16)
        see = jax.device_get(jax.jit(jax.vmap(lambda p, l: m.look(m.own_side(p), l.astype(jnp.float32))))(pend, z["lean"]))
        way = np.where(np.abs(see["delta"]) <= m.TIE, 0, np.sign(see["delta"]))
        x64 = ref.decide(own, z["lean"].astype(float), np.ones((len(s), 1, 1)), np.ones((len(s), 1, 1)), np.ones(1), z["coin"])[1]
        close(see["delta"], x64["delta"], audit, "delta")
        require((np.abs(x64["delta"][np.sign(x64["delta"]) != np.sign(see["delta"])]) <= ref.LOOSE).all(), "a decision differs")

        def pick(v):
            return np.where(v > 0, 1, np.where(v < 0, 0, z["coin"].reshape(-1, *[1]*(np.ndim(v)-1)))).astype(np.int8)
        ahead = np.sign(np.einsum("uwh,rh->urw", total.astype(float), share))
        parts.append(dict(own, seed=s, ready=ready, at=at, lean=z["lean"], role=z["role"], coin=z["coin"], record=total,
                          see_delta=see["delta"], see_update=see["update"], short=pick(way),
                          long=pick(way[:, None, None]*ahead), count=pick(way[:, None]*np.sign(total.sum(-1))),
                          update_long=pick(np.sign(see["update"])[:, None, None]*ahead)))
        pends.append(pend)
    a, pend = join(parts), join(pends)
    if out:
        np.savez_compressed(out/"decisions.npz", **a)
        report["decisions"] = dict(sha256=hashlib.sha256((out/"decisions.npz").read_bytes()).hexdigest(),
                                   written_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"))
    print("decisions fixed", {k: v for k, v in audit.items()}, flush=True)
    sums, checks = [], dict(clips=0, dead=0)
    for i in range(0, len(seeds), 32):
        s = slice(i, i+32)
        key = keys(seeds[s], futures)
        r = jax.device_get(run_fade(part(pend, s), a["ready"][s], a["lean"][s], a["role"][s], key))
        require(r["finite"].all() and r["first"].all(), "invalid step, or the first room is not shared")
        checks["clips"] += int(r["clips"].sum())
        checks["dead"] += int(r["dead"].sum())
        sums.append({k: r[k] for k in ("food", "gain", "signs", "square")})
    n, f = min(CHECKED, len(seeds)), min(CHECKED_FUTURES, futures)
    s, key = slice(0, n), keys(seeds[:n], f)
    signs, r = jax.device_get(raw_fade(part(pend, s), a["ready"][s], a["lean"][s], a["role"][s], key))
    report["fade_checks"] = checked_fade(a, whole, signs, r, key, n, f)
    a.update(join(sums))
    report["checks"] = dict(audit, **checks, futures=int(len(seeds)*futures))
    if out:
        np.savez_compressed(out/"units.npz", **a)
        np.savez_compressed(out/"checked.npz", signs=signs, gate=r["gate"], side=r["side"], food=r["food"].astype(np.int8))
    report.update(fade_table(a, share, futures))
    report["proceed"] = bool(a["ready"].mean() >= .5)


def checked_fade(a, whole, signs, r, key, n, f):
    x, y, z = (np.asarray(v).reshape(n*f, *v.shape[2:]) for v in jax.device_get(noise_block(a["role"][:n], key)))
    who, lean, ok = ref.pick(whole["state"], f), np.repeat(a["lean"][:n], f, 0), np.repeat(a["ready"][:n], f)
    worst, near = 0., 0
    for i, rate in enumerate(RATES):
        for w in range(2):
            for arm in (0, 1):
                g = {k: r[k][:, :, i, w, arm].reshape(n*f, *r[k].shape[5:]) for k in ("gate", "side", "food", "need", "weights")}
                food, need, end = ref.follow(who, np.where(ok & (arm == 1), 0., 1.), rate, x, y, z,
                                             signs[:, :, w].reshape(n*f, -1), lean, g["gate"], g["side"])
                require(np.array_equal(food*8, g["food"]), "food differs")
                worst = max(worst, float(np.abs(need-g["need"]).max()), float(np.abs(end.w-g["weights"][:, -1]).max()))
                near += end.near
    require(worst <= 1e-4, f"a future differs by {worst}")
    return dict(units=n, futures=f, paths=n*f*24, max_error=worst, near=near)


def fade_table(a, share, futures):
    y = np.moveaxis(a["food"].astype(float)/8/futures, 3, -1)              # [unit, rate, world, arm]
    z = st.z_value(6)
    x = st.fade_columns(y[:, :2], a["short"], a["long"][:, :2])
    names = ("fading P short-reverse", "lasting P reverse-short", "fading Q reverse-short",
             "fading: own fade - best shared by P and Q", "P: own fade - best shared by both learners")
    main = [dict(st.describe(x[:, i], z, 0.), name=names[i]) for i in range(5)]
    s = np.where(a["short"] == 1, 1., -1.)
    gain = s[:, None, None]*(y[..., 0]-y[..., 1])
    d = np.where(a["ready"], a["see_delta"], 0.)
    even = m.blocks(np.array([3, 4, 5]), np).mean(0)
    theory = np.einsum("wh,rh->rw", even, share)
    fit = st.fit(gain, d, theory, z)
    curve = np.einsum("u,urwh->rwh", s, a["gain"].astype(float))/8/futures/len(s)
    base = st.value(y[:, 1], a["short"])
    rules = dict(short=a["short"][:, None].repeat(2, 1), count=a["count"], own_fade=a["long"][:, 1], other_fade=a["long"][:, 0],
                 update_own_fade=a["update_long"][:, 1])
    table = {k: dict(over_short=st.describe((st.value(y[:, 1], c)-base).mean(1), 1.96),
                     by_world=(st.value(y[:, 1], c)-base).mean(0).tolist(), on=c.mean(0).tolist()) for k, c in rules.items()}
    return dict(main=main, B6=dict(rows=fit, verdict="support" if all(r["inside"] for r in fit) else "miss"),
                rates=RATES, theory=theory.tolist(), gain_by_room=curve.tolist(), fading_rules=table, ready=int(a["ready"].sum()),
                units=len(s), mean_abs_delta=float(np.abs(d[a["ready"]]).mean()), gain_mean=gain.mean(0).tolist())


# ---- 20C: one number kept from the individual's own life ----

@jax.jit
def run_lives(marks, labels, noise, signs, leans):
    one = jax.vmap(m.remember, (None, None, None, 0, None))                # four worlds, same draws
    return jax.vmap(one)(marks, labels, noise, signs, leans)


@jax.jit
def run_home(pends, ready, lean, role, key):
    def unit(p, ok, l, r, ks):
        signs, o = jax.vmap(lambda k: m.home(p, ok, l, r, k))(ks)          # [future, world, arm, room]
        return dict(food=o["food"].sum(-1).astype(jnp.int16), need=o["need"].sum(-1).mean(0), finite=o["finite"].all(),
                    dead=(~o["alive"][..., -1]).sum(0), clips=o["clips"].sum(), signs=signs)
    return jax.vmap(unit)(pends, ready, lean, role, key)


raw_home = jax.jit(lambda pends, ready, lean, role, key: jax.vmap(lambda p, ok, l, r, ks: jax.vmap(
    lambda k: m.home(p, ok, l, r, k))(ks))(pends, ready, lean, role, key))


def tally(out, report):
    seeds, futures, audit = report["_seeds"], report["futures"], dict(from_birth=False)
    share, total_rooms = m.fading(m.STANDARD, m.ROOMS, np), LIVED*m.ROOMS+63
    parts, pends, kept = [], [], None
    for i in range(0, len(seeds), 512):
        s = seeds[i:i+512]
        z = stack([begin(x, total_rooms) for x in s])
        d = stack([dict(uniforms(x, 4, LIVED), leans=np.stack([np.int32([1, 0, -1])[p] for p in (
            stream(x, 5).permuted(np.tile(np.arange(3), (LIVED, 1)), axis=1))])) for x in s])
        signs = m.seasons(d["u"], d["hi"], d["lo"], np)                    # [unit, period, world, room]
        require(paired(signs) and np.array_equal(signs, ref.seasons(d["u"], d["hi"], d["lo"])), "lived worlds are not paired")
        signs = np.moveaxis(signs, 2, 1)
        (pend, after), ready, at, seen, note = jax.device_get(run_lives(z["marks"], z["labels"], z["noise"], signs, d["leans"]))
        n = len(s)

        def flat(v):
            return np.repeat(v, 4, 0)
        lives = {k: flat(z[k]) for k in ("marks", "labels", "noise")}
        sf, lf = signs.reshape(n*4, LIVED, 64), flat(d["leans"])
        four = {k: v.reshape(n*4, *v.shape[2:]) for k, v in seen.items()}

        def meals(t):
            if t >= LIVED*64:
                return np.full((n*4, 3), 1.125)
            return 1.125+.125*sf[:, t//64, t % 64, None]*lf[:, t//64]
        own = {k: v.reshape(n*4, *v.shape[2:]) for k, v in state_of(pend).items()}
        r = check_history(lives, four, own, ready.reshape(-1), at.reshape(-1), meals, audit)
        gate = four["gate"][:, :LIVED*64].reshape(n*4, LIVED, 64)
        shown = np.take_along_axis(lf, np.maximum(gate, 0), 2)*(gate >= 0)
        mine = (r["note"][:, :LIVED*64].reshape(n*4, LIVED, 64)*shown).reshape(note.shape)
        require(np.array_equal(mine, note), "the tally differs from the reference")
        require(np.array_equal(note, np.where(note != 0, signs, 0)), "the tally saw something that was not there")
        if i == 0:
            kept = r["state"]
        see = jax.device_get(jax.jit(jax.vmap(lambda p, l: jax.vmap(lambda q: m.look(m.own_side(q), l.astype(jnp.float32)))(p)))(
            pend, z["lean"]))
        x64 = ref.decide(own, flat(z["lean"]).astype(float), np.ones((n*4, 1, 1)), np.ones((n*4, 1, 1)), np.ones(1), flat(z["coin"]))[1]
        close(see["delta"].reshape(-1), x64["delta"], audit, "delta")
        apart = np.sign(x64["delta"]) != np.sign(see["delta"].reshape(-1))
        require((np.abs(x64["delta"][apart]) <= ref.LOOSE).all(), "a decision differs")
        past = records(s).sum(1, dtype=np.int16)                            # the researcher's 64 periods
        counts = np.cumsum(note.sum(-1, dtype=np.int32), -1)
        numbers = dict({f"tally{k}": counts[..., k-1] for k in (1, 2, 4, 8)}, archive=past@share, weighted=(note.sum(2)@share),
                       swapped=counts[:, [1, 0, 3, 2], -1], archive_count=past.sum(-1))
        way = np.where(np.abs(see["delta"]) <= m.TIE, 0, np.sign(see["delta"]))
        pick = lambda v: np.where(v > 0, 1, np.where(v < 0, 0, z["coin"][:, None])).astype(np.int8)
        parts.append(dict(state_of(pend), seed=s, ready=ready, at=at, lean=z["lean"], role=z["role"], coin=z["coin"],
                          see_delta=see["delta"], see_update=see["update"], notes=note.sum(-1).astype(np.int8),
                          looked=(note != 0).sum((-1, -2)).astype(np.int16), archive=past, short=pick(way),
                          **{"pick_"+k: pick(way*np.sign(v)) for k, v in numbers.items()},
                          **{"num_"+k: np.asarray(v, np.float32) for k, v in numbers.items()}))
        pends.append(pend)
    a, pend = join(parts), join(pends)
    if out:
        np.savez_compressed(out/"decisions.npz", **a)
        report["decisions"] = dict(sha256=hashlib.sha256((out/"decisions.npz").read_bytes()).hexdigest(),
                                   written_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"))
    print("decisions fixed", {k: v for k, v in audit.items()}, flush=True)
    sums, checks = [], dict(clips=0, dead=0)
    for i in range(0, len(seeds), 64):
        s = slice(i, i+64)
        r = jax.device_get(run_home(part(pend, s), a["ready"][s], a["lean"][s], a["role"][s], keys(seeds[s], futures)))
        require(r["finite"].all() and paired(r["signs"]), "invalid step or unpaired futures")
        checks["clips"] += int(r["clips"].sum())
        checks["dead"] += int(r["dead"].sum())
        sums.append(dict(food=r["food"].sum(1, dtype=np.int32), need=r["need"], dead=r["dead"].astype(np.int16)))
    n, f = min(CHECKED, len(seeds)), min(CHECKED_FUTURES, futures)
    s, key = slice(0, n), keys(seeds[:n], f)
    signs, r = jax.device_get(raw_home(part(pend, s), a["ready"][s], a["lean"][s], a["role"][s], key))
    report["tally_checks"] = checked_tally(a, kept, signs, r, key, n, f)
    a.update(join(sums))
    report["checks"] = dict(audit, **checks, futures=int(len(seeds)*futures))
    if out:
        np.savez_compressed(out/"units.npz", **a)
        np.savez_compressed(out/"checked.npz", signs=signs, gate=r["gate"], side=r["side"])
    report.update(tally_table(a, futures))
    report["proceed"] = bool(a["ready"].mean() >= .5)


def checked_tally(a, kept, signs, r, key, n, f):
    x, y, z = (np.asarray(v).reshape(n*f, *v.shape[2:]) for v in jax.device_get(noise_of(a["role"][:n], key)))
    lean, worst, near = np.repeat(a["lean"][:n], f, 0), 0., 0
    for w in range(4):
        who, ok = ref.pick(kept, f, np.arange(n)*4+w), np.repeat(a["ready"][:n, w], f)
        for arm in (0, 1):
            g = {k: r[k][:, :, w, arm].reshape(n*f, *r[k].shape[4:]) for k in ("gate", "side", "food", "need", "weights")}
            food, need, end = ref.follow(who, np.where(ok & (arm == 1), 0., 1.), (.1, .8), x, y, z,
                                         signs[:, :, w].reshape(n*f, -1), lean, g["gate"], g["side"])
            require(np.array_equal(food*8, g["food"]), "food differs")
            worst = max(worst, float(np.abs(need-g["need"]).max()), float(np.abs(end.w-g["weights"][:, -1]).max()))
            near += end.near
    require(worst <= 1e-4, f"a future differs by {worst}")
    return dict(units=n, futures=f, paths=n*f*8, max_error=worst, near=near)


def tally_table(a, futures):
    y = a["food"].astype(float)/8/futures                                  # [unit, world, arm]
    z, base = st.z_value(4), st.value(y, a["short"])
    over = {k[5:]: st.value(y, a[k])-base for k in a if k.startswith("pick_")}
    c1 = over["tally8"].mean(1)
    c2 = (over["tally8"]-over["swapped"])[:, 2:].mean(1)
    c4 = (over["tally2"]-over["tally1"]).mean(1)
    c3 = st.ratio(c1, over["archive"].mean(1), z)
    back = st.describe(c4, z)
    main = dict(C1=st.describe(c1, z, .005), C2=st.describe(c2, z, .005), C3=dict(c3, limit=.8, verdict=st.verdict(c3, .8)),
                C4=dict(back, limit=0., verdict="support" if back["upper"] < 0 else "reject" if back["lower"] > 0 else "hold"))
    right = np.array([1, -1, -1, 1])
    truth = np.where(right > 0, a["short"], 1-a["short"])
    rules = {k: dict(over_short=st.describe(v.mean(1), 1.96), by_world=v.mean(0).tolist(),
                     right_sign=(np.sign(a["num_"+k]) == right).mean(0).tolist()) for k, v in over.items()}
    gap = st.value(y, a["short"])-st.value(y, 1-a["short"])
    return dict(main=main, rules=rules, truth_over_short=float((st.value(y, truth)-base).mean()),
                short_minus_reverse=[st.describe(gap[:, w], 1.96) for w in range(4)], ready=a["ready"].sum(0).tolist(),
                units=len(y), looked=float(a["looked"].mean()/LIVED/64),
                dead=(a["dead"].sum((0, 2))/len(y)/futures/2).tolist())


# ---- running ----

def seed_check():
    new = [(b*10**6, b*10**6+32768) for p in BASE.values() for b in p]
    with (ROOT/"runs/registry.csv").open(newline="") as stream_:
        old = {int(b) for r in csv.DictReader(stream_) if not r["exp_id"].startswith("exp20")
               for b in re.findall(r"\d{6,}", r["seed"])}
    require(all(b <= o or o+100_000 <= a for a, b in new for o in old), "seed range already used")
    return dict(ranges=new, past_starts=len(old))


def confirm_units(name):
    if name != "core":
        return UNITS[name][2]
    return json.loads((ARCHIVE/"core/dev/summary.json").read_text())["size"]["units"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=tuple(STUDY), required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="eight units, print shapes and peak VRAM, save nothing")
    group.add_argument("--stage", choices=STAGES)
    opts = parser.parse_args()
    name, stage = opts.part, "smoke" if opts.dry_run else opts.stage
    j = STAGES.index(stage)
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")
    n = confirm_units(name) if stage == "confirm" else UNITS[name][j]
    base = BASE[name][j]*10**6

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"]/2**20, 2)
    report = dict(study=STUDY[name], part=name, stage=stage, dtype="float32", tf32_disabled=True, jax=jax.__version__,
                  numpy=np.__version__, device=device.device_kind, seed_base=base, units=n, futures=FUTURES[name][j],
                  god_experiment=True, plan_commit=PLAN_COMMIT, status="failed",
                  intervention=dict(core="copies only: one point blocked or passed; records of past periods made by the researcher",
                                    fade="copies only: one point blocked or passed, then other learning constants for 12 rooms",
                                    tally="copies only: one point blocked or passed; the individual keeps one number")[name])
    work = dict(core=core, fade=fade, tally=tally)[name]
    if opts.dry_run:
        base = 700_600_000+100_000*list(STUDY).index(name)                  # outside every planned range
        report["_seeds"] = base+np.arange(n)
        work(None, report)
        print(json.dumps({k: v for k, v in report.items() if k in ("checks", "core_checks", "fade_checks", "tally_checks")}))
        print("dry-run peak MiB", peak())
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    report["seeds"] = seed_check()
    proof = None
    if stage == "confirm":
        tag = f"exp20{name}_confirm"
        require(not list((ROOT/"runs").glob(tag+"_*")) and not (ARCHIVE/name/"confirm").exists()
                and tag not in (ROOT/"runs/registry.csv").read_text(), "the confirmation has already been attempted")
        dev = json.loads((ARCHIVE/name/"dev/summary.json").read_text())
        require(dev["status"] == "ok" and dev["proceed"], "development does not allow the confirmation")
        report["development"] = dict(exp_id=dev["exp_id"], git_commit=dev["git_commit"])
        blob = hashlib.sha256((ROOT/PLAN).read_bytes()).hexdigest()
        proof = receipt.verify(ROOT, PLAN, PLAN_COMMIT, blob, ref=REF)
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp20{name}_{stage}_%Y%m%d_%H%M%S")
    sha = git("rev-parse", "HEAD")
    require(proof is None or proof["execution"]["after"] == sha, "HEAD moved")
    out = ROOT/"runs"/eid
    out.mkdir(exist_ok=False)
    begun, stamp = time.perf_counter(), now.isoformat(timespec="seconds")
    report.update(exp_id=eid, git_commit=sha, timestamp=stamp,
                  started_utc=now.astimezone(dt.timezone.utc).isoformat(timespec="seconds"), receipt=proof)
    print(eid, sha, flush=True)
    try:
        (out/"prediction.md").write_text((ROOT/PLAN).read_text()+"\n---\n\n"+(ROOT/NOTES).read_text()+"\n---\n\n実行前の設定\n\n```json\n"
            + json.dumps({k: v for k, v in report.items() if k != "status"}, indent=2, ensure_ascii=False)+"\n```\n")
        report["_seeds"] = base+np.arange(n)
        work(out, report)
        report["status"] = "ok"
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc())
        raise
    finally:
        report.pop("_seeds", None)
        seconds, vram = round(time.perf_counter()-begun, 4), peak()
        rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 2)
        report.update(duration_sec=seconds, peak_vram_mib=vram, peak_rss_mib=rss)
        (out/"summary.json").write_text(json.dumps(report, allow_nan=False, indent=1)+"\n")
        with (ROOT/"runs/registry.csv").open("a", newline="") as stream_:
            fcntl.flock(stream_, fcntl.LOCK_EX)
            csv.writer(stream_, lineterminator="\n").writerow([
                eid, stamp, sha[:7], f"exp20{name}_jax", report["status"], f"unit={base}+i (N={n}; {FUTURES[name][j]} futures)",
                "float32", True, vram, seconds, f"god_experiment;host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"])
        print("seconds", seconds, "vram", vram, "rss", rss, report["status"], flush=True)


if __name__ == "__main__":
    main()
