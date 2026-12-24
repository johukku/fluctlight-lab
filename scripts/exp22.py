"""Phase 1 experiment 22 (part main), 22B (part extend) and the second look at 21C (part recheck). Run on Linux via scripts/run_jax.sh."""
import argparse
import csv
import datetime as dt
import fcntl
import functools
import hashlib
import itertools
import json
import re
import resource
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from exp05_forager import ROOT, git
from exp20 import begin, digest, join, part, rooms, stack, stream
from exp21 import fate, ground, lives_of, walk
from fluctlight import anomaly_reference as ref21, anomaly_worlds as aw, checking_reference as ref, checking_stats as st, receipt
from fluctlight.models import anomaly as m21, checking as m
from fluctlight.nutrient_stats import require

PLAN, NOTES = "docs/experiments/phase1-when-to-check.md", "docs/experiments/phase1-when-to-check-execution.md"
PLAN_COMMIT = "77660a0a5a8ea877e80aa803fa7371df0f116f0e"
REF = "refs/heads/claude/phase1-when-to-check"
ARCHIVE = ROOT/"docs/results/when-to-check"
STUDY = dict(main="22", recheck="21C again", extend="22B")
BASE = dict(main=(221, 222, 223), recheck=(224, 225, 226), extend=(227, 228, 229))
UNITS = dict(main=(8, 1024, None), recheck=(8, 1024, 8192), extend=(8, 1024, 8192))      # main confirm: from development
STAGES = ("smoke", "dev", "confirm")
CHECKED, BATCH, SIDE, SHOWN = 64, 32, 1024, 8               # SIDE: units with the further looks of 22; SHOWN: batch that keeps every room
DAY = dict(main=(64, 8, 64), extend=(16, 12, 256))          # rooms in a day, rooms at one entrance, days in a life
FUTURES, FIRST = 16, 8192                                   # per layout, mirror and sign; units that live under every condition
COPIED, PRICES = 4096, np.arange(9)/16                      # 22B: units copied at half life, prices tried on them
LAYOUTS = np.int32([[1, 0, -1], [-1, 1, 0], [0, -1, 1]])


# ---- ways of living ----

def fixed(*c, **k):
    return m.way(mode=m.TABLE, table=c, **k)


RULES = {**{"buy_"+"".join(map(str, c)): fixed(*c) for c in itertools.product((0, 1), repeat=3)},
         **{f"hungry_{v}": m.way(mode=m.HUNGRY, limit=v) for v in (3, 5, 8)},
         **{f"unsure_{int(100*v)}": m.way(mode=m.DOUBT, limit=v) for v in (.4, .5, .7)},
         **{f"rate_{int(100*v)}": fixed(v, v, v) for v in (.25, .5, .75)}}
NEVER, ALWAYS = "buy_000", "buy_111"
LIVES = dict(own=m.way(), **RULES, own_cut=m.way(beta=0.), never_cut=fixed(0, 0, 0, beta=0.), always_cut=fixed(1, 1, 1, beta=0.),
             own_rich=m.way(stock=300.), never_rich=fixed(0, 0, 0, stock=300.), always_rich=fixed(1, 1, 1, stock=300.))
MORNING = dict(gain=2., own_cue=1., night_gate=1., beta=0.)
LEARN = dict(trace={}, reflect=dict(night_pay=1.), surprise=dict(surprise=.05), progress=dict(progress=.5))
EXTEND = {("never", 1): fixed(0, 0, 0, **MORNING)}
for cue_ in (1, 0):
    c_ = dict(MORNING, useful=float(cue_))
    EXTEND.update({("always", cue_): fixed(1, 1, 1, **c_), ("coin", cue_): fixed(.5, .5, .5, **c_)})
    EXTEND.update({(k, cue_): m.way(**c_, **v) for k, v in LEARN.items()})
    EXTEND.update({(k+"_point", cue_): m.way(**dict(c_, beta=.5), **v) for k, v in LEARN.items()})
RECHECK = tuple((k, p) for p in (1, 0) for k in ("plain", "latest", "own", "sham", "today"))


# ---- draws made before any decision: NumPy, one stream per unit and purpose ----

def draw(seeds, name):
    per, _, days = DAY[name]
    z = stack([dict(begin(s, per*days), leans=ground(s, 4, days), pay=stream(s, 20).logistic(size=days).astype(np.float32),
                    coins=np.int32(stream(s, 21).integers(0, 2, days)*2-1)) for s in seeds])
    return z, walk(stack([fate(s, 2, days) for s in seeds])).astype(np.int32)


def tomorrow(seeds, roles, groups, upto):
    """What the copies meet: [unit, group, future, room]; a group is a layout (22B) or a mirror and a layout (22)."""
    shape, out = (groups, FUTURES), []
    for s, role in zip(seeds, roles):
        r = rooms(stream(s, 22), groups*FUTURES*upto, role)
        rng = stream(s, 23)
        out.append(dict({k: v.reshape(*shape, upto, *v.shape[1:]) for k, v in r.items()},
                        pay=rng.logistic(size=shape).astype(np.float32), coins=np.int32(rng.integers(0, 2, shape)*2-1)))
    return stack(out)


# ---- on the device ----

DRAWS = ("marks", "labels", "noise", "pay", "coins")


@functools.partial(jax.jit, static_argnums=(4, 5))
def run_lives(z, signs, leans, ways, name, full):
    """[unit, world, condition]"""
    per, lock, days = DAY[name]
    one = lambda z, s, l, w: m.lifetime(z, s, l, w, per, lock, days//2, full)
    return jax.vmap(jax.vmap(jax.vmap(one, (None, None, None, 0)), (None, 0, None, None)), (0, 0, 0, None))(z, signs, leans, ways)


@functools.partial(jax.jit, static_argnums=(3, 4, 5))
def run_copies(kept, w_, z, upto, real, trail):
    """22. kept: [unit, world]; z: [unit, 2 mirrors x 3 layouts, future]. Returns [unit, world, shape, mirror, sign (older again, newer), branch]."""
    arms = m.branches()

    def one(kept, kind, mirror, again, b, lean, a):
        return m.morning(m.copy_of(kept, jnp.asarray(m.ENDS)[kind]*mirror, real), (*a, lean, mirror*again), w_, b, *DAY["main"][:2], upto, trail)
    many = jax.vmap(jax.vmap(one, (None,)*6+(0,)), (None,)*5+(0, 0))                       # layout, future
    many = jax.vmap(jax.vmap(many, (None,)*4+(0, None, None)), (None,)*3+(0,)+(None,)*3)   # sign, branch

    def group(kept, kind, mirror, z):
        r = many(kept, kind, mirror, jnp.array([1, -1]), arms, jnp.asarray(LAYOUTS), tuple(z[k] for k in DRAWS))
        if trail:
            return r
        own = r["paid"][:, 0]                               # the free choice is one of the two forced ones, to the bit
        same = jax.tree.map(lambda v: (v[:, 0] == jnp.where(own.reshape(own.shape+(1,)*(v.ndim-4)), v[:, 1], v[:, 2])).all(), r)
        mean = lambda v: v.astype(jnp.float32).mean((2, 3))
        return dict(locked=r["locked"].sum((2, 3)), later=r["later"].sum((2, 3)), paid=r["paid"].sum((2, 3)), dead=(~r["lived"]).sum((2, 3)),
                    old=(r["went"]*mirror).sum((2, 3)), old_mean=mean(r["lean"])*mirror, moved=r["moved"][:, 1:3, ..., kind].mean((2, 3)),
                    spent=mean(r["spent"]), ok=r["ok"].all() & jax.tree.reduce(jnp.logical_and, same))

    def unit(kept, z):
        by = jax.tree.map(lambda v: v.reshape(2, 3, *v.shape[1:]), z)
        mirrors = jax.vmap(group, (None, None, 0, 0))
        return jax.vmap(jax.vmap(mirrors, (None, 0, None, None)), (0, None, None, None))(kept, jnp.array([1, 2]), jnp.array([1, -1]), by)
    return jax.vmap(unit)(kept, z)


@jax.jit
def run_prices(kept, ways, z):
    """22B. kept: [unit, world, way]. Buying and passing by at every price, both signs. [unit, world, way, price, sign, arm]"""
    per, lock, _ = DAY["extend"]
    arms = m.branches(("buy", "skip"))

    def one(kept, w_, price, z):
        def go(sign, b, lean, a):
            return m.morning(m.copy_of(kept, kept["past"], level=True), (*a, lean, sign), dict(w_, price=price), b, per, lock, per)
        many = jax.vmap(jax.vmap(go, (None, None, None, 0)), (None, None, 0, 0))
        r = jax.vmap(jax.vmap(many, (None, 0, None, None)), (0, None, None, None))(jnp.array([1, -1]), arms, jnp.asarray(LAYOUTS), tuple(z[k] for k in DRAWS))
        return dict(locked=r["locked"].sum((2, 3)), later=r["later"].sum((2, 3)), moved=r["moved"][..., m.kind_of(kept["past"])].mean((2, 3)), paid=r["paid"].sum((2, 3)),
                    dead=(~r["lived"]).sum((2, 3)), ok=r["ok"].all())
    price = jax.vmap(one, (None, None, 0, None))
    way = jax.vmap(price, (0, 0, None, None))
    return jax.vmap(jax.vmap(way, (0, None, None, None)), (0, None, None, 0))(kept, ways, jnp.asarray(PRICES, jnp.float32), z)


@jax.jit
def run_recheck(x, y, z, signs, other, leans, uses, passed):
    one = lambda x, y, z, s, o, l, w, u, p: m21.ledger(*m21.spend(m21.newborn(w), x, y, z, s, o, l, w, u, 1, passed=p))
    cond = jax.vmap(one, (None,)*7+(0, 0))
    return jax.vmap(jax.vmap(cond, (None, None, None, 0, 0, None, 0, None, None)), (0,)*6+(None,)*3)(x, y, z, signs, other, leans, jnp.arange(3), uses, passed)


@jax.jit
def run_recheck_shown(x, y, z, signs, other, leans, uses, passed):
    def one(x, y, z, s, o, l, w, u, p):
        end, out = m21.spend(m21.newborn(w), x, y, z, s, o, l, w, u, 1, True, p)
        state = out.pop("state")[15::16]
        return dict(m21.ledger(end, out), all_gate=out["gate"], all_side=out["side"], state=state)
    cond = jax.vmap(one, (None,)*7+(0, 0))
    return jax.vmap(jax.vmap(cond, (None, None, None, 0, 0, None, 0, None, None)), (0,)*6+(None,)*3)(x, y, z, signs, other, leans, jnp.arange(3), uses, passed)


def stamp_lives(r):
    return digest(r["food"], r["paid"], r["alive"], r["end"]["w"])


def stamp_copies(r):
    return digest(r["locked"], r["paid"], r["old"])


def stamp_prices(r):
    return digest(r["locked"], r["paid"])


def stamp_recheck(r):
    return digest(r["food"], r["lived"], r["weights"])


# ---- lives of 22 and 22B ----

def chunks(n):
    """The first units keep every room, so that the lives that are checked are the lives that are used."""
    head = min(CHECKED, n)
    return [(i, min(i+SHOWN, head), True) for i in range(0, head, SHOWN)]+[(i, min(i+BATCH, n), False) for i in range(head, n, BATCH)]


def balance(r, ways):
    """Food in, cost out and stock, for whoever is alive at the end."""
    left = r["end"]["body"].astype(float)+r["end"]["reserve"]
    start = 8.+np.array([w["stock"] for w in ways])
    paid = r["paid"].sum(-1)*np.array([w["price"] for w in ways])
    gone = r["food"].astype(int).sum(-1)/8-r["rooms"]*1.125-paid+start-left
    live = r["alive"][..., -1]
    require(np.array_equal(gone[live], 0*gone[live]), "food in, cost out and stock do not balance")


def again(seeds, name, ways, parts, at, audit):
    """The units checked room by room, once more in the compiled shape that all others use. Rounding may part a life at a near tie."""
    if len(seeds) < BATCH:
        return
    z, signs = draw(seeds[:BATCH], name)
    r = jax.device_get(run_lives({k: z[k] for k in DRAWS}, signs, z["leans"], m.stack(ways), name, False))
    st.sound(r, DAY[name][0])
    b, a = totals(r, ways), {k: np.concatenate([p[k] for p in parts])[:BATCH][:, :, at] for k in ("food", "paid", "last")}
    apart = np.any([a[k] != b[k] for k in a], 0)
    audit.update(again=audit.get("again", 0)+apart.size, again_apart=audit.get("again_apart", 0)+int(apart.sum()))
    require(apart.mean() <= .02, f"{int(apart.sum())} of {apart.size} lives change with the size of the batch")


def live(seeds, name, ways, full, audit, save=None):
    z, signs = draw(seeds, name)
    put = {k: z[k] for k in DRAWS}
    r = jax.device_get(run_lives(put, signs, z["leans"], m.stack(ways), name, full))
    require(r["ok"].all(), "invalid step in a life")
    on = st.sound(r, DAY[name][0])
    balance(r, ways)
    audit["clips"] = audit.get("clips", 0)+int(r["clips"].sum())
    if full:
        per, lock, _ = DAY[name]
        n, c = len(seeds), len(ways)
        flat = lambda v: v.reshape(n*3*c, *v.shape[3:])
        rep = lambda v: np.repeat(v, 3*c, 0)
        q = ref.lifetimes({k: rep(z[k]) for k in (*DRAWS, "leans")}, np.repeat(signs.reshape(n*3, -1), c, 0),
                          {k: np.tile(v, (n*3, *[1]*(v.ndim-1))) for k, v in m.stack(ways).items()},
                          dict(gate=flat(r["all_gate"]), side=flat(r["all_side"]), paid=flat(r["all_paid"]), state=flat(r["state"])), per, lock)
        require(q["worst"] <= 1e-3, f"sixteen rooms differ by {q['worst']}")
        require(np.array_equal(q["food"]*8, flat(r["food"])) and np.array_equal(q["alive"], flat(r["alive"])), "a life differs from the reference")
        every = {k: r["all_"+k].reshape(*on.shape, per) for k in ("gate", "paid")}
        require(np.array_equal(every["gate"][..., 0] >= 0, on) and np.array_equal(every["paid"][..., 0], r["paid"]) and not every["paid"][..., 1:].any(),
                "the days differ from the rooms")
        ok = q["alive"][:, -1]
        for k, mine in dict(theta=q["me"].th, says=q["me"].says, visits=q["me"].k, heard=q["me"].heard, past=q["me"].past).items():
            require(np.abs(flat(r["end"][k])[ok]-mine[ok]).max(initial=0) <= 1e-4, f"the end differs in {k}")
        audit.update(lives=audit.get("lives", 0)+n*3*c, rooms16_error=max(audit.get("rooms16_error", 0.), q["worst"]), near=audit.get("near", 0)+q["near"])
        if save is not None:
            save.update({k: r["all_"+k][:2] for k in ("gate", "side", "paid")})
    return z, signs, r


def totals(r, ways):
    price = np.array([w["price"] for w in ways])
    paid = r["paid"].sum(-1)
    return dict(food=r["food"].astype(int).sum(-1).astype(np.int32), paid=paid.astype(np.int16), last=r["alive"].sum(-1).astype(np.int16),
                net=r["food"].astype(int).sum(-1)/8-price*paid)


def story(name, a, ways, names):
    """Plain description of every condition."""
    days, out = DAY[name][2], {}
    for j, k in enumerate(names):
        net, last = a["net"][:, :, j], a["last"][:, :, j]
        out["|".join(map(str, k)) if isinstance(k, tuple) else k] = dict(
            net=st.describe(net.mean(1), 1.96), by_world=net.mean(0).tolist(), food=float(a["food"][:, :, j].mean()/8),
            alive=(last == days).mean(0).tolist(), paid=float(a["paid"][:, :, j].sum()/np.maximum(1, a["last"][:, :, j].sum())),
            weight=a["weight"][:, :, j].mean(0).tolist())
    return out


# ---- 22 ----

def conditions(stage):
    """The lives of the first units, those of all others, and the rule chosen in development."""
    if stage != "confirm":
        return LIVES, LIVES, None
    dev = json.loads((ARCHIVE/"main/dev/summary.json").read_text())
    best, spend = dev["best_rule"], dev["spending"]
    keep = (NEVER, ALWAYS, "buy_001", "own_cut", "never_cut", "always_cut", "own_rich", "never_rich", "always_rich")
    every = dict(own=LIVES["own"], best=RULES[best], **{k: LIVES[k] for k in keep}, random=fixed(spend, spend, spend))
    return every, {k: every[k] for k in ("own", "best")}, best


def scored(r, older, price=.25):
    """Net gain in the fixed rooms, [unit, world, shape, branch], and the share that went to the new side when passing by."""
    n = 3*FUTURES
    p = np.stack([older, 1-older], -1)[None, :, :, None, :, None]        # [., world, shape, mirror, sign, branch]
    cost = np.where(np.arange(6) == st.FREE, 0., price)*r["paid"]/n
    y = ((r["locked"]/8/n-cost)*p).sum(4).mean(3)
    want = ((8*(1.125+.125*np.array([1, -1])[:, None]*r["old_mean"])-cost)*p).sum(4).mean(3)
    new = -(r["old"]/n)[:, :, :, :, 0, st.SKIP].mean(3)
    return y, want, new


def main_part(out, report):
    seeds, stage, audit, shown = report["_seeds"], report["stage"], {}, {}
    every, few, best = conditions(stage)
    parts, lines, kept, role = [], [], [], []
    curves = 0.
    for i, j, full in chunks(len(seeds)):
        now = every if i < FIRST else few
        ways = list(now.values())
        if i == CHECKED or i == FIRST:
            again(seeds, "main", ways, [p for p, _ in parts if p][:BATCH//SHOWN], [list(every).index(k) for k in now], audit)
        z, signs, r = live(seeds[i:j], "main", ways, full, audit, shown if i == 0 else None)
        a = totals(r, ways)
        a["weight"] = r["end"]["w"]
        if i < FIRST:
            curves = curves+st.curve(r, 16)
            parts.append((dict(a, seed=seeds[i:j]), None))
        else:
            parts.append((None, dict({k: v for k, v in a.items() if k != "weight"}, seed=seeds[i:j])))
        kept.append(jax.tree.map(lambda v: v[:, :, 0], dict(middle=r["middle"], end=r["end"])))
        role.append(z["role"])
        lines.append(" ".join(map(str, (seeds[i], j-i, stamp_lives(r)))))
    a = join([p for p, _ in parts if p])
    late = [q for _, q in parts if q]
    b = join(late) if late else None
    kept, role = join(kept), np.concatenate(role)
    q = 1/(1+np.exp(-kept["middle"]["w"][..., m.PAY+1:].astype(float)))
    if out:
        np.savez_compressed(out/"decisions.npz", seed=seeds, q=q, **{k: kept["middle"][k] for k in (*m.MIND, "alive")})
        report["decisions"] = dict(sha256=hashlib.sha256((out/"decisions.npz").read_bytes()).hexdigest(),
                                   written_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"))
    print("lives done, decisions fixed", audit, flush=True)
    older = np.array([[ref.table(w, k) for k in (1, 2)] for w in range(3)])
    require(np.abs(older-[[aw.chance(m.ENDS[k][None], w)[0][0] for k in (1, 2)] for w in range(3)]).max() < 1e-12, "the true chance differs")
    own, got = m.way(), []
    one = {k: np.float32(v) for k, v in own.items()}
    for i in range(0, len(seeds), BATCH):
        s = slice(i, i+BATCH)
        f = tomorrow(seeds[s], role[s], 6, 9)
        r = jax.device_get(run_copies(part(kept["middle"], s), one, f, 9, False, False))
        inspect(r, True)
        got.append(r)
        lines.append(" ".join(map(str, (seeds[i], len(seeds[s]), stamp_copies(r)))))
        if i < CHECKED:
            check_copies(part(kept["middle"], s), one, f, r, audit)
    r = join(got)
    y, want, new = scored(r, older)
    live32, both = kept["middle"]["alive"], kept["middle"]["alive"][:, 1:].all(1)
    first, k = np.arange(len(a["net"])), list(every)
    if stage == "confirm":
        best_at, pick = k.index("best"), None
    else:
        score = {n: float(a["net"][:, :, k.index(n)].mean()) for n in RULES}
        pick = max(score, key=score.get)
        best_at = k.index(pick)
    life = (a["net"][:, :, 0]-a["net"][:, :, best_at]).mean(1)
    if b is not None:
        life = np.concatenate([life, (b["net"][:, :, 0]-b["net"][:, :, 1]).mean(1)])
    x = st.fifteen(q, y, new, life)
    table = x.copy()
    main = st.rows(x[both][:, :14], st.NAMES[:14], st.LIMITS[:14], 15)+st.rows(x[:, 14:], st.NAMES[14:], st.LIMITS[14:], 15)
    table[~both, :14] = 0
    d, felt = y[..., st.BUY]-y[..., st.SKIP], lesson(r["moved"], q, older)
    cells = lambda v: [[st.describe(v[live32[:, w], w, c], 1.96) for c in range(2)] for w in range(3)]
    names = [f"{w} {c}" for w in aw.WORLDS for c in ("one", "two")]
    flat = lambda v: dict(zip(names, sum(cells(v), [])))
    report.update(
        main=main, items=st.items(main, st.GROUPS), all_units=st.rows(table, st.NAMES, st.LIMITS, 15), size=st.units(x, both),
        expected=st.rows(st.fifteen(q, want, new, life)[both][:, 2:14], st.NAMES[2:14], st.LIMITS[2:14], 15),
        q=flat(q), d=flat(d), felt=flat(felt), branches={n: flat(y[..., i]-y[..., st.SKIP]) for i, n in enumerate(m.BRANCHES)},
        swap=dict(zip(("own weights for paying - the other world's, B", "C"),
                      [st.describe(((q[:, w]-q[:, 3-w])*d[:, w]).mean(-1)[both], 1.96) for w in (1, 2)])),
        lives=story("main", a, None, k), curves=(curves[0]/np.maximum(curves[1], 1)).tolist(), curve_days=curves[1].tolist(),
        pairs={n: st.describe((a["net"][:, :, k.index(p)]-a["net"][:, :, k.index(o)]).mean(1), 1.96) for n, p, o in (
            ("own - never", "own", NEVER), ("own - always", "own", ALWAYS), ("own - two only", "own", "buy_001"),
            ("cut: own - always", "own_cut", "always_cut"), ("cut: own - never", "own_cut", "never_cut"), ("own: cut - passed", "own_cut", "own"),
            ("rich: own - always", "own_rich", "always_rich"), ("rich: own - never", "own_rich", "never_rich"),
            *((("own - random at the same spending", "own", "random"),) if stage == "confirm" else ()))},
        opportunities=dict(alive_32=live32.mean(0).tolist(), both=float(both.mean())), units_all_conditions=len(first),
        spending=float(a["paid"][:, :, 0].sum()/a["last"][:, :, 0].sum()), best_rule=best if stage == "confirm" else pick,
        rule_scores=None if stage == "confirm" else score, further=further(seeds, kept, role, one, older, audit), proceed=bool(both.mean() >= .25))
    report["checks"] = dict(audit, copies=int(np.prod(r["locked"].shape))*3*FUTURES)
    if out:
        keep = {k_: a[k_] for k_ in ("seed", "food", "paid", "last")}
        rest = {} if b is None else {k_+"_rest": b[k_] for k_ in ("food", "paid", "last")}
        both_ways = np.moveaxis(r["locked"], 3, 0)
        np.savez_compressed(out/"units.npz", **keep, **rest, seeds=seeds, alive=live32, pay=kept["middle"]["w"][..., m.PAY+1:], locked=both_ways.sum(0).astype(np.int16),
                            paid_own=r["paid"][..., st.OWN].sum(3).astype(np.int16), old_skip=r["old"][:, :, :, :, 0, st.SKIP].sum(3).astype(np.int16),
                            moved=r["moved"].mean(3).astype(np.float32))
        np.savez_compressed(out/"checked.npz", **shown)
        (out/"digest.txt").write_text("first_seed units sha256(food,paid,alive,end weights) | sha256(copies: locked,paid,old)\n"+"\n".join(lines)+"\n")


def lesson(moved, q, older):
    """What the own learning rule makes of a check: (signal received after paying) - (after passing by), in units of the signal."""
    p = np.stack([older, 1-older], -1)[None, :, :, :, None]
    v = (moved.astype(float).mean(3)*p).sum(3)                             # [unit, world, shape, (buy, skip)]
    return v[..., 0]/(1.5*(1-q))+v[..., 1]/(1.5*q)


def inspect(r, common):
    require(r["ok"].all(), "a copy is invalid, or the free choice is not one of the forced ones")
    if common:
        require((r["dead"] == 0).all(), "a copy died in the common body")
        n = 3*FUTURES
        cost = np.where(np.arange(6) == st.FREE, 0., .25)*r["paid"]/n
        require(np.abs(r["spent"]-9*1.125-cost).max() < 1e-4, "a copy's cost does not balance")
        require((r["paid"][..., [1, 3, 4, 5]] == n).all() and (r["paid"][..., 2] == 0).all(), "a forced choice was not made")


def further(seeds, kept, role, one, older, audit):
    """The first units again: at birth, at the end, in their own bodies, and for the whole day after a late cue."""
    n, out = min(SIDE, len(seeds)), {}
    born = jax.device_get(jax.vmap(jax.vmap(lambda _: {k: v for k, v in m.birth().items() if k in m.KEPT}))(jnp.zeros((n, 3))))
    for name, state, upto, real in (("birth", born, 9, False), ("end", kept["end"], 9, False), ("own body", kept["middle"], 9, True), ("whole day", kept["middle"], 64, False)):
        got = []
        for i in range(0, n, BATCH):
            s = slice(i, min(i+BATCH, n))
            r = jax.device_get(run_copies(part(state, s), one, tomorrow(seeds[s], role[s], 6, upto), upto, real, False))
            require(r["ok"].all(), "a copy is invalid, or the free choice is not one of the forced ones")
            got.append(r)
        r = join(got)
        y, _, new = scored(r, older)
        q, ok = 1/(1+np.exp(-state["w"][:n, :, m.PAY+1:].astype(float))), state["alive"][:n]
        d = y[..., st.BUY]-y[..., st.SKIP]
        tell = lambda v: [[st.describe(v[ok[:, w], w, c], 1.96) for c in range(2)] for w in range(3)]
        out[name] = dict(q=tell(q), d=tell(d), new=tell(new), early=tell(y[..., st.BUY]-y[..., st.LATE]), units=ok.sum(0).tolist(), dead=int(r["dead"].sum()))
        if name == "whole day":
            p = np.stack([older, 1-older], -1)[None, :, :, None, :, None]
            rest = ((r["later"]/8/(3*FUTURES))*p).sum(4).mean(3)
            out[name]["later"] = {b: tell(rest[..., k]-rest[..., st.SKIP]) for k, b in enumerate(m.BRANCHES)}
    return out


def check_copies(kept, one, f, r, audit):
    """Two units of each group in float64, every branch, every future."""
    n = 2
    t = jax.device_get(run_copies(part(kept, slice(n)), one, part(f, slice(n)), 9, False, True))
    shape = t["paid"].shape                                                # unit, world, shape, mirror, sign, branch, layout, future
    at = np.indices(shape).reshape(len(shape), -1)
    u, w, k, mi, si, b, l, fu = at
    mirror, again = np.array([1, -1])[mi], np.array([1, -1])[si]
    group = mi*3+l
    z = {key: f[key][u, group, fu] for key in DRAWS}
    z.update(leans=LAYOUTS[l].astype(float), sign=mirror*again)
    z["pay"] = np.where(b == st.OWN, z["pay"], np.where(b == st.SKIP, -1e9, 1e9))
    size = len(u)
    way = {key: np.full((size, *np.shape(v)), v, float) for key, v in one.items()}
    way["late"], way["useful"], way["price"] = 1.*(b == st.LATE), 1.*(b != st.FAKE), np.where(b == st.FREE, 0., .25)
    q = ref.copies({key: kept[key][u, w] for key in m.MIND}, m.ENDS[k+1]*mirror[:, None], z, way,
                   dict(gate=t["gate"].reshape(size, -1), side=t["side"].reshape(size, -1), paid=t["paid"].reshape(size)), 64, 8, 9)
    locked = (q["locked"]*8).reshape(shape).sum((-2, -1))
    require(np.array_equal(locked, r["locked"][:n]), "a copy differs from the reference")
    went = np.take_along_axis(LAYOUTS[l], t["gate"][..., 1].reshape(-1, 1).astype(int), 1)[:, 0]*mirror
    require(np.array_equal(went.reshape(shape).sum((-2, -1)), r["old"][:n]), "a copy went elsewhere than its rooms say")
    worst = float(np.abs(q["w"]-t["end"].reshape(size, -1)).max())
    require(worst <= 1e-3, f"a copy differs by {worst}")
    audit.update(copy_error=max(audit.get("copy_error", 0.), worst), copies_checked=audit.get("copies_checked", 0)+size, near=audit.get("near", 0)+q["near"])


# ---- 22B ----

def extend_part(out, report):
    seeds, names, ways = report["_seeds"], list(EXTEND), list(EXTEND.values())
    audit, shown, parts, lines, prices, curves = {}, {}, [], [], [], 0.
    at = [names.index((k, 1)) for k in ("trace", "reflect")]
    pair = m.stack([ways[i] for i in at])
    days = DAY["extend"][2]
    for i, j, full in chunks(len(seeds)):
        if i == CHECKED:
            again(seeds, "extend", ways, parts[:BATCH//SHOWN], list(range(len(ways))), audit)
        z, signs, r = live(seeds[i:j], "extend", ways, full, audit, shown if i == 0 else None)
        a = totals(r, ways)
        parts.append(dict(a, seed=seeds[i:j], weight=r["end"]["w"]))
        curves = curves+st.curve(r, 16)
        lines.append(" ".join(map(str, (seeds[i], j-i, stamp_lives(r)))))
        if i < COPIED:
            kept = jax.tree.map(lambda v: v[:, :, at], r["middle"])
            c = jax.device_get(run_prices(kept, pair, tomorrow(seeds[i:j], z["role"], 3, 16)))
            require(c["ok"].all(), "a copy is invalid")
            live_ = kept["alive"]
            require((c["dead"].sum((3, 4, 5))[live_] == 0).all(), "a copy died in the common body")
            chance = np.stack([aw.chance(signs[:, w, :days//2], w)[0] for w in range(3)], 1)
            want = np.stack([ref.next_plus(signs[:, w, :days//2], w) for w in range(3)], 1)
            require(np.abs(chance-want).max() < 1e-12, "the true chance differs")
            p = np.stack([chance, 1-chance], -1)[:, :, None, None, :, None]
            prices.append(dict(locked=(c["locked"]/8/(3*FUTURES)*p).sum(4), later=(c["later"]/8/(3*FUTURES)*p).sum(4), moved=(c["moved"].astype(float)*p).sum(4)/1.5, alive=live_,
                               kind=np.asarray(kind_np(kept["past"]))))
            lines.append(" ".join(map(str, (seeds[i], j-i, stamp_prices(c)))))
    a, c = join(parts), join(prices)
    q = 1/(1+np.exp(-2*a["weight"][..., m.PAY:].astype(float)))
    cols = {n: i for i, n in enumerate(names)}
    net = {n: a["net"][:, :, i] for n, i in cols.items()}
    both = c["alive"].all((1, 2))
    gain = c["locked"][..., 0]-c["locked"][..., 1]                         # [unit, world, way, price]
    felt = c["moved"][..., 0]+c["moved"][..., 1]                           # at the level weights both arms carry one half: buy + skip
    at_price = int(np.argmin(np.abs(PRICES-.25)))
    profit = gain[both][:, :, 0, at_price].mean(1)-.25
    scored_ = st.seventeen({n: q[:, :, i] for n, i in cols.items()}, net, profit)
    share = np.stack([st.felt_share(felt[both][:, :, k].mean(1), gain[both][:, :, k, 0].mean(1), PRICES) for k in (0, 1)], 1)
    main = st.table_b(*scored_, share)
    over = {n: st.overall(q[:, :, i]) for n, i in cols.items()}
    text = lambda n: "|".join(map(str, n))
    report.update(
        main=main, items=st.items(main, st.GROUPS_B), overall={text(n): dict(st.describe(v, 1.96), below=float((v < .5).mean())) for n, v in over.items()},
        q={text(n): q[:, :, i].mean(0).tolist() for n, i in cols.items()}, q_sd={text(n): q[:, :, i].std(0, ddof=1).tolist() for n, i in cols.items()},
        lives=story("extend", a, ways, names), curves=(curves[0]/np.maximum(curves[1], 1)).tolist(), names=[text(n) for n in names],
        frequency=st.frequency().tolist(), copied=dict(units=len(both), used=int(both.sum()), alive=c["alive"].mean(0).tolist()),
        lesson={k: dict(prices=PRICES.tolist(), felt=felt[both][:, :, j].mean((0, 1)).tolist(), felt_sem=(felt[both][:, :, j].mean(1).std(0, ddof=1)/np.sqrt(both.sum())).tolist(),
                        true=float(gain[both][:, :, j, 0].mean()), true_later=float((c["later"][..., 0]-c["later"][..., 1])[both][:, :, j, 0].mean()), turning=float(st.crossing(felt[both][:, :, j].mean((0, 1)), PRICES)),
                        true_by_price=gain[both][:, :, j].mean((0, 1)).tolist(),
                        true_by_shape=[[average(gain[:, w, j, 0][(c["kind"][:, w, j] == s) & c["alive"][:, w, j]]) for s in range(3)] for w in range(3)])
                for j, k in enumerate(("trace", "reflect"))},
        pairs={f"{text(p)} - {text(o)}": dict(st.describe((net[p]-net[o]).mean(1), 1.96), by_world=(net[p]-net[o]).mean(0).tolist())
               for p, o in [((k, cue), (o, cue if o != "never" else 1)) for cue in (1, 0) for k, o in (
                   ("reflect", "trace"), ("surprise", "trace"), ("progress", "trace"), ("trace", "coin"), ("reflect", "coin"), ("always", "never"), ("trace", "never"), ("always", "reflect"),
                   ("reflect_point", "trace_point"), ("trace", "trace_point"))]},
        apart={k: st.describe(over[k, 1]-over[k, 0], 1.96) for k in ("trace", "reflect", "surprise", "progress", *(k+"_point" for k in LEARN))},
        checks=audit, proceed=bool(both.mean() >= .25))
    if out:
        learn = [i for n, i in cols.items() if n[0].removesuffix("_point") in LEARN]
        np.savez_compressed(out/"units.npz", **{k: a[k] for k in ("seed", "food", "paid", "last")}, learners=np.array([text(names[i]) for i in learn]),
                            pay=a["weight"][:, :, learn, m.PAY:], cue=a["weight"][:, :, learn, m.CUE], names=np.array([text(n) for n in names]),
                            copied_gain=gain.astype(np.float32), copied_felt=felt.astype(np.float32), copied_alive=c["alive"], copied_kind=c["kind"].astype(np.int8))
        np.savez_compressed(out/"checked.npz", **{k: v[:1] for k, v in shown.items()})
        (out/"digest.txt").write_text("first_seed units sha256(food,paid,alive,end weights) | sha256(copies: locked,paid)\n"+"\n".join(lines)+"\n")


def average(v):
    return float(v.mean()) if len(v) else None


def kind_np(past):
    one, two = aw.shapes(*np.moveaxis(past, -1, 0))
    return np.where(one, 1, np.where(two, 2, 0))


# ---- the second look at 21C ----

def cuts():
    return np.stack([m21.mask(k) for k, _ in RECHECK]), np.float32([p for _, p in RECHECK])


def relive(seeds, full, uses, passed):
    n = m21.SPAN*m21.ROOMS
    z, signs, other = lives_of(seeds)
    put = (z["marks"][:, :n], z["labels"][:, :n], z["noise"][:, :n], signs[..., :m21.SPAN].astype(np.int32), other[..., :m21.SPAN].astype(np.int32), z["leans"][:, :m21.SPAN])
    return z, signs, other, jax.device_get((run_recheck_shown if full else run_recheck)(*put, uses, passed))


def recheck_part(out, report):
    seeds, (uses, passed) = report["_seeds"], cuts()
    at = [6+m21.SOURCES.index(k) for k in m21.SHAPED]
    parts, lines, audit, shown = [], [], {}, {}
    n = m21.SPAN*m21.ROOMS
    for i, j, full in chunks(len(seeds)):
        z, signs, other, r = relive(seeds[i:j], full, uses, passed)
        require(r["ok"].all(), "invalid step in a life")
        food, live_ = r["food"].astype(int).sum(-1), r["alive"][..., -1]
        require(np.array_equal(r["stock"][live_], (8+food/8-n*1.125)[live_]), "food in, cost out and stock do not balance")
        require(np.array_equal(r["sign"], np.where(r["sign"] != 0, signs[:, :, None, :m21.SPAN], 0)), "someone saw a sign that was not there")
        audit["clips"] = audit.get("clips", 0)+int(r["clips"].sum())
        parts.append(dict(seed=seeds[i:j], food=food.astype(np.int32), last=r["alive"].sum(-1).astype(np.int8),
                          weights=np.stack([r["weights"][:, :, RECHECK.index(("own", p))][..., at] for p in (0, 1)], 2)))
        lines.append(" ".join(map(str, (seeds[i], j-i, stamp_recheck(r)))))
        if full:
            u, c = j-i, len(RECHECK)
            flat, rep = lambda v: v.reshape(u*3*c, *v.shape[3:]), lambda v: np.repeat(v, 3*c, 0)
            q = ref21.lifetimes({k: rep(z[k]) for k in ("marks", "labels", "noise")}, np.repeat(signs[..., :m21.SPAN].reshape(u*3, -1), c, 0),
                                np.repeat(other[..., :m21.SPAN].reshape(u*3, -1), c, 0), rep(z["leans"]), np.tile(np.repeat(np.arange(3), c), u),
                                np.tile(uses, (u*3, 1)), np.ones(u*3*c, int), flat(r["all_gate"]), flat(r["all_side"]), flat(r["state"]), beta=.5*np.tile(passed, u*3))
            require(q["worst"] <= 1e-3, f"sixteen rooms differ by {q['worst']}")
            require(np.array_equal(q["food"]*8, flat(r["food"])) and np.array_equal(q["alive"], flat(r["alive"])), "a life differs from the reference")
            audit.update(lives=audit.get("lives", 0)+u*3*c, rooms16_error=max(audit.get("rooms16_error", 0.), q["worst"]), near=audit.get("near", 0)+q["near"])
            if i == 0:
                shown.update({k: r["all_"+k][:2] for k in ("gate", "side")})
    a = join(parts)
    total, alive = a["food"]/8, a["last"] == m21.SPAN
    gain, live_ = ({k: v[:, :, i] for i, k in enumerate(RECHECK)} for v in (total, alive))
    x = st.recheck(a["weights"][:, :, 0, 1:].astype(float), gain, live_)
    main = st.table_r(x)
    text = {k: f"{k[0]}, point {'passed' if k[1] else 'cut'}" for k in RECHECK}
    report.update(main=main, checks=audit, proceed=True,
                  lives={text[k]: dict(food=st.describe(gain[k].mean(1), 1.96), by_world=gain[k].mean(0).tolist(), alive=live_[k].mean(0).tolist()) for k in RECHECK},
                  weights={k: a["weights"][:, :, i].mean(0).tolist() for i, k in enumerate(("cut", "passed"))},
                  pairs={f"{p} - {o}, point {'passed' if c else 'cut'}": st.describe((gain[p, c]-gain[o, c]).mean(1), 1.96)
                         for c in (1, 0) for p, o in (("own", "latest"), ("own", "sham"), ("latest", "plain"), ("today", "own"))})
    if out:
        np.savez_compressed(out/"units.npz", **a, names=np.array(list(text.values())))
        np.savez_compressed(out/"checked.npz", **shown)
        (out/"digest.txt").write_text("first_seed units sha256(food,lived,weights)\n"+"\n".join(lines)+"\n")


# ---- running ----

def rebuild(name, s, first):
    """Make one archived block again from its seeds. Returns its SHA-256, in the order of the archived lines."""
    seeds = s["seed_base"]+np.arange(s["units"])
    i, j, full = next(c for c in chunks(len(seeds)) if c[0] <= first < c[1])
    if name == "recheck":
        return [stamp_recheck(relive(seeds[i:j], full, *cuts())[-1])]
    ways = list(conditions(s["stage"])[i >= FIRST].values()) if name == "main" else list(EXTEND.values())
    z, _, r = live(seeds[i:j], name, ways, full, {})
    out = [stamp_lives(r)]
    if name == "main":
        kept = jax.tree.map(lambda v: v[:, :, 0], r["middle"])
        one = {k: np.float32(v) for k, v in m.way().items()}
        out.append(stamp_copies(jax.device_get(run_copies(kept, one, tomorrow(seeds[i:j], z["role"], 6, 9), 9, False, False))))
    elif i < COPIED:
        at = [list(EXTEND).index((k, 1)) for k in ("trace", "reflect")]
        out.append(stamp_prices(jax.device_get(run_prices(jax.tree.map(lambda v: v[:, :, at], r["middle"]), m.stack([ways[k] for k in at]), tomorrow(seeds[i:j], z["role"], 3, 16)))))
    return out


def seed_check():
    new = [(b*10**6, b*10**6+65536) for p in BASE.values() for b in p]
    with (ROOT/"runs/registry.csv").open(newline="") as stream_:
        old = {int(b) for r in csv.DictReader(stream_) if not r["exp_id"].startswith("exp22") for b in re.findall(r"\d{6,}", r["seed"])}
    require(all(b <= o or o+100_000 <= a for a, b in new for o in old), "seed range already used")
    return dict(ranges=new, past_starts=len(old))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=tuple(BASE), required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="eight units, print checks and peak VRAM, save nothing")
    group.add_argument("--stage", choices=STAGES)
    opts = parser.parse_args()
    name, stage = opts.part, "smoke" if opts.dry_run else opts.stage
    j = STAGES.index(stage)
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    device = jax.devices()[0]
    require(device.platform == "gpu", "GPU required")
    n, base, dev = UNITS[name][j], BASE[name][j]*10**6, None
    if stage == "confirm":
        dev = json.loads((ARCHIVE/name/"dev/summary.json").read_text())
        require(dev["status"] == "ok" and dev["proceed"], "development does not allow the confirmation")
        n = n or dev["size"]["units"]

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"]/2**20, 2)
    report = dict(study=STUDY[name], part=name, stage=stage, dtype="float32", tf32_disabled=True, jax=jax.__version__, numpy=np.__version__,
                  device=device.device_kind, seed_base=base, units=n, god_experiment=True, plan_commit=PLAN_COMMIT, status="failed",
                  intervention=dict(main="copies only: paying forced, cue late, false or free; whole lives under fixed rules; the point cut in three lives",
                                    extend="whole lives with four signals for the weights of paying; copies at nine prices",
                                    recheck="the point cut from birth in half of the lives")[name])
    work = dict(main=main_part, extend=extend_part, recheck=recheck_part)[name]
    if opts.dry_run:
        report["_seeds"] = 700_900_000+100_000*list(BASE).index(name)+np.arange(n)     # outside every planned range
        work(None, report)
        print(json.dumps(report["checks"]), json.dumps([(r["name"], round(r["mean"], 4)) for r in report["main"]]))
        print("dry-run peak MiB", peak())
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    report["seeds"] = seed_check()
    proof = None
    if stage == "confirm":
        tag = f"exp22{name}_confirm"
        require(not list((ROOT/"runs").glob(tag+"_*")) and not (ARCHIVE/name/"confirm/summary.json").exists()
                and tag not in (ROOT/"runs/registry.csv").read_text(), "the confirmation has already been attempted")
        report["development"] = dict(exp_id=dev["exp_id"], git_commit=dev["git_commit"])
        blob = hashlib.sha256((ROOT/PLAN).read_bytes()).hexdigest()
        proof = receipt.verify(ROOT, PLAN, PLAN_COMMIT, blob, ref=REF)
        proof["notes"] = {k: git("rev-parse", f"{v}:{NOTES}") for k, v in dict(at_plan_commit=PLAN_COMMIT, at_execution="HEAD").items()}
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp22{name}_{stage}_%Y%m%d_%H%M%S")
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
                eid, stamp, sha[:7], f"exp22{name}_jax", report["status"], f"unit={base}+i (N={n})",
                "float32", True, vram, seconds, f"god_experiment;host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"])
        print("seconds", seconds, "vram", vram, "rss", rss, report["status"], flush=True)


if __name__ == "__main__":
    main()
