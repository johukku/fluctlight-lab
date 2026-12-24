"""Phase 1 experiment 23 (part main), 23B (switch), 23C (audit) and the repeated price test of 22B (price). Run on Linux via scripts/run_jax.sh."""
import argparse
import csv
import datetime as dt
import fcntl
import functools
import hashlib
import json
import re
import resource
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

import exp22 as e22
from exp05_forager import ROOT, git
from exp20 import digest, join, part, stack, stream
from exp21 import fate, walk
from fluctlight import anomaly_worlds as aw, checking_stats as old, habit_reference as ref, habit_stats as st, receipt
from fluctlight.models import checking as m, habit as h
from fluctlight.nutrient_stats import require

PLAN, NOTES = "docs/experiments/phase1-checking-habit.md", "docs/experiments/phase1-checking-habit-execution.md"
PLAN_COMMIT = "e8edc814a2b3c9c272730d45b31c13a89e62fdb7"
REF = "refs/heads/claude/phase1-checking-habit"
ARCHIVE = ROOT/"docs/results/checking-habit"
STUDY = dict(price="22B again", main="23, 23P", switch="23B, 23S", audit="23C")
BASE = dict(price=(231, 232, 233), main=(234, 235, 236), switch=(237, 238, 239), audit=(240, 241, 242))
UNITS = (8, 1024, None)                                     # confirm: from development
STAGES = ("smoke", "dev", "confirm")
BATCH, SHOWN, CHECKED, COPIED = 64, 8, 32, 2048             # units at once, with every room kept, compared with the reference, copied in 23B
MARKS = (1, 8, 16, 32, 48, 64, 96, 128, 192, 256)
PRICES = np.arange(41)/32
SLIPS = .1
DAYS, TURN = h.DAYS, h.TURN
DRAWS = e22.DRAWS


# ---- ways of living ----

def fixed(q, cue="U", **k):
    return h.way(mode=m.TABLE, table=(q,)*3, kind=CUE[cue], **k)


def aged(rates, cue="U", **k):
    return h.way(mode=m.TABLE, rate=rates, kind=CUE[cue], **k)


def learner(q, cue="U", slow=True, **k):
    return h.way(born=h.weight(q), night_pay=float(slow), kind=CUE[cue], **k)


CUE = dict(N=h.COIN, U=h.TRUE, M=h.MOSTLY, D=h.OTHER)
CONSTANT = {f"F{int(100*q)}": q for q in (0., .1, .5, .9, 1.)}
AGED = {k: tuple(v) for k, v in sorted({"10-50": (.1, .5, .5), "10-90": (.1, .9, .9), "50-10": (.5, .1, .1), "50-90": (.5, .9, .9), "90-10": (.9, .1, .1),
                                        "90-50": (.9, .5, .5), "50-90-50": (.5, .9, .5)}.items(), key=lambda r: 48*r[1][0]+48*r[1][1]+160*r[1][2])}
W = dict(born=h.weight(.9999), tally=1., miss=-30.)
A = dict(tally=1., hit=float(np.log(1.8)), miss=float(np.log(.2)), keep=.95)


def main_ways(_):
    out = {st.NEVER: fixed(0.)}
    for c in "UN":
        out.update({f"{k}|{c}": fixed(q, c) for k, q in CONSTANT.items() if q})
        out.update({f"{n}{int(100*q)}|{c}": learner(q, c, n == "R") for n in "TR" for q in (.1, .5, .9)})
        out.update({f"{k}|{c}": aged(r, c) for k, r in AGED.items()})
    out.update({"rich F50|U": fixed(.5, stock=40.), "rich F90|U": fixed(.9, stock=40.),
                "shock F50|U": fixed(.5, shock=1.), "shock 50-90-50|U": aged(AGED["50-90-50"], shock=1.)})
    return out


PATHS = {a+b: (a, dict(later=float(CUE[b]))) for a, b in ("UU", "UN", "NN", "NU")}
READING = 1.1                                               # 23R: the weight that ties a bought cue to an entrance, about what a useful cue leaves by day 48
THEN = {f"then{int(100*q)}": q for q in (0., .1, .5, .9, 1.)}


def switch_ways(_):
    out = {}
    for q in (.9, .5):
        for name, extra in (("", {}), (" stop", dict(hold=1.)), (" hungry", dict(hungry=1.))):
            out.update({f"R{int(100*q)}{name}|{p}": learner(q, c, **k, **extra) for p, (c, k) in PATHS.items()})
    out.update({f"R90 reads|{p}": learner(.9, c, read=READING, **k) for p, (c, k) in PATHS.items() if c == "N"})
    out.update({f"{n}|{p}": learner(.9, c, rate=(-1., q, q), **k) for n, q in THEN.items() for p, (c, k) in PATHS.items()})
    return out


def audit_ways(by_age):
    many = {**{k: lambda c, q=q: fixed(q, c) for k, q in CONSTANT.items() if q}, by_age: lambda c: aged(AGED[by_age], c),
            "R50": lambda c, **k: learner(.5, c, **k), "R90": lambda c, **k: learner(.9, c, **k),
            "W": lambda c, **k: h.way(kind=CUE[c], **W, **k), "A": lambda c, **k: h.way(kind=CUE[c], **A, **k)}
    out = {st.NEVER: fixed(0.), **{f"{k}|{c}": f(c) for c in "UNM" for k, f in many.items()}, **{f"{k}|D": many[k]("D") for k in ("W", "A", "R50")},
           **{f"sham W|{c}": h.way(kind=CUE[c], sham=1., **W) for c in "UN"}}
    for c in "UND":
        out.update({f"surprise|{c}": learner(.5, c, False, surprise=.05), f"progress|{c}": learner(.5, c, False, progress=.5)})
    out.update({f"{k}|{p}": many[k](c, **x) for k in ("W", "A", "R90") for p, (c, x) in PATHS.items() if p in ("UN", "NU")})
    return out


WAYS = dict(main=main_ways, switch=switch_ways, audit=audit_ways)


# ---- draws and the device ----

def draw(seeds):
    z, signs = e22.draw(seeds, "extend")
    other = walk(stack([fate(s, 30, DAYS) for s in seeds])).astype(np.int32)
    slip = np.stack([stream(s, 31).random(DAYS) < SLIPS for s in seeds])[:, None]
    coin = np.broadcast_to(z["coins"][:, None], signs.shape)
    return z, np.stack([coin, signs, np.where(slip, -signs, signs), other], 2).astype(np.int32), signs


@functools.partial(jax.jit, static_argnums=(5, 6))
def run(z, cues, signs, leans, ways, full, marks):
    """[unit, world, condition, day]"""
    one = lambda z, c, s, l, w: h.life(z, c, s, l, w, full, marks)
    return jax.vmap(jax.vmap(jax.vmap(one, (None,)*4+(0,)), (None, 0, 0, None, None)), (0, 0, 0, 0, None))(z, cues, signs, leans, ways)


def copies(kept, w_, arms, z, real, trail):
    """One day of one kept state: [sign, arm], summed over layouts and futures."""
    def go(sign, b, lean, a):
        return h.evening(m.copy_of(kept, kept["past"], real, True), (*a, lean, sign), w_, b, trail)
    many = jax.vmap(jax.vmap(go, (None, None, None, 0)), (None, None, 0, 0))
    r = jax.vmap(jax.vmap(many, (None, 0, None, None)), (0, None, None, None))(
        jnp.array([1, -1]), arms, jnp.asarray(e22.LAYOUTS), tuple(z[k] for k in ("marks", "labels", "noise", "coins")))
    if trail:
        return r
    add = lambda v: v.sum((2, 3))
    return dict({k: add(r[k]) for k in ("locked", "later", "paid", "lived", "body")}, square=add(r["body"]**2),
                moved=r["moved"][..., m.kind_of(kept["past"])].mean((2, 3)), ok=r["ok"].all())


@functools.partial(jax.jit, static_argnums=(4,))
def run_prices(kept, ways, z, prices, trail):
    """kept: [unit, world, way]. Returns [unit, world, way, price, sign, (buy, skip)]."""
    arms = h.arms(("buy", "skip"))
    one = lambda k, w, p, z: copies(k, dict(w, price=p), arms, z, False, trail)
    return jax.vmap(jax.vmap(jax.vmap(jax.vmap(one, (None, None, 0, None)), (0, 0, None, None)), (0, None, None, None)), (0, None, None, 0))(kept, ways, prices, z)


@functools.partial(jax.jit, static_argnums=(3,))
def run_looks(kept, w_, z, real):
    """kept: [unit, world, state]. Returns [unit, world, state, sign, arm]."""
    one = lambda k, z: copies(k, w_, h.arms(h.ARMS), z, real, False)
    return jax.vmap(jax.vmap(jax.vmap(one, (0, None)), (0, None)), (0, 0))(kept, z)


def one_way(w):
    return {k: np.asarray(v, np.float32) for k, v in w.items()}


# ---- lives: running, checking, adding up ----

FREQUENCY = old.frequency()
SHOWN_KEYS = ("gate", "side")


def chance_of_paying(pay):
    """[unit, world, ..., day, shape] to [unit, world, ..., day]: over shapes, as often as they come in that world."""
    return np.einsum("uw...k,wk->uw...", 1/(1+np.exp(-2*pay.astype(np.float64))), FREQUENCY)


def inspect(r, ways):
    """What must hold in every life. Returns the days that began with a living individual."""
    require(r["ok"].all(), "invalid step in a life")
    on = old.sound(dict(r, rooms=r["rooms"].astype(int).sum(-1)), h.PER)
    price = np.array([w["price"] for w in ways])[:, None]
    whole = r["paid"] & r["alive"]
    require((r["fee"] >= 0).all() and (r["fee"] <= price).all() and not r["fee"][~r["paid"]].any() and np.array_equal(r["fee"][whole], np.broadcast_to(price, whole.shape)[whole]),
            "a fee is not between nothing and the price")
    add = lambda k: r[k].astype(float).sum(-1)
    left = 8+np.array([w["stock"] for w in ways])+add("gift")+add("food")/8-add("fee")-r["rooms"].astype(int).sum(-1)*1.125
    live = r["alive"][..., -1]
    require(np.array_equal(left[live], (r["body"][..., -1].astype(float)+r["reserve"][..., -1])[live]), "food in, cost out and stock do not balance")
    require(not (r["body"]+r["reserve"])[~r["alive"]].any(), "something is left in a dead body")
    return on


def follow(z, cues, signs, r, ways, reload=True):
    """The same lives in float64, room by room."""
    n, c = len(signs), len(ways)
    flat = lambda v: v.reshape(n*3*c, *v.shape[3:])
    rep = lambda v: np.repeat(v, 3*c, 0)
    q = ref.lives({k: rep(z[k]) for k in (*DRAWS, "leans")}, np.repeat(cues.reshape(n*3, 4, DAYS), c, 0), np.repeat(signs.reshape(n*3, DAYS), c, 0),
                  {k: np.tile(v, (n*3, *[1]*(v.ndim-1))) for k, v in h.stack(ways).items()},
                  dict(gate=flat(r["all_gate"]), side=flat(r["all_side"]), paid=flat(r["paid"]), state=flat(r["state"])), reload, 1e-3 if reload else 1e9)
    return q, flat


def check(z, cues, signs, r, ways, audit):
    q, flat = follow(z, cues, signs, r, ways)
    worst = float(q["gap"].max())
    require(worst <= 1e-3, f"sixteen rooms differ by {worst}")
    for k, scale in (("food", 8), ("alive", 1), ("fee", 1), ("gift", 1)):
        require(np.array_equal(q[k]*scale, flat(r[k]).astype(float)), f"a life differs from the reference in {k}")
    require(np.abs(q["tally"]-flat(r["tally"])[:, -1]).max() <= 1e-3, "the count of right cues differs")
    audit.update(lives=audit.get("lives", 0)+len(q["food"]), rooms16_error=max(audit.get("rooms16_error", 0.), worst), near=audit.get("near", 0)+q["near"])


def loose(seeds, ways):
    """Two units from birth to the end without ever taking the recorded state over. The reference follows the recorded
    choices, so its food cannot differ by itself: what is reported is how the state drifts apart, and every choice it would have made otherwise."""
    z, cues, signs = draw(seeds[:2])
    r = jax.device_get(run({k: z[k] for k in DRAWS}, cues, signs, z["leans"], h.stack(ways), True, ()))
    q, flat = follow(z, cues, signs, r, ways, False)
    apart, gap, at = q["apart"], q["gap"], [0, 15, 47, 95, 127, 255]
    i, first = int(gap.max(1).argmax()), np.flatnonzero(apart.any(0))
    return dict(lives=len(gap), rooms=int(h.PER*q["alive"].sum()), choices_that_differ=int(apart.sum()), lives_that_differ=int(apart.any(1).sum()),
                first_day=int(first[0])+1 if len(first) else None, days=[d+1 for d in at], median_state=np.median(gap[:, at], 0).tolist(), largest_state=gap[:, at].max(0).tolist(),
                worst_state=float(gap.max()), worst=dict(unit=i//(3*len(ways)), world=i//len(ways) % 3, condition=i % len(ways), day=int(gap[i].argmax())+1, choices_that_differ=int(apart[i].sum())))


def totals(r, q, on):
    at = np.array(MARKS)-1
    add = lambda k, scale, n=DAYS: np.rint(r[k][..., :n].astype(float).sum(-1)*scale)
    return dict(food=add("food", 1).astype(np.uint16), fee=add("fee", 16).astype(np.uint16), paid=add("paid", 1).astype(np.uint16), last=add("alive", 1).astype(np.uint16),
                food48=add("food", 1, TURN).astype(np.uint16), fee48=add("fee", 16, TURN).astype(np.uint16), q=q[..., -1].astype(np.float32),
                qs=q[..., at].astype(np.float32), always=(r["paid"] == on)[..., :TURN].all(-1), clips=r["clips"].astype(np.int32).sum(-1))


def curves(r, q, on):
    """Sums over units: [quantity, world, condition, day]."""
    live = r["alive"]
    net = np.cumsum(r["food"]/8-r["fee"].astype(float), -1)
    return np.stack([v.sum(0, dtype=float) for v in (live, on, r["paid"], q*live, r["body"]*live, r["reserve"]*live, net, r["cue"]*live)])


CURVES = ("alive", "started", "paid", "q", "body", "reserve", "net", "cue")


def stamp(r):
    return digest(r["food"], r["paid"], r["alive"], r["end_w"])


def live(seeds, ways, marks, keep=None):
    """All lives of some units. keep: every room as well."""
    z, cues, signs = draw(seeds)
    r = jax.device_get(run({k: z[k] for k in DRAWS}, cues, signs, z["leans"], h.stack(ways), bool(keep), marks))
    return z, cues, signs, r, inspect(r, ways)


def lives(seeds, ways, audit, each=None, marks=()):
    """The first units are followed room by room by the reference; these records are the ones that are used."""
    parts, lines, total, shown = [], [], 0., {}
    for i in range(0, len(seeds), BATCH):
        s = seeds[i:i+BATCH]
        z, cues, signs, r, on = live(s, ways, marks)
        lines.append(f"{s[0]} {len(s)} {stamp(r)}")
        if i == 0:
            n, got = min(CHECKED, len(s)), []
            for j in range(0, n, SHOWN):
                a = live(s[j:j+SHOWN], ways, marks, True)
                check(a[0], a[1], a[2], a[3], ways, audit)
                got.append(a[3])
            exact = join(got)
            apart = np.any([(exact[k] != r[k][:n]).any(-1) for k in ("food", "paid", "alive")], 0)
            require(apart.mean() <= .02, f"{int(apart.sum())} of {apart.size} lives change with the size of the batch")
            audit.update(again=int(apart.size), again_apart=int(apart.sum()))
            shown = {k: exact["all_"+k][:2] for k in SHOWN_KEYS} | {k: exact[k][:2] for k in ("paid", "pay", "alive", "food")}
            r = {k: jax.tree.map(lambda x, y: np.concatenate([x, y[n:]]), exact[k], v) for k, v in r.items()}
            on = inspect(r, ways)
        q = chance_of_paying(r["pay"])
        a = dict(totals(r, q, on), seed=s)
        if each:
            a.update(each(i, z, signs, r, q, a))
        parts.append(a)
        total = total+curves(r, q, on)
    return join(parts), total, lines, shown


def tell(a, total, names):
    """Plain description of every condition."""
    v, out = st.Lives(a, names), {}
    for j, k in enumerate(names):
        last = a["last"][:, :, j].astype(int)
        begun = np.maximum(total[1, :, j].sum(0), 1)
        out[k] = dict(net=st.summary(v.net(k)), by_world=((a["food"][:, :, j]/8-a["fee"][:, :, j]/16).mean(0)).tolist(), food=float(a["food"][:, :, j].mean()/8),
                      fee=float(a["fee"][:, :, j].mean()/16), checks=float(a["paid"][:, :, j].mean()), alive=[float((last >= d).mean()) for d in MARKS],
                      q=a["qs"][:, :, j].mean((0, 1)).tolist(), paid_share=float(total[2, :, j].sum()/begun.sum()), always_paid_48=float(a["always"][:, :, j].mean()),
                      clips=int(a["clips"][:, :, j].sum()))
    return out


def save(out, a, total, lines, shown, names, **more):
    keep = {k: a[k] for k in ("seed", "food", "fee", "paid", "last", "food48", "fee48")}
    np.savez_compressed(out/"units.npz", **keep, names=np.array(names), **more)
    np.savez_compressed(out/"curves.npz", names=np.array(names), what=np.array(CURVES), sums=total.astype(np.float32), units=len(a["seed"]))
    np.savez_compressed(out/"checked.npz", **shown)
    (out/"digest.txt").write_text("first_seed units sha256(food,paid,alive,end weights)\n"+"\n".join(lines)+"\n")


def picks(name, stage):
    """Rules chosen in development of part `name`."""
    f = ARCHIVE/name/"dev/summary.json"
    require(f.exists() or stage == "smoke", f"development of {name} is missing")
    return json.loads(f.read_text())["picks"] if f.exists() else dict(constant="F0", by_age="50-10", then="then0")


# ---- 23 and 23P ----

def main_part(out, report):
    ways = main_ways(None)
    names, audit = list(ways), {}
    a, total, lines, shown = lives(report["_seeds"], list(ways.values()), audit)
    v = st.Lives(a, names)
    score = {k: float(st.mixed(v, k).mean()) for k in (*CONSTANT, *AGED)}
    pick = picks("main", "confirm") if report["stage"] == "confirm" else dict(constant=max(CONSTANT, key=score.get), by_age=max(AGED, key=score.get))
    t = dict(main=st.table("main", st.nine(v, pick["constant"], pick["by_age"])), poor=st.table("poor", st.poor(v)))
    rivals = ("F90", "R50", "F0", "F10", "F50", "F100", *AGED)
    gain = {c: np.stack([v.net("R90|"+c)-v.net(st.cued(k, c)) for k in rivals], 1) for c in "UN"}
    tests = 2*len(rivals)
    report.update(tables=t, items={k: st.judged(k, r) for k, r in t.items()}, picks=pick, scores=score, size=st.units(t),
                  mix=dict(rivals=rivals, tests=tests, X1=st.region(gain["U"][:, :2], gain["N"][:, :2], tests), X2=st.region(gain["U"], gain["N"], tests)),
                  lives=tell(a, total, names), checks=audit, proceed=True)
    if out:
        report["loose"] = loose(report["_seeds"], list(ways.values()))
        save(out, a, total, lines, shown, names)


# ---- 23B and 23S ----

PAIRS = {"UU-UN": ("R90|UU", "R90|UN", 96), "NU-NN": ("R90|NU", "R90|NN", 96), "S1": ("R90|NN", "R90 hungry|NN", 256), "S2": ("R90|UN", "R90 hungry|UN", 256),
         "S3": ("R50|NN", "R50 hungry|NN", 256), "R50 UU-UN": ("R50|UU", "R50|UN", 96), "R50 NU-NN": ("R50|NU", "R50|NN", 96),
         "UU-UN at the end": ("R90|UU", "R90|UN", 256), "NU-NN at the end": ("R90|NU", "R90|NN", 256),
         "reads NU-NN": ("R90 reads|NU", "R90 reads|NN", 96), "reads NU-NN at the end": ("R90 reads|NU", "R90 reads|NN", 256)}
OWN = {"fall UN": "R90|UN", "rise NU": "R90|NU", "reads rise NU": "R90 reads|NU", "reads rise NN": "R90 reads|NN", "R50 fall UN": "R50|UN", "R50 rise NU": "R50|NU"}
STATES = (("raised with U", 48, "R90|UU"), ("raised with N", 48, "R90|NN"), *((p, 96, "R90|"+p) for p in PATHS))


def at_day(q, day):
    return np.take_along_axis(q, np.maximum(day, 1)[..., None]-1, -1)[..., 0]


def switch_part(out, report):
    ways, audit, looks = switch_ways(None), {}, []
    names = list(ways)
    at = {n: i for i, n in enumerate(names)}
    require(len(report["_seeds"]) >= SHOWN, "too few units")
    one = one_way(learner(.9, "U"))

    def each(i, z, signs, r, q, a):
        last = a["last"].astype(int)
        for c, half in ((c, half) for c in "UN" for half in (True, False)):      # before the change all branches of a birth are one life
            same = [j for n, j in at.items() if n.split("|")[1][0] == c and (n[:3] == "R50") == half]
            for k in ("food", "paid", "alive", "pay"):
                require((r[k][:, :, same, :TURN] == r[k][:, :, same[:1], :TURN]).all(), f"branches differ in {k} before the change")
        two = lambda x, y, cap: np.stack([at_day(q[:, :, at[k]], np.minimum(np.minimum(last[:, :, at[x]], last[:, :, at[y]]), cap)) for k in (x, y)], -1)
        days = {n: np.minimum(np.minimum(last[:, :, at[x]], last[:, :, at[y]]), cap) for n, (x, y, cap) in PAIRS.items()}
        days.update({n: np.minimum(last[:, :, at[x]], 96) for n, x in OWN.items()})
        pair = np.stack([two(*PAIRS[n]) for n in PAIRS]+[np.stack([at_day(q[:, :, at[x]], days[n]), q[:, :, at[x], TURN-1]], -1) for n, x in OWN.items()], 2)
        if i < COPIED:
            kept = {k: np.stack([r["kept"][d][k][:, :, at[n]] for _, d, n in STATES], 2) for k in m.KEPT}
            f = e22.tomorrow(report["_seeds"][i:i+BATCH], z["role"], 3, h.PER)
            p = np.stack([np.stack([aw.chance(signs[:, w, :d], w)[0] for w in range(3)], 1) for _, d, _ in STATES], 2)
            got = {}
            for body, real in (("common", False), ("own", True)):
                c = jax.device_get(run_looks(kept, one, f, real))
                require(c["ok"].all(), "a copy is invalid")
                got[body] = weighed(c, p)
            looks.append(dict(got, alive=kept["alive"]))
        return dict(pair=pair.astype(np.float32), days=np.stack(list(days.values()), 2).astype(np.uint16))
    a, total, lines, shown = lives(report["_seeds"], list(ways.values()), audit, each, (TURN, 2*TURN))
    v, pairs = st.Lives(a, names), (*PAIRS, *OWN)
    gap = {n: np.where(a["days"][:, :, j] >= TURN, a["pair"][:, :, j, 0].astype(float)-a["pair"][:, :, j, 1], 0.).mean(1) for j, n in enumerate(pairs)}
    gap = {n: -g if "fall" in n else g for n, g in gap.items()}
    four = {n: float(np.mean([v.net(f"{n}|{p}", True).mean() for p in PATHS])) for n in THEN}
    pick = picks("switch", "confirm") if report["stage"] == "confirm" else dict(then=max(THEN, key=four.get))
    t = dict(switch=st.table("switch", st.seven(v, gap, pick["then"])), sated=st.table("sated", [gap[k] for k in ("S1", "S2", "S3")]),
             read=st.table("read", [gap["reads rise NU"], gap["reads NU-NN"], v.net("R90 reads|NU", True)-v.net("R90|NU", True)]))
    more = {}
    for q in ("R90", "R50"):
        for p in PATHS:
            for o in ("stop", "hungry"):
                more[f"{q} {p}: food after, as usual - {o}"] = st.summary(v.net(f"{q}|{p}", True)-v.net(f"{q} {o}|{p}", True))
    more["R90 NN: food after, given the reading - as usual"] = st.summary(v.net("R90 reads|NN", True)-v.net("R90|NN", True))
    for n in THEN:
        for p in PATHS:
            more[f"{p}: food after, learning - {n}"] = st.summary(v.net("R90|"+p, True)-v.net(f"{n}|{p}", True))
    reached = {n: dict(day_48=float((a["days"][:, :, j] >= TURN).mean()), whole=float((a["days"][:, :, j] == (PAIRS[n][2] if n in PAIRS else 96)).mean()),
                       mean_day=float(a["days"][:, :, j].mean())) for j, n in enumerate(pairs)}
    report.update(tables=t, items={k: st.judged(k, r) for k, r in t.items()}, picks=pick, scores=four, size=st.units(t), gaps={n: st.summary(g) for n, g in gap.items()},
                  reached=reached, pairs=more, looks=look_story(join(looks)), lives=tell(a, total, names), checks=audit, proceed=True)
    if out:
        report["loose"] = loose(report["_seeds"], list(ways.values()))
        save(out, a, total, lines, shown, names, pair=a["pair"], days=a["days"], pairs=np.array(pairs))


def weighed(c, p):
    """Sums over 48 copies and both signs to means with the true chance of the sign. p: chance of +, [unit, world, state]."""
    n = 3*e22.FUTURES
    p = np.stack([p, 1-p], -1)[..., None]
    f = lambda v: (v.astype(float)*p).sum(-2)
    return dict(food=f((c["locked"]+c["later"])/8/n), locked=f(c["locked"]/8/n), lived=f(c["lived"]/n), body=f(c["body"]/n), square=f(c["square"]/n), moved=f(c["moved"])/1.5)


def look_story(r):
    """What a check brings on days 48 and 96, and how large the lesson is in the common and in the own body."""
    out = {}
    for j, (name, day, _) in enumerate(STATES):
        ok = r["alive"][:, :, j]
        c, own = ({k: v[:, :, j][ok] for k, v in r[b].items()} for b in ("common", "own"))
        gain = lambda b, arm: b["food"][:, h.ARMS.index(arm)]-b["food"][:, 0]
        lesson = lambda b, arm: b["moved"][:, h.ARMS.index(arm)]+b["moved"][:, 0]
        rms = lambda v: float(np.sqrt((v**2).mean()))
        out[f"{name}, day {day}"] = dict(
            copies_of=int(ok.sum()), alive=float(ok.mean()), **{f"more food, {k}": float(gain(c, k).mean()) for k in h.ARMS[1:]},
            **{f"lesson, {k}, {b}": float(lesson(x, k).mean()) for k in ("buy", "fake") for b, x in (("common", c), ("own", own))},
            **{f"size of a lesson, {k}, {b}": rms(lesson(x, k)) for k in ("buy", "fake") for b, x in (("common", c), ("own", own))},
            body_own=float(own["body"][:, 0].mean()), lived_own=float(own["lived"].mean()), lived_common=float(c["lived"].mean()))
    return out


# ---- 23C ----

def audit_part(out, report):
    by_age = picks("main", report["stage"])["by_age"]
    ways, audit = audit_ways(by_age), {}
    names = list(ways)
    a, total, lines, shown = lives(report["_seeds"], list(ways.values()), audit)
    v = st.Lives(a, names)
    t = dict(audit=st.table("audit", st.twelve(v, by_age)))
    rivals = (*CONSTANT, by_age)
    wins = {}
    for k in ("W", "A", "R90"):
        for cue in "UM":
            gain = {c: np.stack([v.net(f"{k}|{c}")-v.net(st.cued(o, c)) for o in rivals], 1) for c in (cue, "N")}
            wins[f"{k}, {cue} and N"] = st.region(gain[cue], gain["N"], 2*len(rivals))
    half = lambda k, c: st.mixed(v, k, (c, "N"))-v.net(st.NEVER)
    more = {f"{k}, {c} and N half and half - never": st.summary(half(k, c)) for k in ("W", "A", "R90", "R50", "F50", "F90", "F100") for c in "UM"}
    more.update({"W|UN - R90|UN": st.summary(v.net("W|UN")-v.net("R90|UN")), "W|NU - A|NU": st.summary(v.net("W|NU")-v.net("A|NU")),
                 "four paths, W - A": st.summary(sum(v.net("W|"+p)-v.net("A|"+p) for p in ("U", "N", "UN", "NU"))/4), "four paths, W - never": st.summary(sum(v.net("W|"+p) for p in ("U", "N", "UN", "NU"))/4-v.net(st.NEVER))})
    more.update({f"{k}|{c}: q": st.summary(v.q(f"{k}|{c}")) for k in ("W", "A", "surprise", "progress") for c in "UND"})
    report.update(tables=t, items={k: st.judged(k, r) for k, r in t.items()}, picks=dict(by_age=by_age), size=st.units(t), wins=dict(rivals=rivals, **wins), pairs=more,
                  lives=tell(a, total, names), checks=audit, proceed=True)
    if out:
        report["loose"] = loose(report["_seeds"], list(ways.values()))
        save(out, a, total, lines, shown, names, q=a["q"])


# ---- 22B again: the price at which the lesson turns ----

RAISED = (("extend", "trace"), ("extend", "reflect"))
PRICE_BATCH = 16                                            # copies of so many units at once; lives are raised BATCH at a time


def raised(seeds):
    """Trace and reflect of 22B with the useful cue, as they are on the evening of day 128."""
    ways = [e22.EXTEND[k, 1] for _, k in RAISED]
    z, signs = e22.draw(seeds, "extend")
    r = jax.device_get(e22.run_lives({k: z[k] for k in DRAWS}, signs, z["leans"], m.stack(ways), "extend", False))
    require(r["ok"].all(), "invalid step in a life")
    old.sound(r, h.PER)
    e22.balance(r, ways)
    return z, signs, r["middle"]


def price_ways():
    return h.stack([learner(.5, "U", False), learner(.5, "U", True)])


def priced(seeds):
    """Raise some units and send their copies through a day at every price."""
    z, signs, kept = raised(seeds)
    f, grid = e22.tomorrow(seeds, z["role"], 3, h.PER), np.asarray(PRICES, np.float32)
    at = [slice(i, i+PRICE_BATCH) for i in range(0, len(seeds), PRICE_BATCH)]
    return signs, kept, f, join([jax.device_get(run_prices(part(kept, a), price_ways(), part(f, a), grid, False)) for a in at])


def price_part(out, report):
    seeds, audit, parts, lines = report["_seeds"], {}, [], []
    ways, grid = price_ways(), np.asarray(PRICES, np.float32)
    for i in range(0, len(seeds), BATCH):
        s = seeds[i:i+BATCH]
        signs, kept, f, c = priced(s)
        require(c["ok"].all(), "a copy is invalid")
        full = 3*e22.FUTURES
        require((c["lived"][kept["alive"]] == full).all(), "a copy died in the common body")
        require((c["paid"][..., 0][kept["alive"]] == full).all() and not c["paid"][..., 1].any(), "a forced choice was not made")
        if i == 0:
            n = slice(PRICE_BATCH)
            check_prices(part(kept, n), ways, part(f, n), grid, part(c, n), audit)
        p = np.stack([aw.chance(signs[:, w, :DAYS//2], w)[0] for w in range(3)], 1)
        r = weighed(c, p[:, :, None, None])
        parts.append(dict(r, alive=kept["alive"], seed=s))
        lines.append(f"{s[0]} {len(s)} {digest(c['locked'], c['later'], c['body'])}")
    a = join(parts)
    ok = a["alive"].all((1, 2))
    felt, gain = a["moved"].sum(-1), a["locked"][..., 0]-a["locked"][..., 1]              # [unit, world, way, price]
    more = a["food"][..., 0]-a["food"][..., 1]
    tests = 2*(len(PRICES)+1)
    rows, story = {}, {}
    for j, (_, k) in enumerate(RAISED):
        x, y = felt[ok][:, :, j].mean(1), gain[ok][:, :, j, 0].mean(1)
        rows[k] = st.share(x, y, PRICES, tests, ((.10, .20), (.70, 1.30))[j])
        fit = np.polyfit(PRICES, x.mean(0), 2)
        body, square = (a[n][ok][:, :, j].mean((0, 1)) for n in ("body", "square"))
        level, spread = st.insurance(body, square)
        within = (square-(a["body"][ok][:, :, j]**2).mean((0, 1)))
        story[k] = dict(felt=x.mean(0).tolist(), level=level.tolist(), spread=spread.tolist(), spread_within=((within[..., 1]-within[..., 0])/100).tolist(),
                        gain_locked=gain[ok][:, :, j].mean((0, 1)).tolist(), gain_all=more[ok][:, :, j].mean((0, 1)).tolist(), body=body.tolist(),
                        quadratic=dict(fit=fit.tolist(), worst=float(np.abs(np.polyval(fit, PRICES)-x.mean(0)).max()), roots=np.roots(fit).real.tolist()),
                        ratio_with_later=None if rows[k]["price"] is None else rows[k]["price"]/float(more[ok][:, :, j, 0].mean()),
                        delta=delta(x, y, rows[k]))
    sd = [max(felt[ok][:, :, j].mean(1).std(0, ddof=1)[near(rows[k])].max() for j, (_, k) in enumerate(RAISED)), max(gain[ok][:, :, j, 0].mean(1).std(ddof=1) for j in (0, 1))]
    need = [(st.z_value(tests)*s/w)**2/ok.mean() for s, w in zip(sd, (.001, .015))]
    report.update(tables=dict(price=list(rows.values())), items=dict(price={n: rows[k]["verdict"] for n, k in (("H11", "trace"), ("H12", "reflect"))}), prices=PRICES.tolist(), story=story, above_one=bool(rows["reflect"].get("lower", 0) > 1),
                  used=dict(units=len(ok), used=int(ok.sum()), alive=a["alive"].mean(0).tolist()), checks=audit, picks={},
                  size=dict(need=[float(v) for v in need], units=int(np.clip(np.ceil(max(need)/1024)*1024, 4096, 16384)), capped=bool(max(need) > 16384)), proceed=bool(ok.mean() >= .25))
    if out:
        np.savez_compressed(out/"units.npz", seed=a["seed"], alive=a["alive"], felt=felt.mean(1).astype(np.float32), gain=gain.mean(1).astype(np.float32), gain_all=more.mean(1).astype(np.float32),
                            body=a["body"].mean(1).astype(np.float32), square=a["square"].mean(1).astype(np.float32), prices=PRICES)
        (out/"digest.txt").write_text("first_seed units sha256(locked,later,body at night)\n"+"\n".join(lines)+"\n")


def near(row):
    """Prices next to the turn (all, if there is none)."""
    return np.arange(len(PRICES)) if row["price"] is None else np.argsort(np.abs(PRICES-row["price"]))[:2]


def delta(x, y, row):
    """The usual interval for price / value, given the two prices around the turn. Reported, not judged."""
    if row["price"] is None:
        return None
    i = int(np.searchsorted(PRICES, row["price"]))-1
    both = np.concatenate([x[:, [i, i+1]], y[:, None]], 1)
    step = PRICES[i+1]-PRICES[i]
    return st.summary(old.smooth(both, lambda v: (PRICES[i]+step*v[0]/(v[0]-v[1]))/v[2]))


def check_prices(kept, ways, f, grid, c, audit):
    """Two units at every price, both arms, room by room in float64; and the nine old prices with the old code."""
    nine = np.arange(9)/16
    before = jax.device_get(e22.run_prices(kept, m.stack([e22.EXTEND[k, 1] for _, k in RAISED]), f))
    at = [int(np.flatnonzero(PRICES == p)[0]) for p in nine]
    require(np.array_equal(before["locked"], c["locked"][:, :, :, at]), "the old code eats something else at the old prices")
    gap = float(np.abs(before["moved"]-c["moved"][:, :, :, at]).max())
    require(gap <= 1e-5, f"the old code learns something else at the old prices: {gap}")
    n = 2
    t = jax.device_get(run_prices(part(kept, slice(n)), ways, part(f, slice(n)), grid, True))
    shape = t["paid"].shape                                                # unit, world, way, price, sign, arm, layout, future
    u, w, k, pr, si, b, l, fu = np.indices(shape).reshape(len(shape), -1)
    sign = np.array([1, -1])[si]
    z = {key: f[key][u, l, fu] for key in ("marks", "labels", "noise")}
    z.update(push=np.where(b == 0, 1e9, -1e9), said=sign, lean=e22.LAYOUTS[l].astype(float), sign=sign)
    way = {key: ways[key][k] for key in ref.PLAIN}
    way["price"] = PRICES[pr]
    q = ref.evenings({key: kept[key][u, w, k] for key in (*m.MIND, "past")}, z, way, dict(gate=t["gate"].reshape(len(u), -1), side=t["side"].reshape(len(u), -1), paid=t["paid"].reshape(-1)))
    for key, scale in (("locked", 8), ("later", 8), ("body", 1)):
        require(np.array_equal((q[key]*scale).reshape(shape).sum((-2, -1)), c[key][:n]), f"a copy differs from the reference in {key}")
    worst = float(np.abs(q["w"]-t["end"].reshape(len(u), -1)).max())
    require(worst <= 1e-3, f"a copy differs by {worst}")
    audit.update(copies_checked=len(u), copy_error=worst, near=int(q["near"]), old_code_gap=gap)


# ---- running ----

FIXED = ("study", "part", "stage", "exp_id", "git_commit", "timestamp", "started_utc", "seed_base", "units", "status", "receipt", "duration_sec", "peak_vram_mib", "peak_rss_mib")
WORK = dict(price=price_part, main=main_part, switch=switch_part, audit=audit_part)


def rebuild(name, s, first):
    """Make one archived block again from its seeds. Returns its SHA-256."""
    seeds = s["seed_base"]+np.arange(s["units"])[first:first+BATCH]
    if name == "price":
        c = priced(seeds)[-1]
        return digest(c["locked"], c["later"], c["body"])
    ways = WAYS[name](s["picks"].get("by_age"))
    return stamp(live(seeds, list(ways.values()), (TURN, 2*TURN) if name == "switch" else ())[3])


def seed_check():
    new = [(b*10**6, b*10**6+65536) for p in BASE.values() for b in p]
    with (ROOT/"runs/registry.csv").open(newline="") as stream_:
        used = {int(b) for r in csv.DictReader(stream_) if not r["exp_id"].startswith("exp23") for b in re.findall(r"\d{6,}", r["seed"])}
    require(all(b <= o or o+100_000 <= a for a, b in new for o in used), "seed range already used")
    return dict(ranges=new, past_starts=len(used))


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
    n, base, dev = UNITS[j], BASE[name][j]*10**6, None
    if stage == "confirm":
        dev = json.loads((ARCHIVE/name/"dev/summary.json").read_text())
        require(dev["status"] == "ok" and dev["proceed"], "development does not allow the confirmation")
        n = dev["size"]["units"]

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"]/2**20, 2)
    report = dict(study=STUDY[name], part=name, stage=stage, dtype="float32", tf32_disabled=True, jax=jax.__version__, numpy=np.__version__,
                  device=device.device_kind, seed_base=base, units=n, marks=MARKS, god_experiment=True, plan_commit=PLAN_COMMIT, status="failed",
                  intervention=dict(price="copies at 41 prices, paying forced", main="chance of paying set at birth or by age; food given at birth or body reset on day 49",
                                    switch="cue changed on day 49; weights for paying stopped; body reset every morning; copies on days 48 and 96",
                                    audit="chance of paying set at birth; two rules for giving up a wrong cue; cues that slip or follow another series")[name])
    if opts.dry_run:
        report["_seeds"] = 700_950_000+10_000*list(BASE).index(name)+np.arange(n)     # outside every planned range
        WORK[name](None, report)
        print(json.dumps(report["checks"]), json.dumps({k: [(r.get("name"), round(r["mean"], 4) if np.ndim(r["mean"]) == 0 else r["price"]) for r in t] for k, t in report["tables"].items()}))
        print("dry-run peak MiB", peak())
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    report["seeds"] = seed_check()
    proof = None
    if stage == "confirm":
        tag = f"exp23{name}_confirm"
        require(not list((ROOT/"runs").glob(tag+"_*")) and not (ARCHIVE/name/"confirm/summary.json").exists()
                and tag not in (ROOT/"runs/registry.csv").read_text(), "the confirmation has already been attempted")
        report["development"] = dict(exp_id=dev["exp_id"], git_commit=dev["git_commit"])
        blob = hashlib.sha256((ROOT/PLAN).read_bytes()).hexdigest()
        proof = receipt.verify(ROOT, PLAN, PLAN_COMMIT, blob, ref=REF)
        proof["notes"] = {k: git("rev-parse", f"{v}:{NOTES}") for k, v in dict(at_plan_commit=PLAN_COMMIT, at_execution="HEAD").items()}
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp23{name}_{stage}_%Y%m%d_%H%M%S")
    sha = git("rev-parse", "HEAD")
    require(proof is None or proof["execution"]["after"] == sha, "HEAD moved")
    out = ROOT/"runs"/eid
    out.mkdir(exist_ok=False)
    begun, stamp_ = time.perf_counter(), now.isoformat(timespec="seconds")
    report.update(exp_id=eid, git_commit=sha, timestamp=stamp_, started_utc=now.astimezone(dt.timezone.utc).isoformat(timespec="seconds"), receipt=proof)
    print(eid, sha, flush=True)
    try:
        (out/"prediction.md").write_text((ROOT/PLAN).read_text()+"\n---\n\n"+(ROOT/NOTES).read_text()+"\n---\n\n実行前の設定\n\n```json\n"
            + json.dumps({k: v for k, v in report.items() if k != "status"}, indent=2, ensure_ascii=False)+"\n```\n")
        report["_seeds"] = base+np.arange(n)
        WORK[name](out, report)
        json.dumps({k: v for k, v in report.items() if k != "_seeds"}, allow_nan=False)      # a report that cannot be saved is a failure
        report["status"] = "ok"
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc())
        raise
    finally:
        report.pop("_seeds", None)
        seconds, vram = round(time.perf_counter()-begun, 4), peak()
        rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 2)
        report.update(duration_sec=seconds, peak_vram_mib=vram, peak_rss_mib=rss)
        (out/"summary.json").write_text(json.dumps(report if report["status"] == "ok" else {k: v for k, v in report.items() if k in FIXED}, allow_nan=False, indent=1)+"\n")
        with (ROOT/"runs/registry.csv").open("a", newline="") as stream_:
            fcntl.flock(stream_, fcntl.LOCK_EX)
            csv.writer(stream_, lineterminator="\n").writerow([
                eid, stamp_, sha[:7], f"exp23{name}_jax", report["status"], f"unit={base}+i (N={n})",
                "float32", True, vram, seconds, f"god_experiment;host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"])
        print("seconds", seconds, "vram", vram, "rss", rss, report["status"], flush=True)


if __name__ == "__main__":
    main()
