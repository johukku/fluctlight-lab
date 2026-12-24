"""Phase 1 experiment 24 (part plain) and its extensions 24B (known), 24C (fade), 24D (strength), 24E (turning). Run on Linux via scripts/run_jax.sh."""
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

from exp05_forager import ROOT, git
from exp20 import digest, stack, stream
from fluctlight import knowing_reference as ref, knowing_stats as st, receipt
from fluctlight.models import knowing as m
from fluctlight.nutrient_stats import require

PLAN, NOTES = "docs/experiments/phase1-knowing.md", "docs/experiments/phase1-knowing-execution.md"
PLAN_COMMIT = "a85c0cf3c3d7b433e0f58f5d5d91271a2d662201"
REF = "refs/heads/claude/phase1-knowing"
ARCHIVE = ROOT/"docs/results/knowing"
STUDY = dict(plain="24", known="24B", fade="24C", strength="24D", turning="24E")
BASE = dict(plain=(250, 251, 252), known=(253, 254, 255), fade=(256, 257, 258), strength=(259, 260, 261), turning=(262, 263, 264))
UNITS = (8, 1024, None)                                     # confirm: from development
STAGES = ("smoke", "dev", "confirm")
BATCH, CHECKED, SHOWN = 128, 32, 2                          # units at once, followed by the reference, kept choice by choice
SLIPS = .1
SIDES = {"L": m.LEFT, "R": m.RIGHT}


# ---- draws, one stream per unit and purpose ----

def tape(seed):
    s = lambda purpose: stream(seed, purpose)
    toss = lambda purpose, shape: (s(purpose).integers(0, 2, shape, dtype=np.int8)*2-1).astype(np.int8)
    lawful = lambda purpose, shape: np.where(s(purpose).random(shape) < SLIPS, -1, 1).astype(np.int8)
    follows, early = np.empty((2, m.T, 3, 2), np.int8), np.empty((2, 3, 2, m.NUMBERS, m.DRILL), np.int8)
    follows[:, :, :2], follows[:, :, 2] = lawful(5, (2, m.T, 2, 2)), toss(6, (2, m.T, 2))
    early[:, :2], early[:, 2] = lawful(7, (2, 2, 2, m.NUMBERS, m.DRILL)), toss(8, (2, 2, m.NUMBERS, m.DRILL))
    return dict(place=s(0).permutation(3).astype(np.int32), rule=toss(1, (2, m.TOPICS, m.NUMBERS)), noise=s(2).gumbel(size=(m.T, 4)).astype(np.float32),
                number=s(3).integers(0, m.NUMBERS, (m.T, 3), dtype=np.int8), facing=toss(4, (2, m.T, 3, 2)), follows=follows, early=early,
                coin=toss(9, (2, 2, m.NUMBERS, m.DRILL)), extra=lawful(10, (2, 2, 2, m.NUMBERS, m.DRILL)), moves=s(11).integers(0, 2, 3, dtype=np.int32),
                turn=s(12).random(m.T).astype(np.float32), sign=toss(13, m.T), three=s(14).integers(0, 3, m.T, dtype=np.int8), two=s(15).integers(0, 2, m.T, dtype=np.int8))


def draw(seeds):
    return stack([tape(s) for s in seeds])


# ---- ways of living ----

def sided(name, **k):
    """Known on the left, known on the right."""
    return {f"{name}|{s}": m.way(known=v, **k) for s, v in SIDES.items()}


BRANCH = {"": {}, " now": dict(extra=m.NOW), " other": dict(extra=m.ELSEWHERE), " new": dict(world=m.NEW)}
FEES = {"0": 0., "1/32": 1/32, "1/8": 1/8, "1/4": 1/4}
CONTROLS = {"own": ("own", "off"), "swap": ("swap", "off"), "count table that knows the noise": ("table", "off"), "count table that does not": ("plain", "off"),
            "count table that takes every place for a lawful one": ("eager", "off"),
            "surprise": ("surprise", "off"), "one example at a time": ("single", "off single"), "body silent": ("still", "off still"), "the same point for any look": ("constant", "off"),
            **{f"fee {f}, body put back": (f"fee {f}", f"off fee {f}") for f in FEES}}


def plain_ways():
    out = {}
    for b, x in BRANCH.items():
        for name, k in dict(own=dict(), swap=dict(swap=1), table=dict(points=m.TABLE), plain=dict(points=m.PLAIN), eager=dict(points=m.EAGER), surprise=dict(points=m.SURPRISE),
                            single=dict(points=m.SINGLE), constant=dict(points=m.CONSTANT), still=dict(still=1), off=dict(beta=0.), **{"off single": dict(beta=0., points=m.SINGLE), "off still": dict(beta=0., still=1)}).items():
            out.update(sided(name+b, **k, **x))
        for f, fee in FEES.items():
            out.update(sided(f"fee {f}{b}", fee=fee, reset=1, **x))
            out.update(sided(f"off fee {f}{b}", fee=fee, reset=1, beta=0., **x))
    out.update(sided("own, b", system=1))
    for k, v in (("nothing", m.NOTHING), ("both", m.BOTH)):
        out.update({f"{k} known": m.way(known=v), f"{k} known off": m.way(known=v, beta=0.)})
    return out


def known_ways():
    out = {}
    for past, code in (("coin", m.COIN), ("reversed", m.REVERSED)):
        for w, x in (("", {}), (" flip", dict(world=m.FLIP))):
            for name, k in {"": {}, " off": dict(beta=0.), " table": dict(points=m.TABLE), " plain": dict(points=m.PLAIN), " surprise": dict(points=m.SURPRISE),
                            " single": dict(points=m.SINGLE)}.items():
                out.update(sided(past+name+w, past=code, **k, **x))
    return out


FADES = {"lasts": 0., "fades": .01}


def fade_ways():
    out = {}
    for beta in ("0", "0.5", "2"):
        for f, alpha in FADES.items():
            for w, world in {"": m.STAYS, " renew": m.RENEW, " new": m.NEW, " flip": m.FLIP}.items():
                out.update(sided(f"{beta} {f}{w}", beta=float(beta), alpha=alpha, world=world))
                if beta != "0" and f == "fades":
                    out.update(sided(f"{beta} {f} table{w}", beta=float(beta), alpha=alpha, world=world, points=m.TABLE))
    return out


STRENGTHS = ("0", "0.25", "0.5", "1", "2", "4", "8")


def strength_ways():
    out = {}
    for w, world in (("changing", m.CHANGING), ("lasting", m.STAYS)):
        for alpha in ("0.0", "0.01", "0.03"):
            for beta in STRENGTHS:
                out[f"{w} {alpha} {beta}"] = m.way(beta=float(beta), alpha=float(alpha), world=world)
    for alpha in ("0.0", "0.01"):
        for beta in ("0.5", "2", "8"):
            out[f"changing {alpha} {beta} random sign"] = m.way(beta=float(beta), alpha=float(alpha), world=m.CHANGING, points=m.RANDOM)
    for name, points in dict(surprise=m.SURPRISE, table=m.TABLE, plain=m.PLAIN, eager=m.EAGER).items():
        out[f"changing 0.0 0.5 {name}"] = m.way(world=m.CHANGING, points=points)
    return out


ODDS = {"0": 0., "1/64": 1/64, "1/32": 1/32, "1/16": 1/16, "1/8": 1/8}


def turning_ways():
    out = {f"{beta} {f} {q}": m.way(beta=float(beta), alpha=alpha, world=m.TURNING, q=v) for beta in ("0", "0.5", "2") for f, alpha in FADES.items() for q, v in ODDS.items()}
    out.update({f"0.5 lasts 1/16 {name}": m.way(world=m.TURNING, q=1/16, points=points) for name, points in dict(surprise=m.SURPRISE, table=m.TABLE).items()})
    return out


WAYS = dict(plain=plain_ways, known=known_ways, fade=fade_ways, strength=strength_ways, turning=turning_ways)
FIRST, NEVER = -1, m.T                                      # two lives may part: after the first lawful example, or never; a number: after so many choices


def pairs(part, names):
    """Lives that must be the same, bit for bit, up to some choice. What an individual cannot know must not show."""
    has, out = set(names), []
    for n in names:
        if n.endswith("|L"):
            twin = n[:-1]+"R"
            silent = " off" in " "+n or n.startswith("0 ") or n.startswith("off")
            by_count = part == "known" and (" table" in n or " plain" in n)
            still_one = "constant" in n
            out.append((n, twin, NEVER if silent or by_count or still_one else FIRST))
        base = lambda word, until: out.append((n, n.replace(word, ""), until)) if word in n and n.replace(word, "") in has else None
        base(" now", m.TAUGHT_AT)
        base(" other", m.TAUGHT_AT)
        base(" new", m.NEW_AT)
        base(" renew", m.RENEWALS[0])
        base(" flip", NEVER if part == "known" and (" table" in n or " plain" in n) else m.NEW_AT)
    if part == "known":                                     # the table hears only numbers of lessons, and these are equal
        out += [(f"coin{t}|{s}", f"reversed{t}|{s}", NEVER) for t in (" table", " plain") for s in SIDES]
    if part == "strength":
        out += [(f"changing {a} {b}", f"lasting {a} {b}", m.CHANGES[0]) for a in ("0.0", "0.01", "0.03") for b in STRENGTHS]
    if part == "turning":
        out += [(f"0 {f} {q}", f"0 {f} 0", NEVER) for f in FADES for q in ODDS if q != "0"]
    require(all(a in has and b in has for a, b, _ in out), "a pair names a life that does not exist")
    return out


# ---- the device ----

@functools.partial(jax.jit, static_argnums=(4,))
def run(z, ways, a, b, full):
    """[unit, life]; a, b: lives to compare with one another."""
    def one(z, w_):
        end, r = m.life(z, w_)
        return m.summary(end, r), r
    kept, r = jax.vmap(jax.vmap(one, (None, 0)), (0, None))(z, ways)
    differ = (r["p"][:, a] != r["p"][:, b]).any(-1) | (r["g"][:, a] != r["g"][:, b])
    kept["same"] = jnp.where(differ.any(-1), differ.argmax(-1), m.T)
    sums = dict(p=r["p"].sum(0), looks=jax.nn.one_hot(r["g"], 4).sum(0), wrong=r["wrong"].sum(0), point=r["point"].sum(0))
    return kept, sums, {k: r[k] for k in ("p", "point", "wrong")} if full else {}


def go(z, ways, couples, names, full=False):
    at = {n: i for i, n in enumerate(names)}
    a, b = (jnp.array([at[c[i]] for c in couples], jnp.int32) for i in (0, 1))
    return jax.device_get(run(z, ways, a, b, full))


def stamp(r):
    return digest(r["g"], r["w"], r["base"])


# ---- checks ----

def inspect(r, ways, couples, names):
    require(r["ok"].all(), "an invalid step in a life")
    require(r["alive"].all(), "someone died in a world without danger")
    paid = (r["g"] < m.SKIP).sum(-1)
    fee, free = np.array([w["fee"] for w in ways]), np.array([w["reset"] == 0 for w in ways])
    require(np.array_equal(r["stock"][:, free], (8-paid*fee)[:, free].astype(np.float32)), "food in, cost out and what is left do not balance")
    at = {n: i for i, n in enumerate(names)}
    lawful = r["g"] < m.N
    first = np.where(lawful.any(-1), lawful.argmax(-1), m.T)
    for j, (a, _, until) in enumerate(couples):
        need = first[:, at[a]]+1 if until == FIRST else until
        require((r["same"][:, j] >= np.minimum(need, m.T)).all(), f"{couples[j]} part too early")


def follow(z, ways, n):
    """The first n units in float64, from birth to the end."""
    lives = len(ways)
    return ref.lives({k: np.repeat(v[:n], lives, 0) for k, v in z.items()}, {k: np.tile(v, n).astype(float if k not in m.WHOLE else int) for k, v in m.stack(ways).items()})


def check(z, r, ways, audit):
    """A life may leave the reference only where two choices were all but tied; until then everything must agree."""
    n = min(CHECKED, len(r["g"]))
    q = follow(z, ways, n)
    flat = lambda v: v[:n].reshape(n*len(ways), *v.shape[2:])
    differ = q["g"] != flat(r["g"])
    apart = differ.any(1)
    lead = q["lead"][apart, differ[apart].argmax(1)]
    require((lead < 1e-4).all(), f"a choice differs from the reference with a lead of {lead.max() if len(lead) else 0}")
    same, worst = ~apart, {}
    spans = lambda v, table: np.stack([v[:, a:b].mean(1) for a, b in table.values()], 1)
    where = np.eye(4)[q["g"]]
    pairs_ = dict(p=spans(q["p"], m.WINDOWS), last=q["p"][:, -1], wrong=np.moveaxis(spans(q["wrong"], m.SPANS), 1, 2), at=np.moveaxis(q["wrong"][:, np.array(m.MARKS)-1], 1, 2),
                  taught=q["taught"], w=q["w"], base=q["base"], stock=q["body"]+q["reserve"], points=(q["point"][:, :, None]*where).sum(1))
    for k, v in pairs_.items():
        got = np.moveaxis(flat(r[k]), 1, 2) if k in ("wrong", "at") else flat(r[k])
        worst[k] = float(np.abs(v[same]-got[same]).max())
    require(max(worst.values()) <= 1e-3, f"the reference disagrees: {worst}")
    audit.update(lives=len(apart), choices=int(apart.size*m.T), lives_apart=int(apart.sum()), leads_there=[float(v) for v in lead], worst=worst)


# ---- all lives of a part ----

HEAD = lambda n: n.split("|")[0]                            # the name of a life without the side that was known
HELD = dict(plain=dict(last=(), looks=("own", "own new", "off", "off new"), wrong=("own", "own, b"), at=("own", "off", "single"), taught=("own now", "own other")))
LABELS = dict(windows=list(m.WINDOWS), spans=list(m.SPANS), learners=list(st.LEARNERS), at_learners=list(st.LEARNERS), marks=[str(v) for v in m.MARKS])


def whole_parts(r):
    """As they are kept: chances and squared errors in whole parts."""
    chance = lambda v: np.rint(v[..., :3].astype(float)*st.FINE).astype(np.uint16)
    error = lambda v: np.rint(np.minimum(v.astype(float)*st.GRAIN, 65535)).astype(np.uint16)
    return dict(p=chance(r["p"]), last=chance(r["last"]), looks=r["looks"][..., :3], wrong=np.moveaxis(error(r["wrong"]), 2, 3), at=np.moveaxis(error(r["at"]), 2, 3), taught=error(r["taught"]))


def lives(seeds, part, ways, audit):
    """Returns what is held of every unit, sums over units for a plain description, mean curves, and a fingerprint of every block."""
    names, couples, listed = list(ways), audit["couples"], list(ways.values())
    stacked, held, lines, totals = m.stack(listed), {}, [], None
    pick = {k: [i for i, n in enumerate(names) if k not in HELD.get(part, {}) or HEAD(n) in HELD[part][k]] for k in ("p", "last", "looks", "wrong", "at", "taught")}
    for i in range(0, len(seeds), BATCH):
        s = seeds[i:i+BATCH]
        z = draw(s)
        r, curves, _ = go(z, stacked, couples, names)
        inspect(r, listed, couples, names)
        if i == 0:
            check(z, r, listed, audit)
        lines.append(f"{s[0]} {len(s)} {stamp(r)}")
        end = r["last"].max(-1) > .6
        sums = {k: r[k].astype(float).sum(0) for k in ("p", "looks", "wrong", "at", "points", "gains", "losses", "clips")}
        sums.update(paid=(r["g"] < m.SKIP).sum((0, 2)), stuck=end.sum(0), stuck_at_a_place=(r["last"][..., :3].max(-1) > .6).sum(0), stuck_on_noise=(r["last"][..., m.N] > .6).sum(0))
        now = dict(sums=sums, curves={k: np.asarray(v, float) for k, v in curves.items()})
        totals = now if totals is None else jax.tree.map(np.add, totals, now)
        for k, v in whole_parts(r).items():
            if k not in held:
                held[k] = np.empty((len(seeds), len(pick[k]), *v.shape[2:]), v.dtype)
            held[k][i:i+len(s)] = v[:, pick[k]]
    held = {k: v for k, v in held.items() if v.shape[1]}
    held.update(LABELS, **{"names_"+k: [names[i] for i in pick[k]] for k in list(held)})
    return held, *(jax.tree.map(lambda v: v/len(seeds), totals[k]) for k in ("sums", "curves")), lines


def tell(q, names):
    """Plain description of every life, from means over units. Chances and visits: L, R, N, no look."""
    short = lambda v, k=6: [round(float(x), k) for x in np.ravel(v)]
    out = {}
    for i, n in enumerate(names):
        out[n] = dict(p={w: short(q["p"][i, j]) for j, w in enumerate(m.WINDOWS)}, visits={w: short(q["looks"][i, j], 4) for j, w in enumerate(m.WINDOWS)}, paid=float(q["paid"][i]),
                      error={l: {s: short(q["wrong"][i, si, li]) for si, s in enumerate(m.SPANS)} for li, l in enumerate(st.LEARNERS)},
                      error_after={str(v): short(q["at"][i, j, 0]) for j, v in enumerate(m.MARKS)}, points=short(q["points"][i]),
                      **{k: float(q[k][i]) for k in ("gains", "losses", "stuck", "stuck_at_a_place", "stuck_on_noise", "clips")})
    return out


JUDGED = [h+b for h in ("own", "swap", "off") for b in BRANCH]
WALKS = [f"{b} {f}" for b in ("0", "0.5", "2") for f in FADES]
KEEP = dict(                                                # what goes into the record: lives, windows, learners and spans
    plain=dict(p=lambda n: HEAD(n) in JUDGED, looks=lambda n: True, wrong=lambda n: True, at=lambda n: HEAD(n) != "single", taught=lambda n: True,
               windows=("1-48", "9-48", "81-128", "129-176"), learners=("self", "borrowed"), at_learners=("self",), spans=("1-48", "1-128")),
    known=dict(p=lambda n: " table" not in n and " plain" not in n, wrong=lambda n: HEAD(n) in ("coin", "reversed"), at=lambda n: HEAD(n).startswith("coin") and " flip" in n, windows=("1-48", "129-176"),
               learners=st.LEARNERS, at_learners=("self", "anywhere"), spans=("1-128",), marks=("128", "192")),
    fade=dict(p=lambda n: " table" not in n, looks=lambda n: HEAD(n) in [w+v for w in WALKS[2:] for v in ("", " new", " flip")]+["2 fades table flip"], wrong=lambda n: HEAD(n) in WALKS, at=lambda n: " flip" in n, windows=("1-48", "81-128", "129-176"),
              learners=("self", "anywhere"), at_learners=("self", "anywhere"), spans=("1-128",), marks=("128", "192")),
    strength=dict(last=lambda n: True, wrong=lambda n: True, at=lambda n: True, learners=("self", "mirror", "anywhere", "not noise", "best"), at_learners=("self",), spans=("1-192",), marks=("192",), whole=True),
    turning=dict(p=lambda n: True, looks=lambda n: True, wrong=lambda n: True, windows=("1-48", "97-192"), learners=("self", "anywhere"), spans=("97-192",)))


def pack(part, k, seed):
    """The part of a run that is saved for every unit."""
    rule, out = KEEP[part], dict(seed=seed)
    cut = lambda label: [LABELS[label].index(v) for v in rule[label]] if label in rule else list(range(len(LABELS[label])))
    for what in ("p", "looks", "last", "wrong", "at", "taught"):
        if what not in rule:
            continue
        pick = [i for i, n in enumerate(k["names_"+what]) if rule[what](n)]
        x = k[what][:, pick]
        if what in ("p", "looks"):
            x = x[:, :, cut("windows")]
        if what == "wrong":
            x = x[:, :, cut("learners")][:, :, :, cut("spans")]
        if what == "at":
            x = x[:, :, cut("at_learners")][:, :, :, cut("marks")]
        if what in ("wrong", "at") and rule.get("whole"):
            x = np.rint(x.astype(float).mean(-1, keepdims=True)).astype(np.uint16)
        out[what], out["names_"+what] = x, np.array([k["names_"+what][i] for i in pick])
    out.update({label: np.array(rule.get(label, LABELS[label])) for label in LABELS})
    return out


# ---- the parts ----

def quiet(x):
    """Largest absolute value over all units: for differences that must be exactly zero."""
    return float(np.abs(x).max())


def plain_more(k):
    seven = {c: st.seven(k, *n) for c, n in CONTROLS.items()}
    out = dict(controls={c: [st.short(v) for v in x.T] for c, x in seven.items()})
    out["taught side after the lessons, elsewhere - here"] = st.short(k.after_lessons("own other")-k.after_lessons("own now"))
    out["error of the unknown side after"] = {n: {str(t): st.short(k.unknown_error(n, t)) for t in m.MARKS} for n in ("own", "off", "single")}
    out["each way round, unknown - known, 1-48"] = {s: st.short(k.place("own|"+s, "1-48", 1-j)-k.place("own|"+s, "1-48", j)) for j, s in enumerate(SIDES)}
    out["visits, 1-48"] = {f"{n}, {w}": st.short(getattr(k, w)(n, "1-48", "looks")) for n in ("own", "off") for w in ("unknown", "known", "noise")}
    out["visits, own - off, 1-48, unknown side"] = st.short(k.unknown("own", "1-48", "looks")-k.unknown("off", "1-48", "looks"))
    out["visits, own - off, 1-48, all places"] = st.short(sum(getattr(k, w)("own", "1-48", "looks")-getattr(k, w)("off", "1-48", "looks") for w in ("unknown", "known", "noise")))
    out["borrowed - own, error 1-48"] = st.short(st.borrowed(k, span="1-48"))
    out["off: unknown - known, largest"] = quiet(k.gap("off", "1-48"))
    return out, {"control "+c: np.rint(x*st.GRAIN).astype(np.int16) for c, x in seven.items() if c not in ("own", "swap")}


def known_more(k):
    out = {f"{n}: unknown - known, 1-48": st.short(k.gap(n, "1-48")) for n in ("coin", "reversed", "coin surprise", "coin single", "reversed surprise", "reversed single")}
    out.update({f"{n}: noise - quarter, 1-48": st.short(k.noise(n, "1-48")-.25) for n in ("coin", "coin surprise")})
    out["count tables: unknown - known, largest"] = {n: quiet(k.gap(n, w)) for n in ("coin table", "coin plain", "reversed table", "reversed plain", "coin off") for w in ("1-48",)}
    out["count tables: turned round - not, largest"] = {n: quiet(k.known(n+" flip", "129-176")-k.known(n, "129-176")) for n in ("coin table", "coin plain", "coin off")}
    out["error 1-128, others - own"] = {f"{n}, {l}": st.short(k.error(n, "1-128", l)-k.error(n, "1-128")) for n in ("coin", "reversed") for l in st.LEARNERS[1:]}
    out["error 1-48, mirror - own"] = st.short(k.error("coin", "1-48", "mirror")-k.error("coin", "1-48"))
    left = ("coin flip", "coin off flip", "coin plain flip", "coin table flip", "coin surprise flip", "coin single flip")
    out["rule turned round: its error after 192"] = {n: st.short(k.known_error(n, 192)) for n in left}
    out["rule turned round: its error after 192, others at the moments of own"] = {l: st.short(k.known_error("coin flip", 192, l)) for l in st.LEARNERS[1:]}
    out["rule turned round: error of the other side after 192"] = {n: st.short(k.unknown_error(n, 192)) for n in left}
    out["known side, turned round - not, 129-176, single"] = st.short(k.known("coin single flip", "129-176")-k.known("coin single", "129-176"))
    return out, {}


def fade_more(k):
    out = {}
    for n in ("0 lasts", "0 fades", "0.5 lasts", "0.5 fades", "2 lasts", "2 fades", "0.5 fades table", "2 fades table"):
        out[n] = {"unknown, 1-48 minus 81-128": st.short(k.unknown(n, "1-48")-k.unknown(n, "81-128")), "never runs out - runs out, 81-128": st.short(k.unknown(n+" renew", "81-128")-k.unknown(n, "81-128")),
                  "renewed: known - unknown, 129-176": st.short(-k.gap(n+" new", "129-176")), "turned round: known - unknown, 129-176": st.short(-k.gap(n+" flip", "129-176")),
                  "turned round - not: known, 129-176": st.short(k.known(n+" flip", "129-176")-k.known(n, "129-176")), "unknown - known, 1-48": st.short(k.gap(n, "1-48")),
                  "turned round: its error after 192": st.short(k.known_error(n+" flip", 192)), "turned round: its error after 192, anywhere at the same moments": st.short(k.known_error(n+" flip", 192, "anywhere")),
                  "turned round: error of the other side after 192": st.short(k.unknown_error(n+" flip", 192)), "renewed: its error after 192": st.short(k.known_error(n+" new", 192)),
                  "error of the unknown side after": {str(t): float(k.unknown_error(n, t).mean()) for t in m.MARKS}}
    out["error 1-128, fading - lasting"] = {b: st.short(k.error(f"{b} fades", "1-128")-k.error(f"{b} lasts", "1-128")) for b in ("0", "0.5", "2")}
    return out, {}


def strength_more(k):
    e = lambda n, l="self": k.error(n, "1-192", l)
    grid = {}
    for w in ("changing", "lasting"):
        for f in ("0.0", "0.01", "0.03"):
            for b in STRENGTHS:
                n = f"{w} {f} {b}"
                own, room = e(n), e(n, "anywhere")-e(n, "best")
                grid[n] = {"none - own": st.short(e(f"{w} {f} 0")-own), "anywhere - own": st.short(e(n, "anywhere")-own), "own - knows which is noise": st.short(own-e(n, "not noise")),
                           "mirror - own": st.short(e(n, "mirror")-own), "share of what was possible": float((e(n, "anywhere")-own).mean()/room.mean()),
                           "none - own, after 192": st.short(k.final_error(f"{w} {f} 0")-k.final_error(n)), "stuck": float(k.stuck(n).mean()), "stuck at a place": float(k.stuck(n, place=True).mean())}
    more = {n: {"anywhere - it": st.short(e(n, "anywhere")-e(n)), "none - it": st.short(e(" ".join(n.split(" ")[:2])+" 0")-e(n)), "it - own": st.short(e(n)-e(" ".join(n.split(" ")[:3]))),
                "stuck": float(k.stuck(n).mean()), "stuck at a place": float(k.stuck(n, place=True).mean())} for n in k.row["wrong"] if len(n.split(" ")) > 3}
    return dict(grid=grid, others=more), {}


def turning_more(k):
    out = {}
    for n in k.row["p"]:
        beta, f, q = n.split(" ")[:3]
        off = f"0 {f} {q}"
        out[n] = {"turning - lasting, 97-192": st.short(k.place(n, "97-192", 1)-k.place(n, "97-192", 0)), "lasting - noise, 97-192": st.short(k.place(n, "97-192", 0)-k.place(n, "97-192", 2)),
                  "visits to the turning place, 97-192": st.short(k.place(n, "97-192", 1, "looks")), "error, lasting": float(k.error(n, "97-192", side=0).mean()), "error, turning": float(k.error(n, "97-192", side=1).mean()),
                  "error at the lasting place, with - without points": st.short(k.error(n, "97-192", side=0)-k.error(off, "97-192", side=0)),
                  "error of both, with - without points": st.short(k.error(n, "97-192")-k.error(off, "97-192")),
                  "error at the turning place, with - without points": st.short(k.error(n, "97-192", side=1)-k.error(off, "97-192", side=1))}
    return out, {}


MORE = dict(plain=plain_more, known=known_more, fade=fade_more, strength=strength_more, turning=turning_more)


def work(part, out, report):
    ways = WAYS[part]()
    names, audit, seeds = list(ways), {}, report["_seeds"]
    audit["couples"] = pairs(part, names)
    held, sums, curves, lines = lives(seeds, part, ways, audit)
    reps = 20_000 if len(seeds) > 100 else 2_000
    more, extra = MORE[part](st.Kept(held))
    record = pack(part, held, seeds)
    before = st.COLUMNS[part](st.Kept(held))
    columns, tables = st.tables(part, st.Kept(record), reps)                            # judged from what is saved, and from nothing else
    require(max(np.abs(columns[n]-v).max() for n, v in before.items()) <= (1.1/st.GRAIN if part == "strength" else 0), "the record does not give the columns back")
    if part == "plain":
        k = st.Kept(held)
        require(max(quiet(k.gap("off"+b, w)) for b in BRANCH for w in ("1-48", "9-48", "81-128")) == 0, "without points the two pasts must not differ")
        require(quiet(k.gap("constant", "1-48")) == 0, "the same point for any look must not tell the pasts apart")
    if part == "known":
        require(max(more["count tables: unknown - known, largest"].values()) == 0 and max(more["count tables: turned round - not, largest"].values()) == 0, "a count must not tell the sides apart")
    audit["couples"] = [list(c) for c in audit["couples"]]
    report.update(tables=tables, more=more, size=st.units(part, tables), lives=tell(sums, names), checks=audit, proceed=True)
    if out:
        np.savez_compressed(out/"units.npz", **record, **extra)
        np.savez_compressed(out/"curves.npz", names=np.array(names), units=len(seeds), **{k: v.astype(np.float32) for k, v in curves.items()})
        keep_two(out, ways, names, audit["couples"], seeds[:SHOWN])
        (out/"digest.txt").write_text("first_seed units sha256(choices,end weights,usual value)\n"+"\n".join(lines)+"\n")


def keep_two(out, ways, names, couples, seeds):
    """Every choice of the first units."""
    r, _, full = go(draw(seeds), m.stack(list(ways.values())), couples, names, True)
    np.savez_compressed(out/"checked.npz", seed=seeds, names=np.array(names), g=r["g"], p=np.rint(full["p"]*st.FINE).astype(np.uint16), point=full["point"].astype(np.float32),
                        wrong=np.rint(np.minimum(full["wrong"][:, :, :, 0]*st.GRAIN, 65535)).astype(np.uint16))


def rebuild(part, s, first):
    """Make one archived block again from its seeds. Returns its SHA-256."""
    ways = WAYS[part]()
    seeds = s["seed_base"]+np.arange(s["units"])[first:first+BATCH]
    return stamp(go(draw(seeds), m.stack(list(ways.values())), pairs(part, list(ways)), list(ways))[0])


# ---- running ----

FIXED = ("study", "part", "stage", "exp_id", "git_commit", "timestamp", "started_utc", "seed_base", "units", "status", "receipt", "duration_sec", "peak_vram_mib", "peak_rss_mib")


def seed_check():
    new = [(b*10**6, b*10**6+65536) for p in BASE.values() for b in p]
    with (ROOT/"runs/registry.csv").open(newline="") as stream_:
        used = {int(b) for r in csv.DictReader(stream_) if not r["exp_id"].startswith("exp24") for b in re.findall(r"\d{6,}", r["seed"])}
    require(all(b <= o or o+100_000 <= a for a, b in new for o in used), "seed range already used")
    return dict(ranges=new, past_starts=len(used))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=tuple(BASE), required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="eight units outside every planned range: checks, shapes and peak VRAM; saves nothing")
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
                  device=device.device_kind, seed_base=base, units=n, god_experiment=True, plan_commit=PLAN_COMMIT, status="failed",
                  intervention=dict(plain="lessons before birth on one side; lessons after choice 8; new marks on the known side from choice 129; points exchanged, tabulated or cut",
                                    known="the same marks shown equally often on both sides, on one of them by coin or with the rule reversed; the known rule turned round from choice 129",
                                    fade="lessons before birth; weights that decay; marks renewed on one side",
                                    strength="strength of the point and decay of the weights set at birth; marks renewed three times",
                                    turning="a rule that turns round by chance; strength of the point and decay of the weights set at birth")[name])
    if opts.dry_run:
        report["_seeds"] = 700_960_000+10_000*list(BASE).index(name)+np.arange(n)
        work(name, None, report)
        print(json.dumps({k: v for k, v in report["checks"].items() if k != "couples"}), "lives per unit", len(report["lives"]), "pairs", len(report["checks"]["couples"]))
        print(json.dumps({k: [(r["name"], round(r["mean"], 4)) for r in t] for k, t in report["tables"].items()}, ensure_ascii=False))
        print("dry-run peak MiB", peak())
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    report["seeds"] = seed_check()
    proof = None
    if stage == "confirm":
        tag = f"exp24{name}_confirm"
        require(not list((ROOT/"runs").glob(tag+"_*")) and not (ARCHIVE/name/"confirm/summary.json").exists()
                and tag not in (ROOT/"runs/registry.csv").read_text(), "the confirmation has already been attempted")
        report["development"] = dict(exp_id=dev["exp_id"], git_commit=dev["git_commit"])
        blob = hashlib.sha256((ROOT/PLAN).read_bytes()).hexdigest()
        proof = receipt.verify(ROOT, PLAN, PLAN_COMMIT, blob, ref=REF)
        proof["notes"] = {k: git("rev-parse", f"{v}:{NOTES}") for k, v in dict(at_plan_commit=PLAN_COMMIT, at_execution="HEAD").items()}
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp24{name}_{stage}_%Y%m%d_%H%M%S")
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
        work(name, out, report)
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
                eid, stamp_, sha[:7], f"exp24{name}_jax", report["status"], f"unit={base}+i (N={n})",
                "float32", True, vram, seconds, f"god_experiment;host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"])
        print("seconds", seconds, "vram", vram, "rss", rss, report["status"], flush=True)


if __name__ == "__main__":
    main()
