"""Phase 1 experiment 25 (part plain), 25B (free), 25C (change) and the extensions 25D (timing), 25E (aware), 25F (rare), 25G (patient), 25H (habit). Run on Linux via scripts/run_jax.sh."""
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
from fluctlight import forgetting_reference as ref, forgetting_stats as st, receipt
from fluctlight.models import forgetting as m
from fluctlight.nutrient_stats import require

PLAN, NOTES = "docs/experiments/phase1-forgetting.md", "docs/experiments/phase1-forgetting-execution.md"
PLAN_COMMIT = "bec1d1e4b766053cac3ad7fa51803634622ea1b6"
REF = "refs/heads/claude/phase1-forgetting"
ARCHIVE = ROOT/"docs/results/forgetting"
STUDY = dict(plain="25", free="25B", change="25C", timing="25D", aware="25E", rare="25F", patient="25G", habit="25H")
BASE = dict(plain=(270, 271, 272), free=(273, 274, 275), change=(276, 277, 278), timing=(279, 280, 281), aware=(282, 283, 284), rare=(285, 286, 287), patient=(288, 289, 290),
            habit=(291, 292, 293))
UNITS = (8, 1024, None)                                     # confirm: from development
STAGES = ("smoke", "dev", "confirm")
SLOTS = dict(plain=192, free=192, change=192, timing=192, aware=1536, rare=1536, patient=1536, habit=1536)
TESTS = dict(free=16, patient=16)                           # test examples drawn for every slot, else one
BATCH = dict(plain=512, free=512, change=512, timing=512, aware=256, rare=64, patient=128, habit=128)       # units at once
CHECKED, SHOWN = dict(plain=32, free=32, change=32, timing=32, aware=256, rare=32, patient=128, habit=128), 2       # units followed by the reference, units kept slot by slot
WHY = dict(plain="an action that puts one's own forecast back to zero, followed by a lesson; the schedule of lessons is fixed",
           free="lesson, erasing or rest at every slot; points on different accounts",
           change="the rule turns round by chance before each period; one example as a hint; one erasing may be chosen",
           timing="the same loss charged at the moment of erasing, with the next lesson, or three slots later whatever is done then; a rule that turns round by chance",
           aware="two sets of weights, chosen by how strong one's own forecast is; the body is put back at every slot",
           rare="how often the rule turns round, set at birth; the body is put back at every slot",
           patient="how much of the trace is left after a move, set at birth, with an equal learning speed; the body is put back at every slot",
           habit="weights set at birth so that lessons are frequent and erasing is rare; the body is put back at every slot")


# ---- draws, one stream per unit and purpose ----

def tape(seed, slots, tests):
    s = lambda purpose: stream(seed, purpose)
    lawful = lambda purpose, shape: np.where(s(purpose).random(shape) < m.SLIPS, -1, 1).astype(np.int8)
    more = lawful(9, (slots+1, tests-1)) if tests > 1 else np.empty((slots+1, 0), np.int8)
    return dict(rule=np.int8(s(0).integers(0, 2)*2-1), early=lawful(1, m.DRILL), v=np.concatenate([lawful(2, (slots, 1)), more[1:]], 1), z=lawful(3, slots),
                noise=s(4).gumbel(size=(slots, 3)).astype(np.float32), turn=s(5).random(slots).astype(np.float32), hint=lawful(6, slots//m.PERIOD),
                coin=s(7).integers(0, 2, (slots//m.PERIOD, 2), dtype=np.int8), exam=np.concatenate([lawful(8, 1), more[0]]), fresh=lawful(10, 64), order=s(11).random(slots).astype(np.float32))


def draw(seeds, part):
    return stack([tape(s, SLOTS[part], TESTS.get(part, 1)) for s in seeds])


# ---- ways of living ----

PAY = dict(G=m.GAIN, D=m.DEBT, B=m.BALANCE, I=m.AT_ONCE, J=m.OLD_TEST, L=m.LATER, W=m.DELAYED)


def usual(**k):
    """The conditions that 25 and 25B share."""
    way = functools.partial(m.way, **k)
    out = {n: way(points=PAY[n]) for n in "GDB"}
    out.update({f"{n} sham": way(points=PAY[n], erase=m.SHAM) for n in "GDB"})
    out.update({"off": way(beta=0.), "off sham": way(beta=0., erase=m.SHAM), "none": way(erase=m.NONE)})
    for name, x in {"new": dict(taught=0), "strong": dict(beta=2.), "fades": dict(alpha=.01)}.items():
        out.update({f"{n} {name}": way(points=PAY[n[0]], erase=m.SHAM if "sham" in n else m.REAL, **x) for n in ("G", "D", "G sham")})
    return out


def plain_ways():
    out = usual()
    out.update({f"pays {n}": m.way(points=m.FIXED, erase=m.SHAM, favoured=i) for i, n in enumerate(("keeping", "erasing"))})
    for n in ("G", "D", "B", "G sham"):
        out.update({f"{n} {w} first": m.way(points=PAY[n[0]], erase=m.SHAM if "sham" in n else m.REAL, first=i) for i, w in enumerate(("keeps", "erases"))})
    return out


def free_ways():
    out = usual(task=m.FREE)
    out.update({"none D": m.way(task=m.FREE, erase=m.NONE, points=m.DEBT), "off new": m.way(task=m.FREE, beta=0., taught=0)})
    out.update({f"{n} strong fades": m.way(task=m.FREE, points=PAY[n[0]], erase=m.SHAM if "sham" in n else m.REAL, beta=2., alpha=.01) for n in ("G", "D", "G sham")})
    out.update({f"{n} {k} tests": m.way(task=m.FREE, points=PAY[n], tests=k) for n in "GDB" for k in (4, 16)})
    return out


def change_ways():
    way = functools.partial(m.way, world=m.BY_PERIOD, h=.5, cue=m.MATCH)
    out = {n: way(points=PAY[n]) for n in "GDB"}
    out.update({"off": way(beta=0.), "G sham": way(erase=m.SHAM), "D sham": way(points=m.DEBT, erase=m.SHAM), "D coin": way(points=m.DEBT, cue=m.COIN),
                "never": way(mind=m.NEVER), "always": way(mind=m.ALWAYS), "rule": way(mind=m.RULE), "G new": way(taught=0), "D new": way(points=m.DEBT, taught=0)})
    return out


def timing_ways():
    out = {}
    for w, x in {"": {}, " turning": dict(world=m.BY_SLOT, h=1/32)}.items():
        way = functools.partial(m.way, task=m.FREE, **x)
        out.update({n+w: way(points=PAY[n]) for n in "GDIJBLW"})
        out.update({"G sham"+w: way(erase=m.SHAM), "off"+w: way(beta=0.)})
    return out


def aware_ways():
    out = {}
    for w, x in {"": {}, " sees": dict(cue=m.SURE)}.items():
        way = functools.partial(m.way, task=m.FREE, reset=1, **x)
        out.update({n+w: way(points=PAY[n]) for n in "GDI"})
        out.update({"G sham"+w: way(erase=m.SHAM), "off"+w: way(beta=0.)})
    return out


CHANCES = dict(zip(st.ODDS, (1/2, 1/4, 1/8, 1/16, 1/32, 1/64, 0.)))


def rare_ways():
    out = {}
    for q, h in CHANCES.items():
        way = functools.partial(m.way, world=m.BY_PERIOD, h=h, cue=m.MATCH, reset=1)
        out.update({f"{n} {q}": w for n, w in {"G": way(), "D": way(points=m.DEBT), "D coin": way(points=m.DEBT, cue=m.COIN), "G sham": way(erase=m.SHAM), "off": way(beta=0.),
                                               "never": way(mind=m.NEVER), "always": way(mind=m.ALWAYS), "rule": way(mind=m.RULE)}.items()})
    return out


def patient_ways():
    out = {}
    for name, left in ((".5", .5), (".8", .8), (".95", .95)):
        way = functools.partial(m.way, task=m.FREE, reset=1, left=left, pace=m.reach(.8)/m.reach(left))
        out.update({f"{n} {name}": way(points=PAY[n]) for n in "GDI"})
        out.update({f"G sham {name}": way(erase=m.SHAM), f"off {name}": way(beta=0.)})
        out.update({f"{n} {name} 16 tests": way(points=PAY[n], tests=16) for n in "GI" if left != .8})
    return out


def habit_ways():
    out = {}
    for w, x in {"": {}, " sees": dict(cue=m.SURE), " .5": dict(left=.5, pace=m.reach(.8)/m.reach(.5)), " .95": dict(left=.95, pace=m.reach(.8)/m.reach(.95))}.items():
        way = functools.partial(m.way, task=m.FREE, reset=1, habit=1, **x)
        out.update({n+w: way(points=PAY[n]) for n in ("GDI" if "." not in w else "GI")})
        out.update({"G sham"+w: way(erase=m.SHAM), "off"+w: way(beta=0.)})
    return out


WAYS = dict(plain=plain_ways, free=free_ways, change=change_ways, timing=timing_ways, aware=aware_ways, rare=rare_ways, patient=patient_ways, habit=habit_ways)


def twins(names):
    """Lives that must be the same in every choice and every chance: what cannot reach the choice must not show in it."""
    couples = [("G sham", "D sham"), ("off", "off sham"), ("none", "none D"), ("off", "off turning")]
    return [c for c in couples if set(c) <= set(names)]


# ---- the device ----

@jax.jit
def run(z, ways):
    """[unit, life]"""
    def one(z, w_):
        end, r = m.life(z, w_)
        own = jnp.where(w_["erase"] == m.REAL, 0, 1)
        return m.summary(z, w_, end, r), dict(chance=r["chance"], which=r["which"], e=r["e"], own=r["e"][:, own], point=r["point"], mine=r["mine"], turned=r["turned"])
    return jax.vmap(jax.vmap(one, (None, 0)), (0, None))(z, ways)


@jax.jit
def totals(r, kept):
    """Sums over units at every slot, and of everything that is kept."""
    g = jax.nn.one_hot(kept["g"], 3)
    return dict(chance=r["chance"].sum(0), did=g.sum(0), e=r["e"].sum(0), own=r["own"].sum(0), point=r["point"].sum(0), certain=r["which"].astype(jnp.float32).sum(0))


def go(z, ways, full=False):
    kept, r = run(z, ways)
    return jax.device_get((kept, totals(r, kept), r if full else {}))


def stamp(r):
    return digest(r["g"], r["w"], r["base"])


# ---- checks ----

def inspect(r, ways, names):
    require(r["ok"].all(), "an invalid step in a life")
    require(r["alive"].all(), "someone died in a world without danger")
    lessons = np.where([w["task"] == m.FREE for w in ways], (r["g"] == m.LESSON).sum(-1), r["g"].shape[-1])
    paid = lessons+(r["g"] == m.ERASE).sum(-1)
    kept = np.array([w["reset"] == 0 for w in ways])
    require(np.array_equal(r["stock"][:, kept], (8-paid*m.PRICE)[:, kept].astype(np.float32)), "food in, cost out and what is left do not balance")
    require(np.abs(r["unbalanced"]).max() < .01, f"points and errors do not balance: {np.abs(r['unbalanced']).max()}")
    works = np.array([w["erase"] == m.REAL for w in ways])
    require(np.abs(r["branch_gap_check"][:, works]).max() < 1e-4, "the two branches do not follow the derived identity")
    at = {n: i for i, n in enumerate(names)}
    for a, b in twins(names):
        for k in ("g", "late", "w", "stock"):
            require(np.array_equal(r[k][:, at[a]], r[k][:, at[b]]), f"{a} and {b} differ in {k}")


def follow(z, ways, n):
    """The first n units in float64, from birth to the end."""
    lives = len(ways)
    return ref.lives({k: np.repeat(v[:n], lives, 0) for k, v in z.items()}, {k: np.tile(v, n).astype(float if k not in m.WHOLE else int) for k, v in m.stack(ways).items()})


def compare(z, r, full, ways, n):
    """The first n units once more in float64, from birth to the end, never put back on the recorded path. Returns the reference and, for every life, how far the run is from it.

    An individual that reacts to its own habits lets rounding grow, so two calculations of a long life part at last. They should part only where
    the chosen answer led by no more than the chances already differed, and that difference should have grown without a jump."""
    q = follow(z, ways, n)
    flat = lambda v: np.asarray(v)[:n].reshape(n*len(ways), *v.shape[2:])
    slots = q["g"].shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.nan_to_num(np.abs(np.log(q["chance"])-np.log(flat(full["chance"]).astype(float))), posinf=0.).max((-1, -2))
    differ = q["g"] != flat(r["g"])
    apart = differ.any(1)
    at = np.where(apart, differ.argmax(1), slots)
    together = np.arange(slots) <= at[:, None]              # chances are settled before the choice, so the slot of the first difference still counts
    so_far = np.maximum.accumulate(gap, 1)
    fold = np.tile([2. if w["left"] < .9 else 6. for w in ways], n)      # with a long trace one point moves many past answers at once
    here = np.arange(len(at)), np.minimum(at, slots-1)
    late = np.arange(slots) >= slots//2
    free = flat(np.broadcast_to(np.array([w["task"] == m.FREE for w in ways]), r["alive"].shape))
    asked = free[:, None] | (np.arange(slots) % m.PERIOD == 0)
    mean = lambda x, on: (x*on.reshape(*on.shape, *[1]*(x.ndim-2))).sum(1)/on.sum(1).reshape(-1, *[1]*(x.ndim-2))
    want = dict(late=mean(q["chance"], asked & late), e=q["e"].mean(1), e_late=q["e"][:, late].mean(1), e_end=q["e"][:, -1], w=q["w"], base=q["base"], stock=q["body"]+q["reserve"], fell=q["fell"], lost=q["lost"],
                push=q["push"], points=q["points"])
    off = {k: np.maximum(np.abs(v-flat(r[k]))-3e-5*np.abs(v), 0).reshape(len(at), -1).max(1) for k, v in want.items()}     # a long sum in float32 is only as fine as its size
    return want, dict(apart=apart, at=at, jump=np.where(together[:, 1:], gap[:, 1:]-fold[:, None]*so_far[:, :-1], 0.).max(1), most=np.where(together, gap, 0.).max(1),
                      lead=np.where(apart, q["lead"][here], 0.), allowed=np.where(apart, 1e-4+2*gap[here], 0.), off=off)


def slack(k, most, slots):
    """How far a number may be from the reference where both made the same choices: a short life must agree outright."""
    return 2e-3+(np.where(slots > 192, 20*most, 0.) if k in ("late", "w", "base", "push") else 0.)


def check(part, z, r, full, ways, audit):
    """Wrong numbers stop the run. How rounding grew is only judged and written down (`beyond`): stopping there would open the seeds for nothing."""
    n, slots = min(CHECKED[part], len(r["g"])), r["g"].shape[-1]
    want, d = compare(z, r, full, ways, n)
    apart, same = d["apart"], ~d["apart"]
    beyond = [text for bad, text in ((d["jump"].max() >= 1e-5, f"the chances leave the reference in one step: {d['jump'].max()}"),
                                     ((d["lead"] > d["allowed"]).any(), f"a choice differs from the reference with a lead of {d['lead'].max()}"),
                                     (slots <= 192 and d["most"].max() >= 1e-4, f"the chances of a short life differ by {d['most'].max()}")) if bad]
    worst = {k: float(v[same].max(initial=0.)) for k, v in d["off"].items()}
    for k, v in d["off"].items():
        require((v <= slack(k, d["most"], slots))[same].all(), f"the reference disagrees: {k} {worst[k]}")
    audit.update(lives=len(apart), choices=int(apart.size*slots), lives_apart=int(apart.sum()), first_difference=[int(v) for v in np.sort(d["at"][apart])[:3]], widest_lead_there=float(d["lead"].max()),
                 widest_gap_while_together=float(d["most"].max()), largest_step_beyond_allowed=float(d["jump"].max()), worst=worst, beyond=beyond)
    if slots > 192:                                         # and the averages that are judged, with every life in float64
        names = list(WAYS[part]())
        other = {k: whole_parts(k, want[k].reshape(n, len(ways), *want[k].shape[1:])) for k in KEEP[part] if k in want}
        mine = {k: whole_parts(k, r[k][:n]) for k in other}
        if set(KEEP[part]) == set(other):
            x, y = (st.COLUMNS[part](st.Kept(dict(v, **{"names_"+k: names for k in v}))) for v in (mine, other))
            audit["columns_float32_minus_float64"] = {row[0]: dict(mean=float(c.mean()), error=float(c.std(ddof=1)/np.sqrt(n))) for row, c in zip(st.ROWS[part], (x-y).T)}
            require(all(abs(v["mean"]) <= 4*v["error"]+1e-4 for v in audit["columns_float32_minus_float64"].values()), "single and double precision differ on average")


# ---- all lives of a part ----

FOLLOWED = dict(                                            # lives whose every choice goes into the record
    plain=None, change=None, free=("G", "D", "B", "G sham", "off", "none", "G new", "D new"), timing=("G", "D", "I", "J", "L", "W", "G turning", "I turning"), aware=(), rare=("G 1/2", "D 1/2", "D 1/32"), patient=(), habit=())
KEEP = dict(                                                # numbers per unit that go into the record, and for which lives (None: all)
    plain=dict(late=None, e_late=None, odds=lambda n: n.endswith("first"), first=lambda n: n.endswith("first"), e_first=lambda n: n.endswith("first")),
    free=dict(late=None, e=None, e_end=("G", "D", "B", "G sham", "off", "none"), fell=None, lost=("G", "D", "B", "G sham", "off")),
    change=dict(late=None, e_late=None, branch_p=None, branch_error=None, branch_mixed=("G", "D", "B", "D coin"), branch_by_hint=("G", "D", "never", "always", "rule")),
    timing=dict(late=None, e=None, fell=None, e_turned=lambda n: "turning" in n),
    aware=dict(late=None, e_late=None, e_end=None),
    patient=dict(late=None, e_late=None, e_end=None),
    habit=dict(late=None, e_late=None, e_end=None),
    rare=dict(late=None, e_late=("G 1/2", "D 1/2", "D 1/32"), branch_p=("G 1/2", "D 1/2", "G 1/32", "D 1/32"), branch_error=None))

def whole_parts(what, v):
    """As they are kept: chances and squared errors in whole parts, counts as they are."""
    v = np.asarray(v)
    if what in st.CHANCES:
        return np.rint(v.astype(float)*st.FINE).astype(np.uint16)
    if what in st.ERRORS:
        return np.rint(np.minimum(v.astype(float)*st.GRAIN, 65535)).astype(np.uint16)
    return v.astype(np.uint16) if what == "fell" else v.astype(np.float32)


def fits(rule, name):
    return rule is None or (rule(name) if callable(rule) else name in rule)


def lives(seeds, part, ways, audit):
    """Returns what is held of every unit, sums for a plain description, mean curves, choices of the followed lives, their draws, and a fingerprint of every block."""
    names, listed = list(ways), list(ways.values())
    stacked, lines, sums, held = m.stack(listed), [], None, {}
    pick = {k: [i for i, n in enumerate(names) if fits(rule, n)] for k, rule in KEEP[part].items()}
    ours = [i for i, n in enumerate(names) if fits(FOLLOWED[part], n)]
    choices, drawn = np.empty((len(seeds), len(ours), SLOTS[part]), np.uint8), []
    for i in range(0, len(seeds), BATCH[part]):
        s = seeds[i:i+BATCH[part]]
        z = draw(s, part)
        r, curves, full = go(z, stacked, i == 0)
        inspect(r, listed, names)
        if i == 0:
            check(part, z, r, full, listed, audit)
            del full
        lines.append(f"{s[0]} {len(s)} {stamp(r)}")
        works = [i for i, w in enumerate(listed) if w["erase"] == m.REAL]
        for k, v in dict(unbalanced=r["unbalanced"], branch_identity=r["branch_gap_check"][:, works]).items():
            audit[k] = max(audit.get(k, 0.), float(np.abs(v).max()))
        most = r["end"].max((-1, -2)) if part in ("plain", "free", "timing") else np.zeros(r["alive"].shape)
        now = {k: np.nansum(r[k].astype(float), 0) for k in ("late", "early", "e", "e_late", "e_end", "fell", "lost", "push", "points", "counts", "clips", "stock", "odds", "first", "e_first", "turns", "known", "blank_share",
                                                             "branch_p", "branch_error", "branch_mixed", "branch_by_hint", "branch_right", "branch_split")}
        now.update(e_turned=np.nansum(r["e_turned"], 0), with_turns=np.isfinite(r["e_turned"]).sum(0), stuck=(most > .6).sum(0), did=np.stack([(r["g"] == c).sum((0, 2)) for c in range(3)], -1),
                   open=r["blank"].sum(0), curves=curves)
        sums = now if sums is None else jax.tree.map(lambda a, b: a+np.asarray(b, float), sums, now)
        for k, rows in pick.items():
            v = whole_parts(k, r[k][:, rows])
            held.setdefault(k, np.empty((len(seeds), *v.shape[1:]), v.dtype))[i:i+len(s)] = v
        choices[i:i+len(s)] = r["g"][:, ours]
        if ours:
            drawn.append({k: z[k] if k != "v" else z[k][:, :, :1] for k in ("rule", "early", "v", "z", "exam", "turn", "order", "fresh")})
    held.update({"names_"+k: np.array([names[i] for i in rows]) for k, rows in pick.items()})
    curves = {k: np.asarray(v, float)/len(seeds) for k, v in sums.pop("curves").items()}
    drawn = {k: np.concatenate([d[k] for d in drawn]) for k in drawn[0]} if drawn else {}
    return held, sums, curves, ([names[i] for i in ours], choices), drawn, lines


def tell(q, names, n):
    """Plain description of every life, from means over units. Chances and counts: lesson (or keep), erase, rest."""
    short = lambda v: np.round(np.asarray(v, float)/n, 6).tolist()
    keys = ("late", "early", "e", "e_late", "e_end", "fell", "lost", "push", "points", "counts", "did", "stuck", "open", "clips", "stock", "odds", "first", "e_first", "turns", "known", "blank_share",
            "branch_p", "branch_error", "branch_mixed", "branch_by_hint", "branch_right", "branch_split")
    out = {a: {k: short(q[k][i]) for k in keys} for i, a in enumerate(names)}
    for i, a in enumerate(names):
        out[a]["e_turned"] = float(q["e_turned"][i]/max(q["with_turns"][i], 1))
        for k, v in out[a].items():
            if not np.isfinite(np.asarray(v, float)).all():
                out[a][k] = None
    return out


# ---- what happened between the choices ----

def chapter(w, z, g):
    """Rounds, waits and losses of a followed life, from its choices and the draws alone: one number per unit, and sums with what they are divided by."""
    periods, (n, slots), turns = w["task"] == m.PERIODS, g.shape, None
    if w["world"] != m.STILL:
        turns = (z["turn"] < np.float32(w["h"])) & ((w["world"] == m.BY_SLOT) | (np.arange(slots) % m.PERIOD == 0))
    h = st.history(z, g, periods, w["erase"] == m.REAL, w["taught"] > 0, turns)
    works = h if w["erase"] == m.REAL else st.history(z, g, periods, True, w["taught"] > 0, turns)      # of a sham life: what its schedule would have done
    e = lambda x: (x-m.TRUE*h["rule"])**2
    falls, lesson, at_birth = g == m.ERASE, periods | (g == m.LESSON), (h["birth"]-m.TRUE*z["rule"])**2 <= .1
    one = dict(lessons=lesson.sum(1), erased=falls.sum(1), lost=np.where(falls, .64-e(h["start"]), 0).sum(1), already_zero=(falls & (h["start"] == 0)).sum(1))
    two = dict(learned_when_erased=((falls & (e(h["start"]) <= .1)).sum(), falls.sum()), learned_at_birth=(at_birth.sum(), n), never_learned=((~at_birth & ~(e(h["after"]) <= .1).any(1)).sum(), n))
    for limit in (.05, .1, .2):
        r = st.rounds(works, g, limit, turns is not None)
        one[f"rounds at {limit}"] = r["done"]
        if limit == .1:
            require(np.array_equal(r["done"], np.maximum((falls & (e(works["start"]) <= limit)).sum(1)-1, 0)), "two ways of counting rounds disagree")
            one["learned_again"], own = r["again"], r["done"]
            two.update(open_at_end=(r["open"].sum(), n), open_since=(r["since"][r["open"]].sum(), r["open"].sum()), wait=(np.nansum(r["wait"]), np.isfinite(r["wait"]).sum()))
    now = e(works["after"]) <= .1                           # learned only if it holds after two slots in a row
    held = np.concatenate([at_birth[:, None] & now[:, :1], now[:, 1:] & now[:, :-1]], 1)
    known = np.concatenate([at_birth[:, None], held[:, :-1]], 1) & falls & (e(works["start"]) <= .1)
    one["rounds, learned twice in a row"] = np.maximum(known.sum(1)-1, 0)
    if not periods:                                         # slots from erasing to the next lesson, and lives that end without one
        at, waits, many = np.full(n, -1), np.zeros(n), np.zeros(n)
        for t in range(slots):
            at = np.where(falls[:, t] & (at < 0), t, at)
            hit = lesson[:, t] & (at >= 0)
            waits, many, at = waits+np.where(hit, t-at, 0), many+hit, np.where(hit, -1, at)
        two.update(slots_to_next_lesson=(waits.sum(), many.sum()), unsettled=((at >= 0).sum(), n))
        if w["erase"] != m.NONE:                            # exchange erasing and rest among the slots without a lesson, numbers unchanged
            rank = np.where(lesson, 2., z["order"]).argsort(1).argsort(1)
            mixed = np.where(lesson, 0, np.where(rank < falls.sum(1)[:, None], 1, 2)).astype(np.uint8)
            one["rounds, own - erasing and rest exchanged"] = own-st.rounds(st.history(z, mixed, False, True, w["taught"] > 0, turns), mixed, .1, turns is not None)["done"]
    if periods and turns is not None:                       # error at the 1st to 8th slot of the later periods, by whether the rule has just turned round
        half = slots//m.PERIOD//2
        by_slot, new = e(h["after"]).reshape(n, -1, m.PERIOD)[:, half:], turns[:, ::m.PERIOD][:, half:]
        two.update({f"error within a period, rule {k}": (by_slot[on].sum(0), on.sum()) for k, on in (("stayed", ~new), ("turned", new))})
    if turns is None:                                       # losses on the lessons of childhood and on examples nobody used
        loss = lambda x: (1-2*(x*z["rule"][:, None]).mean(1)[:, None]*h["after"]+h["after"]**2).sum()
        two.update({"loss on childhood examples": (loss(z["early"]), g.size), "loss on unseen examples": (loss(z["fresh"]), g.size), "error + 0.36": (e(h["after"]).sum()+.36*g.size, g.size)})
    return one, two


def story(z, names, choices, ways, block=1024):
    """The same for all units, a block at a time: a long life fills the memory."""
    out = {}
    for j, name in enumerate(names):
        got = [chapter(ways[name], {k: v[i:i+block] for k, v in z.items()}, choices[i:i+block, j]) for i in range(0, len(choices), block)]
        out[name] = {k: st.short(np.concatenate([one[k] for one, _ in got])) for k in got[0][0]}
        for k in got[0][1]:
            total, by = (sum(np.asarray(two[k][i], float) for _, two in got) for i in (0, 1))
            out[name][k] = (total/by).tolist() if by > 0 else None
    return out


def differences(part, k, ways):
    """Differences that are told but not judged."""
    d = lambda a, b: st.short(a-b)
    if part == "plain":
        odds = lambda n, i: k.of("odds", n+" erases first", i)-k.of("odds", n+" keeps first", i)
        out = {f"log odds of erasing, erased first - kept first, after {s} slots: {n}": st.short(odds(n, i)) for i, s in enumerate((1, 8)) for n in ("G", "D", "B", "G sham")}
        out.update({f"the same minus that of the sham, after {s} slots: {n}": d(odds(n, i), odds("G sham", i)) for i, s in enumerate((1, 8)) for n in ("G", "D", "B")})
        out.update({f"first point, erased - kept: {n}": d(k.of("first", n+" erases first"), k.of("first", n+" keeps first")) for n in ("G", "D", "B")})
        out.update({f"error after {s} slots, erased - kept: {n}": d(k.of("e_first", n+" erases first", i), k.of("e_first", n+" keeps first", i)) for i, s in enumerate((1, 8)) for n in ("G", "G sham")})
        out["control: chance of erasing, erasing pays - keeping pays"] = d(k.chance("pays erasing"), k.chance("pays keeping"))
        out.update({f"chance of erasing, {a} - {b}": d(k.chance(a), k.chance(b)) for a, b in (("D", "D sham"), ("B", "D"), ("B", "B sham"), ("off", "G sham"), ("G new", "G sham new"), ("G new", "D new"), ("G strong", "D strong"),
                                                                                               ("G strong", "G sham strong"), ("G fades", "D fades"), ("G fades", "G sham fades"))})
        out.update({f"error, {a} - {b}": d(k.error(a, what="e_late"), k.error(b, what="e_late")) for a, b in (("G", "off"), ("D", "off"), ("B", "D"), ("G strong", "D strong"), ("G fades", "D fades"), ("G", "none"), ("D", "none"))})
        return out
    if part == "free":
        out = {f"{what}, {a} - {b}": d(f(a), f(b)) for what, f in (("chance of erasing", k.chance), ("chance of a lesson", lambda n: k.chance(n, 0)), ("rounds", k.rounds), ("error", k.error))
               for a, b in (("G", "off"), ("D", "off"), ("B", "off"), ("G", "D"), ("G", "B"), ("D", "B"), ("D", "G sham"), ("G new", "D new"), ("G new", "off new"), ("D new", "off new"), ("G strong", "D strong"), ("G fades", "D fades"),
                            ("G strong fades", "D strong fades"), ("G 16 tests", "D 16 tests"), ("B 16 tests", "D 16 tests"), ("B 4 tests", "D 4 tests"), ("G 16 tests", "G"), ("D 16 tests", "D"), ("B 16 tests", "B"))}
        out.update({f"error, {n} - the same schedule without erasing": d(k.error(n), k.error(n, st.SHAM)) for n in ("G", "D", "B", "off")})
        out["rounds, D - the schedule of the sham"] = d(k.rounds("D"), k.rounds("G sham"))
        return out
    if part == "change":
        out = {f"error after the first lesson, {a} - {b}": d(k.mean_error(a), k.mean_error(b)) for a, b in (("D", "always"), ("D", "rule"), ("D", "never"), ("G", "never"), ("G", "D"), ("off", "D"), ("B", "D"), ("D coin", "D"), ("G new", "D new"))}
        out.update({f"rule {w}: error, {a} - {b}": d(k.branch(a, "error", i), k.branch(b, "error", i)) for i, w in enumerate(("stays", "turned")) for a, b in (("D", "never"), ("D", "always"), ("D", "rule"), ("B", "D"), ("off", "D"))})
        out.update({f"error over whole periods, {a} - {b}": d(k.error(a, what="e_late"), k.error(b, what="e_late")) for a, b in (("G", "D"), ("D", "always"), ("D", "rule"), ("D", "never"), ("off", "D"))})
        out.update({f"chance of erasing, hint does not fit - fits: {n}": d(k.chance(n, which=1), k.chance(n)) for n in ("G", "D", "B", "off", "D coin")})
        out.update({f"rule stays, error when the hint is an exception, {n} - never": d(k.of("branch_by_hint", n, 0, 1), k.of("branch_by_hint", "never", 0, 1)) for n in ("G", "D", "always", "rule")})
        return out
    if part == "timing":
        out = {f"{what}, {a}{w} - {b}{w}": d(f(a+w), f(b+w)) for what, f in (("chance of erasing", k.chance), ("chance of a lesson", lambda n: k.chance(n, 0)), ("rounds", k.rounds), ("error", k.error)) for w in ("", " turning")
               for a, b in (("G", "I"), ("D", "I"), ("J", "I"), ("L", "I"), ("L", "D"), ("W", "I"), ("L", "W"), ("G", "D"), ("off", "I"), ("off", "D"), ("off", "G"), ("B", "D"))}
        out.update({f"error in the 16 slots after a turn, {a} - {b}": st.short((lambda x: x[np.isfinite(x)])(k.of("e_turned", a+" turning")-k.of("e_turned", b+" turning"))) for a, b in (("I", "G"), ("D", "G"), ("J", "I"), ("L", "I"), ("off", "I"), ("G sham", "G"), ("I", "D"))})
        return out
    if part == "patient":
        e, times = lambda n: k.error(n, what="e_late"), (".5", ".8", ".95")
        out = {f"{what}, {t}: {a} - {b}": d(f(f"{a} {t}"), f(f"{b} {t}")) for what, f in (("error", e), ("chance of erasing", k.chance), ("chance of a lesson", lambda n: k.chance(n, 0))) for t in times
               for a, b in (("G", "I"), ("D", "I"), ("G", "D"), ("G", "off"), ("D", "off"), ("I", "off"), ("G", "G sham"))}
        out.update({f"{what}, {n}: {a} - {b}": d(f(f"{n} {a}"), f(f"{n} {b}")) for what, f in (("error", e), ("chance of erasing", k.chance)) for n in ("G", "D", "I", "off") for a, b in ((".8", ".5"), (".95", ".8"), (".95", ".5"))})
        out.update({f"{what}, {n} with 16 tests: .95 - .5": d(f(f"{n} .95 16 tests"), f(f"{n} .5 16 tests")) for what, f in (("error", e), ("chance of erasing", k.chance)) for n in "GI"})
        out["error, .95 with 16 tests: G - I"] = d(e("G .95 16 tests"), e("I .95 16 tests"))
        return out
    if part == "aware":
        e = lambda n: k.error(n, what="e_late")
        out = {f"error, {a} - {b}": d(e(a), e(b)) for a, b in (("G", "I"), ("D", "I"), ("G", "off"), ("D", "off"), ("I", "off"), ("G sees", "D sees"), ("G sees", "off sees"), ("D sees", "off sees"), ("I sees", "I"), ("D sees", "D"), ("off sees", "off"), ("G sham sees", "G sham"))}
        out.update({f"chance of erasing when {w}, {n} - sham": d(k.chance(n+" sees", which=i), k.chance("G sham sees", which=i)) for i, w in enumerate(("not certain", "certain")) for n in "GDI"})
        out.update({f"chance of a lesson when {w}, {n} - no points": d(k.chance(n+" sees", 0, i), k.chance("off sees", 0, i)) for i, w in enumerate(("not certain", "certain")) for n in "GDI"})
        out.update({f"chance of erasing, {n} - sham": d(k.chance(n), k.chance("G sham")) for n in "GDI"})
        return out
    if part == "habit":
        does = ("error", lambda n: k.error(n, what="e_late")), ("chance of erasing", k.chance), ("chance of a lesson", lambda n: k.chance(n, 0))
        out = {f"{what}, {a}{w} - {b}{w}": d(f(a+w), f(b+w)) for what, f in does for w in ("", " sees", " .5", " .95") for a, b in (("G", "off"), ("D", "off"), ("I", "off"), ("G", "G sham"), ("G", "I"), ("G", "D"))
               if "D" not in (a, b) or "." not in w}
        out.update({f"{what}, {n}: sees - does not": d(f(n+" sees"), f(n)) for what, f in does for n in ("G", "D", "I", "G sham", "off")})
        out.update({f"{what}, {n}: trace .95 - .5": d(f(n+" .95"), f(n+" .5")) for what, f in does for n in ("G", "I", "G sham", "off")})
        out.update({f"chance of erasing when {w}, {n} - sham": d(k.chance(n+" sees", which=i), k.chance("G sham sees", which=i)) for i, w in enumerate(("not certain", "certain")) for n in "GDI"})
        out.update({f"share of lives that erase in more than a tenth of the later slots: {n}": st.short((k.chance(n) > .1).astype(float)) for n in ways if "sees" not in n})
        return out
    out = {}
    for q, h in CHANCES.items():
        r = lambda n, q=q, h=h: k.mean_error(f"{n} {q}", h)
        out.update({f"{q}: error, {a} - {b}": d(r(a), r(b)) for a, b in (("D", "never"), ("D", "always"), ("D", "rule"), ("G", "D"), ("rule", "never"), ("always", "never"), ("off", "D"), ("D coin", "D"))})
        out[f"{q}: chance of erasing, hint does not fit - fits: D"] = d(k.chance(f"D {q}", which=1), k.chance(f"D {q}"))
        out[f"{q}: chance of erasing, hint does not fit - fits: G"] = d(k.chance(f"G {q}", which=1), k.chance(f"G {q}"))
        out[f"{q}: chance of erasing when the hint does not fit, D - sham"] = d(k.chance(f"D {q}", which=1), k.chance(f"G sham {q}", which=1))
        out[f"{q}: chance of erasing when the hint fits, D - sham"] = d(k.chance(f"D {q}"), k.chance(f"G sham {q}"))
    return out


def packed(g, periods):
    """Choices as bits: one per period, or two per slot."""
    if periods:
        return np.packbits(g[:, :, ::m.PERIOD], axis=-1)
    return np.packbits(np.stack([g >> 1, g & 1], -1).reshape(*g.shape[:2], -1), axis=-1)


def work(part, out, report):
    ways = WAYS[part]()
    names, audit, seeds = list(ways), {}, report["_seeds"]
    held, sums, curves, (ours, choices), drawn, lines = lives(seeds, part, ways, audit)
    k = st.Kept(held)
    columns = st.COLUMNS[part](k)
    rows = st.table(part, columns, None if len(seeds) > 100 else 2_000)
    audit["twins"] = [list(c) for c in twins(names)]
    report.update(table=rows, size=st.units(part, rows), told=differences(part, k, ways), story=story(drawn, ours, choices, ways), lives=tell(sums, names, len(seeds)), checks=audit, proceed=True)
    if out:
        extra = dict(choices=packed(choices, part in ("plain", "change", "rare")), names_choices=np.array(ours)) if ours else {}
        np.savez_compressed(out/"units.npz", seed=seeds, **held, **extra)
        np.savez_compressed(out/"curves.npz", names=np.array(names), units=len(seeds), **{a: v.astype(np.float32) for a, v in curves.items()})
        keep_two(out, part, ways, seeds[:SHOWN])
        (out/"digest.txt").write_text("first_seed units sha256(choices,end weights,usual value)\n"+"\n".join(lines)+"\n")


def keep_two(out, part, ways, seeds):
    """Every slot of the first units."""
    r, _, full = go(draw(seeds, part), m.stack(list(ways.values())), True)
    np.savez_compressed(out/"checked.npz", seed=seeds, names=np.array(list(ways)), g=r["g"], chance=np.rint(full["chance"]*st.FINE).astype(np.uint16), which=full["which"], point=full["point"].astype(np.float32),
                        e=np.rint(np.minimum(full["own"]*st.GRAIN, 65535)).astype(np.uint16), mine=full["mine"].astype(np.float32), turned=full["turned"])


def rebuild(part, s, first):
    """Make one archived block again from its seeds. Returns its SHA-256."""
    seeds = s["seed_base"]+np.arange(s["units"])[first:first+BATCH[part]]
    return stamp(go(draw(seeds, part), m.stack(list(WAYS[part]().values())))[0])


# ---- running ----

FIXED = ("study", "part", "stage", "exp_id", "git_commit", "timestamp", "started_utc", "seed_base", "units", "status", "receipt", "duration_sec", "peak_vram_mib", "peak_rss_mib")


def seed_check():
    new = [(b*10**6, b*10**6+65536) for p in BASE.values() for b in p]
    with (ROOT/"runs/registry.csv").open(newline="") as stream_:
        rows = [(r["exp_id"], int(b)) for r in csv.DictReader(stream_) for b in re.findall(r"\d{6,}", r["seed"])]
    used = {b for eid, b in rows if not eid.startswith("exp25")}
    require(all(b <= o or o+100_000 <= a for a, b in new for o in used), "seed range already used")
    own = {f"exp25{p}_{s}": b*10**6 for p, bases in BASE.items() for s, b in zip(STAGES, bases)}
    require(all(own.get("_".join(eid.split("_")[:2])) == b for eid, b in rows if eid.startswith("exp25")), "a stage of this experiment has used the seeds of another")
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
                  device=device.device_kind, seed_base=base, units=n, slots=SLOTS[name], god_experiment=True, plan_commit=PLAN_COMMIT, status="failed", intervention=WHY[name])
    if opts.dry_run:
        report["_seeds"] = 700_980_000+10_000*list(BASE).index(name)+np.arange(n)
        work(name, None, report)
        print(json.dumps(report["checks"]), "lives per unit", len(report["lives"]), "slots", SLOTS[name])
        print(json.dumps([(r["name"], round(r["mean"], 4)) for r in report["table"]], ensure_ascii=False))
        print("dry-run peak MiB", peak())
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    report["seeds"] = seed_check()
    proof = None
    if stage == "confirm":
        tag = f"exp25{name}_confirm"
        require(not list((ROOT/"runs").glob(tag+"_*")) and not (ARCHIVE/name/"confirm/summary.json").exists()
                and tag not in (ROOT/"runs/registry.csv").read_text(), "the confirmation has already been attempted")
        report["development"] = dict(exp_id=dev["exp_id"], git_commit=dev["git_commit"])
        blob = hashlib.sha256((ROOT/PLAN).read_bytes()).hexdigest()
        proof = receipt.verify(ROOT, PLAN, PLAN_COMMIT, blob, ref=REF)
        proof["notes"] = {k: git("rev-parse", f"{v}:{NOTES}") for k, v in dict(at_plan_commit=PLAN_COMMIT, at_execution="HEAD").items()}
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp25{name}_{stage}_%Y%m%d_%H%M%S")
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
        report["status"] = "audit failed" if report["checks"]["beyond"] else "ok"
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc())
        raise
    finally:
        report.pop("_seeds", None)
        seconds, vram = round(time.perf_counter()-begun, 4), peak()
        rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 2)
        report.update(duration_sec=seconds, peak_vram_mib=vram, peak_rss_mib=rss)
        (out/"summary.json").write_text(json.dumps(report if report["status"] != "failed" else {k: v for k, v in report.items() if k in FIXED}, allow_nan=False, indent=1, ensure_ascii=False)+"\n")
        with (ROOT/"runs/registry.csv").open("a", newline="") as stream_:
            fcntl.flock(stream_, fcntl.LOCK_EX)
            csv.writer(stream_, lineterminator="\n").writerow([
                eid, stamp_, sha[:7], f"exp25{name}_jax", report["status"], f"unit={base}+i (N={n})",
                "float32", True, vram, seconds, f"god_experiment;host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"])
        print("seconds", seconds, "vram", vram, "rss", rss, report["status"], flush=True)


if __name__ == "__main__":
    main()
