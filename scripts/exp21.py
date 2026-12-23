"""Phase 1 experiment 21 with its extension 21B (part token), and 21C (part own). Run on Linux via scripts/run_jax.sh."""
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
from exp20 import begin, close, digest, join, part, rooms, stack, state_of, stream
from fluctlight import anomaly_reference as ref, anomaly_stats as st, anomaly_worlds as aw, durable_reference as dref, receipt
from fluctlight.models import anomaly as m, durable as d
from fluctlight.nutrient_stats import require

PLAN, NOTES = "docs/experiments/phase1-anomaly.md", "docs/experiments/phase1-anomaly-execution.md"
PLAN_COMMIT = "34b77da3d53a25b631792b299d5557a307f66959"
REF = "refs/heads/claude/phase1-anomaly"
ARCHIVE = ROOT/"docs/results/anomaly"
BASE = dict(token=(211, 212, 213), own=(214, 215, 216))
UNITS = dict(token=(8, 1024, 16384), own=(8, 1024, 8192))      # token confirm: twice what the planned formula asks
FUTURES, STAGES = dict(token=(4, 128, 128), own=(0, 0, 0)), ("smoke", "dev", "confirm")
CHECKED, CHECKED_FUTURES, BATCH = 64, 8, 32
STEP = 16                                                       # rooms between two restarts of the 21C reference
SWAPPED = np.array([1, 0, 0])                                   # whose tokens A, B and C get
MARKS = np.array([1, 2, 4, 8, 16, 32, 64])-1
WAITS = (1, 8, 16, 32, 48)
LIVES = tuple((k, 1) for k in m.USES if not k.endswith("today") and k != "truth")+(("truth", 1),)+tuple(
    (k, w) for w in WAITS for k in ("today", "own_today", "best_today"))
BLIND = ("short", "reverse", "on", "off", "point")


# ---- draws made before any decision: NumPy, one stream per unit and purpose ----

def ground(seed, purpose, n):
    """Where each of n periods starts rich (+1), poor (-1) and between (0)."""
    return np.int32([1, 0, -1])[stream(seed, purpose).permuted(np.tile(np.arange(3), (n, 1)), axis=1)]


def fate(seed, purpose, n):
    rng = stream(seed, purpose)
    return dict(u=rng.random(n), v=rng.random(n))


def walk(rows):
    signs = aw.history(rows["u"], rows["v"])
    require(np.array_equal(signs, ref.worlds(rows["u"], rows["v"])), "two constructions of the worlds differ")
    return signs


# ---- 21 and 21B ----

dwell = jax.jit(jax.vmap(jax.vmap(m.dwell, (None, None, None, 0, None))))
dwell_full = jax.jit(jax.vmap(jax.vmap(lambda *a: m.dwell(*a, full=True), (None, None, None, 0, None))))
look = jax.jit(jax.vmap(lambda p, l: jax.vmap(lambda q: d.look(d.own_side(q), l.astype(jnp.float32)))(p)))


@jax.jit
def run_ahead(pend, ready, lean, role, key):
    """[unit, state, future, switch, sign]; the seven states of a unit share the draws of a future."""
    def one(p, ok, l, r, k):
        end, o = m.ahead(p, ok, l, r, k)
        return dict(food=o["food"].sum(-1).astype(jnp.int16), need=o["need"].sum(-1), dead=~o["alive"][..., -1],
                    step=jnp.cumsum(o["food"], -1)[..., MARKS].astype(jnp.int16), gate=o["gate"].astype(jnp.int8),
                    side=o["side"].astype(jnp.int8), end=end.weights, ok=o["finite"].all(), clips=o["clips"].sum())
    many = jax.vmap(one, (None, None, None, None, 0))
    return jax.vmap(jax.vmap(many, (0, 0, 0, 0, None)))(pend, ready, lean, role, key)


run_wired = jax.jit(lambda pend, ready, lean, role, key: jax.tree.map(jnp.all, jax.vmap(jax.vmap(jax.vmap(
    m.wired, (None, None, None, None, 0)), (0, 0, 0, 0, None)))(pend, ready, lean, role, key)))
noise_of = jax.jit(lambda role, key: jax.vmap(lambda r, ks: jax.vmap(lambda k: d.draws(k, m.ROOMS, r)[:3])(ks))(role, key))


def keys(seeds, futures):
    return jax.vmap(lambda s: jax.vmap(lambda i: jax.random.fold_in(jax.random.fold_in(jax.random.key(s), 21), i))(
        jnp.arange(futures)))(jnp.asarray(seeds, jnp.uint32))


def individual(seeds):
    """The one who lives: 32 periods, 8 more after a fresh start, then equal food. In three worlds with shared draws."""
    n = (m.LIVED+m.LATE)*m.ROOMS+m.CALM
    z = stack([dict(begin(s, n), leans=ground(s, 4, m.LIVED+m.LATE)) for s in seeds])
    life, late = (walk(stack([fate(s, p, k) for s in seeds])) for p, k in ((2, m.LIVED), (5, m.LATE)))
    return z, np.concatenate([life, late], -1)


def receiver(seeds):
    """Another newborn who lives through four designed runs of eight periods."""
    n, out = m.LATE*m.ROOMS+m.CALM, []
    for s in seeds:
        rng = stream(s, 6)
        rule, _, wild = rng.permutation(3)
        role = np.int32([rule, rng.integers(0, 2)*2-1, wild])
        lean = np.int32([1, 0, -1])[rng.permutation(3)]
        out.append(dict(rooms(stream(s, 7), n, role), role=role, lean=lean, leans=ground(s, 8, m.LATE)))
    return stack(out), np.broadcast_to(aw.ENDINGS, (len(seeds), 4, m.LATE)).copy()


def lived(z, signs, report, full=False):
    """Run and inspect lives. Returns states to decide from and what the individual saw.

    The lives the reference follows are the very lives that are used: another batch size may round the last
    bit differently and, at a near tie, make another life.
    """
    own, o = jax.device_get((dwell_full if full else dwell)(z["marks"], z["labels"], z["noise"], signs.astype(np.int32), z["leans"]))
    require(o["ok"].all(), "invalid step in a life")
    require((o["odd"] == 0).all() and np.array_equal(o["sign"], np.where(o["sign"] != 0, signs, 0)),
            "someone saw a sign that was not there")
    report["clips"] = report.get("clips", 0)+int(o["clips"].sum())
    return own, o


def retrace(z, signs, full, used, audit):
    """First units, birth to the decision in float64: restarted from the record every room, then only every period."""
    n, w = signs.shape[:2]
    flat = {k: v.reshape(n*w, *v.shape[2:]) for k, v in full.items()}
    lives = {k: np.repeat(z[k], w, 0) for k in ("marks", "labels", "noise")}
    s, l = signs.reshape(n*w, -1).astype(float), np.repeat(z["leans"], w, 0)
    periods = s.shape[1]

    def meals(t):
        if t >= periods*64:
            return np.full((n*w, 3), 1.125)
        return 1.125+.125*(1. if t % 64 == 0 else s[:, t//64])*np.ones((n*w, 1))*l[:, t//64] if t % 64 == 0 else (
            1.125+.125*s[:, t//64, None]*l[:, t//64])
    room = ref.retrace(lives, flat, meals, sync=True)
    require(room["worst"] <= 1e-5 and np.array_equal(room["ready"], flat["ready"]), f"a room differs by {room['worst']}")
    whole = ref.retrace(lives, flat, meals, sync=64)
    require(whole["worst"] <= 1e-3, f"a period differs by {whole['worst']}")
    note = room["note"][:, :periods*64].reshape(n*w, periods, 64)*np.take_along_axis(
        l, np.maximum(flat["gate"][:, :periods*64].reshape(n*w, periods, 64), 0), 2)
    require(np.array_equal(np.sign(note[..., 1:].astype(int).sum(-1)), flat["sign"])
            and np.array_equal(note.astype(int).sum(-1), flat["rooms"]), "what was seen differs from the reference")
    audit.update(room_error=max(audit.get("room_error", 0.), room["worst"]), lives=audit.get("lives", 0)+n*w,
                 period_error=max(audit.get("period_error", 0.), whole["worst"]), near=audit.get("near", 0)+room["near"]+whole["near"])
    state, q = whole["state"], state_of(used)
    for k, mine in dict(weights=state.w, trace=state.e, base=state.r, phys=state.gain, point=state.point).items():
        require(np.abs(q[k].reshape(mine.shape)-mine).max() <= 1e-3, f"the state decided from differs in {k}")
    require(np.array_equal(used.life.body.reshape(-1), state.b) and np.array_equal(used.life.alive.reshape(-1), state.alive),
            "the state decided from is another one")
    return state


def decide(o, r, z, y, way, way_m, signs, report, audit):
    """Every guess and every proposal, for the individual at home (N) and for the receiver (M)."""
    n, live = len(way), o["alive"][:, :, m.LIVED-1]
    life, late = o["sign"][:, :, :m.LIVED], o["sign"][:, :, m.LIVED:]
    guess, tok = aw.guesses(life, late, o["rooms"].astype(float))
    want = np.array([[ref.votes(list(life[i, w])) for w in range(3)] for i in range(n)])
    require(np.array_equal(tok, want), "tokens differ from the reference")
    require(np.array_equal(guess["two_tokens"], [[ref.read(late[i, w], *want[i, w]) for w in range(3)] for i in range(n)]),
            "a guess differs from the reference")
    more, chance = aw.references(life, late, signs[:, :, m.LIVED:])
    for w in range(3):
        require(np.abs(chance[:, w]-ref.next_plus(signs[:, w, m.LIVED:], w)).max() < 1e-12, "the true chance differs")
    other = np.where(live[:, SWAPPED, None], tok[:, SWAPPED], tok)                 # a dead giver changes nothing
    cross = np.where(live[:, [2, 2, 0], None], tok[:, [2, 2, 0]], tok)
    near = tok[np.arange(n) ^ 1]
    true, _ = aw.tokens(signs[:, :, :m.LIVED])
    guess.update(more, exchanged=aw.after(late, other[..., 0], other[..., 1]), exchanged_AC=aw.after(late, cross[..., 0], cross[..., 1]),
                 neighbour=aw.after(late, near[..., 0], near[..., 1]), blank=aw.newest(late),
                 shadow=aw.after(signs[:, :, m.LIVED:], true[..., 0], true[..., 1]),
                 **{f"table{k}": aw.table(life, late, k) for k in (2, 3, 4)})
    coin = z["coin"][:, None]
    act = {k: st.choose(way, v, coin) for k, v in guess.items()}
    full = np.ones_like(way, np.int8)
    act.update(short=st.choose(way, 1, coin), reverse=st.choose(way, -1, coin), on=full, off=0*full,
               point=st.choose(np.sign(y["point"]), 1, coin))
    m_late = r["sign"][:, None, :, :]                                              # receiver's own record: [unit, 1, ending, 8]
    m_guess = aw.after(m_late, tok[:, :, None, 0], tok[:, :, None, 1])             # [unit, token's world, ending]
    require(np.array_equal(m_guess[:, 0, 0], [ref.read(r["sign"][i, 0], *want[i, 0]) for i in range(n)]), "a reading differs")
    m_act = st.choose(way_m[:, None], m_guess, z["coin"][:, None, None])
    return dict(tok=tok, live=live, chance=chance, guess=guess, act=act, m_guess=m_guess, m_act=m_act)


def chunks(n):
    """Lives are made in these groups; the first one is the group that is checked."""
    edges = [0, CHECKED, *range(512, n, 512)] if n > CHECKED else [0]
    return list(zip(edges, [*edges[1:], n]))


def seven(a, b):
    """The seven states of a unit: at home in A, B, C, and the receiver after its four runs."""
    return jax.tree.map(lambda x, y: np.concatenate([x, y], 1), a, b)


def given(a, b):
    """What the individual (three times) and the receiver (four times) were given."""
    return np.concatenate([a[:, None].repeat(3, 1), b[:, None].repeat(4, 1)], 1)


def stamp_token(r):
    """Hunger is left out: the last bit of a sum over 64 rooms depends on how the GPU happened to order it."""
    return [digest(r["gate"], r["side"], r["food"]), digest(r["end"])]


def stamp_own(r, later):
    return [digest(r["food"], r["lived"], r["weights"]), digest(later["food"], later["weights"])]


def rebuild(name, s, first, n):
    """Make one archived block again from its seeds. Returns its two SHA-256."""
    seeds = s["seed_base"]+np.arange(s["units"])
    if name == "own":
        return stamp_own(*jax.device_get(live_all(*lives_of(seeds[first:first+n])))[:2])
    i, j = next(c for c in chunks(len(seeds)) if c[0] <= first < c[1])
    z, signs = individual(seeds[i:j])
    r, runs = receiver(seeds[i:j])
    (p, o), (q, o_m) = lived(z, signs, {}, i == 0), lived(r, runs, {}, i == 0)
    at = slice(first-i, first-i+n)
    return stamp_token(jax.device_get(run_ahead(
        part(seven(p, q), at), seven(o["ready"], o_m["ready"])[at], given(z["lean"], r["lean"])[at],
        given(z["role"], r["role"])[at], keys(seeds[first:first+n], s["futures"]))))


def token(out, report):
    seeds, futures, audit = report["_seeds"], report["futures"], {}
    parts, pends, kept, shown = [], [], None, None
    for i, j in chunks(len(seeds)):
        s = seeds[i:j]
        z, signs = individual(s)
        r, runs = receiver(s)
        pend, o = lived(z, signs, audit, i == 0)
        pend_m, o_m = lived(r, runs, audit, i == 0)
        if i == 0:
            kept = retrace(z, signs, o, pend, audit), retrace(r, runs, o_m, pend_m, audit)
            shown = {k: o[k] for k in ("gate", "side")}
        see = jax.device_get(look(pend, z["lean"]))["delta"]
        see_m = jax.device_get(look(pend_m, r["lean"]))["delta"]
        way, way_m = (np.where(np.abs(v) <= d.TIE, 0, np.sign(v)).astype(int) for v in (see, see_m))
        for q, v, l in ((pend, see, z["lean"]), (pend_m, see_m, r["lean"])):
            own = {k: a.reshape(-1, *a.shape[2:]) for k, a in state_of(q).items()}
            k = v.shape[1]
            x64 = dref.decide(own, np.repeat(l, k, 0).astype(float), np.ones((len(s)*k, 1, 1)), np.ones((len(s)*k, 1, 1)),
                              np.ones(1), np.zeros(len(s)*k))[1]["delta"]
            close(v.reshape(-1), x64, audit, "delta")
            require((np.abs(x64[np.sign(x64) != np.sign(v.reshape(-1))]) <= dref.LOOSE).all(), "a direction differs")
        c = decide(o, o_m, z, dict(point=pend.point), way, way_m, signs, report, audit)
        parts.append(dict(seed=s, coin=z["coin"], lean=z["lean"], lean_m=r["lean"], role=z["role"], role_m=r["role"],
                          true=signs, seen=o["sign"], seen_m=o_m["sign"], room_sums=o["rooms"], alive=o["alive"], alive_m=o_m["alive"],
                          ready=o["ready"], ready_m=o_m["ready"], at=o["at"], at_m=o_m["at"], delta=see, delta_m=see_m,
                          point=pend.point, tokens=c["tok"].astype(np.int8), chance=c["chance"], guess_m=c["m_guess"].astype(np.int8),
                          act_m=c["m_act"], drawn=np.where(np.array([stream(v, 10).random(3) for v in s]) < c["chance"], 1, -1).astype(np.int8),
                          **{"guess_"+k: v.astype(np.int8) for k, v in c["guess"].items()},
                          **{"act_"+k: v for k, v in c["act"].items()}))
        pends.append(seven(pend, pend_m))
    a, pend = join(parts), join(pends)
    ready, lean, role = seven(a["ready"], a["ready_m"]), given(a["lean"], a["lean_m"]), given(a["role"], a["role_m"])
    if out:
        np.savez_compressed(out/"decisions.npz", **a)
        report["decisions"] = dict(sha256=hashlib.sha256((out/"decisions.npz").read_bytes()).hexdigest(),
                                   written_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"))
    print("decisions fixed", audit, flush=True)
    sums, lines, steps, checks = [], [], np.zeros((7, 2, 7)), dict(clips=0, dead=0)
    way = np.sign(np.concatenate([a["delta"], a["delta_m"]], 1))
    for i in range(0, len(seeds), BATCH):
        s = slice(i, i+BATCH)
        key = keys(seeds[s], futures)
        put = (part(pend, s), ready[s], lean[s], role[s])
        if i < 1024:
            w = jax.device_get(run_wired(*put, key[:, :CHECKED_FUTURES]))
            require(all(bool(v) for v in w.values()), f"wiring: {w}")
        r = jax.device_get(run_ahead(*put, key))
        require(r["ok"].all(), "invalid step in a future")
        checks["clips"] += int(r["clips"].sum())
        checks["dead"] += int(r["dead"].sum())
        sums.append(dict(food=r["food"].sum(2, dtype=np.int32), need=r["need"].mean(2, dtype=float).astype(np.float32),
                         dead=r["dead"].sum(2).astype(np.int16), once=r["food"][:, :, 0]))
        gap = (r["step"][:, :, :, 0].astype(float)-r["step"][:, :, :, 1]).mean(2)/8   # on - off, [unit, state, sign, mark]
        steps += (gap*way[s][..., None, None]).sum(0)
        lines.append(" ".join(map(str, (seeds[s][0], len(seeds[s]), *stamp_token(r)))))
        if i < CHECKED:
            n = min(BATCH, len(seeds)-i)
            head = {k: r[k][:, :, :CHECKED_FUTURES] for k in ("gate", "side", "food", "need", "end")}
            check_ahead(a, kept, head, i, n, key[:, :CHECKED_FUTURES], ready[s], lean[s], role[s], audit)
            shown = dict(shown, **{f"future_{k}": np.concatenate([shown[f"future_{k}"], head[k]]) if f"future_{k}" in shown else head[k]
                                   for k in ("gate", "side")})
    a.update(join(sums))
    report["checks"] = dict(audit, **checks, futures=int(len(seeds)*futures*7))
    result = token_table(a, futures, report["stage"], steps/len(seeds))
    a["act_simple"] = np.stack([a["act_"+k] for k in result["best_simple"]], -1)
    if out:
        np.savez_compressed(out/"units.npz", **{k: v for k, v in a.items() if (not k.startswith("act_") or k == "act_simple") and k != "point"
                                                and not re.match(r"guess_(forget|rate|table|fixed)", k)}, act_m=a["act_m"],
                            sign_of_point=np.sign(a["point"]).astype(np.int8))
        np.savez_compressed(out/"checked.npz", **{k: v[:16] if k in ("gate", "side") else v for k, v in shown.items()})
        (out/"digest.txt").write_text("first_seed units sha256(gate,side,food) sha256(end weights)\n"+"\n".join(lines)+"\n")
    report.update(result)


def check_ahead(a, kept, r, i, n, key, ready, lean, role, audit):
    f, worst = r["gate"].shape[2], 0.
    for k in range(7):
        x, y, z = (np.asarray(v).reshape(n*f, *v.shape[2:]) for v in jax.device_get(noise_of(role[:, k], key)))
        state, at = (kept[0], np.arange(i, i+n)*3+k) if k < 3 else (kept[1], np.arange(i, i+n)*4+k-3)
        who, ok = ref.pick(state, f, at), np.repeat(ready[:, k], f)
        for arm in (0, 1):
            for j, sign in enumerate((1, -1)):
                signs = np.full((n*f, 64), sign)
                signs[:, 0] = 1
                food, need, end = ref.follow(who, np.where(ok & (arm == 1), 0., 1.), (.1, .8), x, y, z, signs, np.repeat(lean[:, k], f, 0),
                                             r["gate"][:, k, :, arm, j].reshape(n*f, -1), r["side"][:, k, :, arm, j].reshape(n*f, -1))
                require(np.array_equal(food.sum(1)*8, r["food"][:, k, :, arm, j].reshape(-1)), "food differs")
                worst = max(worst, float(np.abs(need.sum(1)-r["need"][:, k, :, arm, j].reshape(-1)).max()),
                            float(np.abs(end.w-r["end"][:, k, :, arm, j].reshape(n*f, -1)).max()))
    require(worst <= 1e-3, f"a future differs by {worst}")
    audit.update(future_error=max(audit.get("future_error", 0.), worst), future_paths=audit.get("future_paths", 0)+n*f*28)


def token_table(a, futures, stage, steps):
    food = a["food"].astype(float)/8/futures                                   # [unit, state, (on, off), (+, -)]
    y = st.expected(food[:, :3], a["chance"])
    p_m = np.stack([aw.chance(aw.ENDINGS, w)[0] for w in range(3)])
    y_m = np.stack([st.expected(food[:, 3:], np.broadcast_to(p_m[w], (len(food), 4))) for w in range(3)], 1)
    took = {k[4:]: st.taken(y, v) for k, v in a.items() if k.startswith("act_") and k != "act_m"}
    simple = [k for k in took if k not in ("two_tokens", "one_token", "exchanged", "exchanged_AC", "neighbour", "shadow", "reader",
                                           "world_known", "blank") and not k.startswith("table")]
    if stage == "confirm":
        best = json.loads((ARCHIVE/"token/dev/summary.json").read_text())["best_simple"]
    else:
        best = [max(simple, key=lambda k: took[k][:, :n].mean()) for n in (2, 3)]
    usable = a["alive"][:, :, m.LIVED-1][:, :, None] & a["ready_m"][:, None]
    old = np.array([1, -1, 1, -1])[None]
    # the sums by the formula of experiment 19, known before any future
    share = np.stack([d.fading(d.STANDARD, 64, np).sum(), 2-d.fading(d.STANDARD, 64, np).sum()])
    rough = lambda delta, ok, p: .125*(delta*ok)[..., None]*(p*share[0]+(1-p)*share[1])[..., None]*np.array([0., 1.])
    f = rough(a["delta"].astype(float), a["ready"], a["chance"])
    f_m = np.stack([rough(a["delta_m"].astype(float), a["ready_m"], np.broadcast_to(p_m[w], a["delta_m"].shape)) for w in range(3)], 1)
    one, extra, fair_one = st.lab(a["guess_m"], a["act_m"], y_m, usable, old, f_m)
    two, more = st.home(y=y, two=took["two_tokens"], one=took["one_token"], simple=[took[k] for k in best], other=took["exchanged"])
    x, b = np.concatenate([one, two], 1), np.concatenate([extra, more, fair_one[:, None]], 1)
    main, side = st.table(x, st.NAMES, st.LIMITS), st.table(b, st.NAMES_B, st.LIMITS_B, st.FAMILY_B)
    alike = (a["guess_shadow"] == a["guess_two_tokens"]) & a["ready"]
    agree = st.ratio(alike.sum(1).astype(float), a["ready"].sum(1).astype(float), st.z_value(st.FAMILY_B))
    side.append(dict(agree, name="own guess = guess from the world's true signs", limit=.95, verdict=st.verdict(agree, .95)))
    g = {k: st.taken(f, a["act_"+k]) for k in ("two_tokens", "one_token", "exchanged", *best)}
    lab_f = st.lab(a["guess_m"], a["act_m"], f_m, usable, old, f_m)
    home_f = st.home(f, g["two_tokens"], g["one_token"], [g[k] for k in best], g["exchanged"])
    q = np.concatenate([lab_f[0], home_f[0], lab_f[1], home_f[1], lab_f[2][:, None]], 1)
    base = took["newest"]
    right = {k[6:]: np.where(v > 0, a["chance"], np.where(v < 0, 1-a["chance"], .5)) for k, v in a.items()
             if k.startswith("guess_") and k != "guess_m"}
    rules = {k: dict(over_newest=st.describe((v-base).mean(1), 1.96), over_newest_AB=st.describe((v-base)[:, :2].mean(1), 1.96),
                     by_world=(v-base).mean(0).tolist(), right=right[k].mean(0).tolist() if k in right else None) for k, v in took.items()}
    late = a["seen"][:, :, m.LIVED:].astype(int)
    shape = np.stack(aw.shapes(*np.moveaxis(late[..., -4:], -1, 0)), -1)
    act = took["two_tokens"]-base
    parts = {n: dict(share=mask.mean(0).tolist(), gain=(act*mask).mean(0).tolist(),
                     changed=(mask & (a["act_two_tokens"] != a["act_newest"]) & a["ready"]).mean(0).tolist())
             for n, mask in (("one", shape[..., 0]), ("two", shape[..., 1]), ("neither", ~shape.any(-1)))}
    tok, count = a["tokens"], aw.tokens(a["seen"][:, :, :m.LIVED])[1]
    # where the tokens guess otherwise than the world's rule: changed though it should hold, held though it should change
    ideal, mine = a["guess_world_known"], a["guess_two_tokens"]
    last = aw.newest(a["true"][:, :, m.LIVED:])
    miss = took["world_known"]-took["two_tokens"]
    wrong = {k: dict(share=v.mean(0).tolist(), loss=(miss*v).mean(0).tolist()) for k, v in dict(
        changed=(mine != ideal) & (mine == last), held=(mine != ideal) & (mine == -last)).items()}
    lone = a["once"][:, :3].astype(float)/8                                   # one future, one drawn next period: a single day, not a mean
    lone = np.where((a["drawn"] > 0)[..., None], lone[..., 0], lone[..., 1])[..., ::-1]
    day = {f"{p} - {q_}": st.describe((st.taken(lone, a["act_"+p])-st.taken(lone, a["act_"+q_])).mean(1), 1.96)
           for p, q_ in (("two_tokens", "newest"), ("two_tokens", "exchanged"))}
    pair = usable[:, 0, 0] & usable[:, 1, 0]
    return dict(main=main, B=side, best_simple=best, formula=q.mean(0).tolist(), size=st.units(x), rules=rules, parts=parts,
                steps=(steps/1.).tolist(), opportunities=dict(home=a["ready"].mean(0).tolist(), receiver=a["ready_m"].mean(0).tolist(),
                pair_and_receiver=float(pair.mean()), alive_32=a["alive"][:, :, m.LIVED-1].mean(0).tolist()),
                proceed=bool(min(a["ready"].mean(0).min(), pair.mean()) >= .25), units=len(food),
                seen=float((a["seen"] != 0)[a["alive"]].mean()),
                tokens=dict(hold=(tok > 0).mean(0).tolist(), blank=(tok == 0).mean(0).tolist(), mean=tok.mean(0).tolist(), votes=count.mean(0).tolist(), unseen=(count == 0).mean(0).tolist(),
                            tie=((tok == 0) & (count > 0)).mean(0).tolist()),
                wrong=wrong, single_day=day, drawn_plus=(a["drawn"] > 0).mean(0).tolist(), chance=a["chance"].mean(0).tolist(),
                level=food[:, :3].mean((0, 2)).tolist(), dead=(a["dead"].sum((0, 2, 3))/len(food)/futures/4).tolist(),
                mean_abs_delta=float(np.abs(a["delta"])[a["ready"]].mean()))


# ---- 21C ----

def lives_of(seeds):
    n = (m.SPAN+m.MORE)
    z = stack([dict(begin(s, n*m.ROOMS), leans=ground(s, 4, n)) for s in seeds])
    signs, other = (walk(stack([fate(s, p, n) for s in seeds])) for p in (2, 9))      # 9: somebody else's history
    return z, signs, other


def whole(x, y, z, s, o, l, w, use, wait, full=False):
    return m.spend(m.newborn(w), x, y, z, s, o, l, w, use, wait, full)


def spread(fn):
    """[unit, world, condition]"""
    return jax.jit(jax.vmap(jax.vmap(jax.vmap(fn, (None,)*7+(0, 0)), (None, None, None, 0, 0, None, 0, None, None)),
                            (0,)*6+(None,)*3))


run_lives = spread(lambda *a: m.ledger(*whole(*a)))
run_shown = spread(lambda *a: (lambda carry, out: dict({k: out[k] for k in ("gate", "side", "food")}, state=out["state"][STEP-1::STEP]))(
    *whole(*a, full=True)))
run_swaps = jax.jit(jax.vmap(m.exchange, (0,)*6+(None,)))


SWAPS = np.array([[0, 1, 2], [2, 0, 0]])                         # whose weights A, B and C go on with


def ways():
    return np.stack([m.mask(k) for k, _ in LIVES]), np.array([w for _, w in LIVES], np.int32)


def grown(z, signs, other):
    """The first 64 periods, as arguments of a life."""
    n = m.SPAN*m.ROOMS
    return (z["marks"][:, :n], z["labels"][:, :n], z["noise"][:, :n], signs[..., :m.SPAN].astype(np.int32),
            other[..., :m.SPAN].astype(np.int32), z["leans"][:, :m.SPAN], jnp.arange(3))


def live_all(z, signs, other):
    """Every condition for 64 periods; and the learner again, then 16 more with its own and with borrowed weights."""
    return (run_lives(*grown(z, signs, other), *ways()),
            *run_swaps(z["marks"], z["labels"], z["noise"], signs.astype(np.int32), other.astype(np.int32), z["leans"], SWAPS))


def own(out, report):
    seeds, (uses, waits) = report["_seeds"], ways()
    parts, audit, lines, n_all = [], {}, [], m.SPAN+m.MORE
    for i in range(0, len(seeds), BATCH):
        s = seeds[i:i+BATCH]
        z, signs, other = lives_of(s)
        r, later, alive, learned = jax.device_get(live_all(z, signs, other))
        require(r["ok"].all(), "invalid step in a life")
        require(np.array_equal(r["sign"], np.where(r["sign"] != 0, signs[:, :, None, :m.SPAN], 0)), "someone saw a sign that was not there")
        at = [6+m.SOURCES.index(k) for k in m.SHAPED]
        c = LIVES.index(("own", 1))
        require(later["ok"].all() and np.array_equal(learned, r["weights"][:, :, c][..., at])
                and np.array_equal(alive, r["alive"][:, :, c, -1]), "the exchange starts from another life")
        both = alive & alive[:, SWAPS[1]]
        after = np.where(both[:, None], later["food"].sum(-1), 0)
        ends = np.concatenate([r["alive"][..., -1].ravel(), later["alive"][..., -1].ravel()])
        eaten = r["food"].astype(int).sum(-1)
        before = np.stack([eaten[:, :, c]]*2, 1)
        before = np.concatenate([eaten.ravel(), (before+later["food"].astype(int).sum(-1)).ravel()])/8
        paid = np.concatenate([np.full(eaten.size, m.SPAN), np.full(ends.size-eaten.size, n_all)])*64*1.125
        left = np.concatenate([r["stock"].ravel(), later["stock"].ravel()])
        require(np.array_equal(left[ends], (8+before-paid)[ends]), "food in, cost out and stock do not balance")
        parts.append(dict(seed=s, food=r["food"], alive=r["alive"], lived=r["lived"].astype(np.int16), rich=r["rich"].astype(np.int8),
                          second=r["second"], weights=r["weights"], tokens=r["tokens"].astype(np.int8), true=signs[..., :m.SPAN],
                          seen=r["sign"][:, :, c], both=both, after=after.astype(np.int16)))
        lines.append(" ".join(map(str, (s[0], len(s), *stamp_own(r, later)))))
        if i < CHECKED:
            check_lives(z, signs, other, uses, waits, grown(z, signs, other), r, audit, out if i == 0 else None)
    a = join(parts)
    report["checks"] = dict(audit, clips="weights stay below 16" if np.abs(a["weights"]).max() < 16 else "reached")
    print("lives", report["checks"], flush=True)
    food = a["food"].astype(int)
    a.update(total=food.sum(-1).astype(np.int32), last=a["alive"].sum(-1).astype(np.int8))
    at = [6+m.SOURCES.index(k) for k in m.SHAPED]
    if out:
        c = LIVES.index(("own", 1))
        np.savez_compressed(out/"units.npz", **{k: a[k] for k in ("seed", "total", "lived", "last", "both", "after", "true")},
                            own_weights=a["weights"][:, :, c][..., at], own_food=a["food"][:, :, c],
                            weights_used=np.stack([a["weights"][:, :, j, 6+m.SOURCES.index(m.USES[k][-1])] if m.USES[k] else 0*a["weights"][:, :, j, 0]
                                                   for j, (k, _) in enumerate(LIVES)], 2))
        (out/"digest.txt").write_text("first_seed units sha256(food,lived,weights) sha256(exchange)\n"+"\n".join(lines)+"\n")
    report.update(own_table(a, at))


def check_lives(z, signs, other, uses, waits, put, r, audit, save):
    """First units, all worlds and conditions, from birth to the end in float64, restarted from the record every 16 rooms."""
    n, w, c = len(z["marks"]), 3, len(waits)
    rows = []
    for i in range(0, n, 8):
        rows.append(jax.device_get(run_shown(*(v[i:i+8] for v in put[:6]), put[6], uses, waits)))
    full = join(rows)
    require(np.array_equal(full["food"].reshape(n, w, c, m.SPAN, 64).astype(int).sum(-1), r["food"]), "the shown life is another one")
    flat = lambda v: v.reshape(n*w*c, *v.shape[3:])
    rep = lambda v: np.repeat(v, w*c, 0)
    q = ref.lifetimes({k: rep(z[k]) for k in ("marks", "labels", "noise")}, np.repeat(signs[..., :m.SPAN].reshape(n*w, -1), c, 0),
                      np.repeat(other[..., :m.SPAN].reshape(n*w, -1), c, 0), rep(z["leans"]), np.tile(np.repeat(np.arange(w), c), n),
                      np.tile(uses, (n*w, 1)), np.tile(waits, n*w), flat(full["gate"]), flat(full["side"]), flat(full["state"]), step=STEP)
    require(q["worst"] <= 1e-3, f"sixteen rooms differ by {q['worst']}")
    require(np.array_equal(q["food"]*8, flat(r["food"])) and np.array_equal(q["alive"], flat(r["alive"]))
            and np.array_equal(q["seen"], flat(r["sign"])), "a life differs from the reference")
    audit.update(lives=audit.get("lives", 0)+n*w*c, rooms16_error=max(audit.get("rooms16_error", 0.), q["worst"]),
                 near=audit.get("near", 0)+q["near"])
    if save:
        np.savez_compressed(save/"checked.npz", **{k: full[k][:2] for k in ("gate", "side")})


def own_table(a, at):
    total = a["total"]/8
    name = {(k, w): k if w == 1 else f"{k}_{w}" for k, w in LIVES}
    tot = {name[v]: total[:, :, j] for j, v in enumerate(LIVES)}
    c = LIVES.index(("own", 1))
    gap = (a["after"][:, 0]-a["after"][:, 1])/8
    x = st.learned(a["weights"][:, :, c][..., at[1:]].astype(float), tot, gap[:, [0, 2]].mean(1))
    f, al = a["food"]/8, a["alive"]
    before = np.concatenate([np.ones((*al.shape[:-1], 1), bool), al[..., :-1]], -1)
    s = np.concatenate([np.zeros((*a["true"].shape[:2], 4), int), a["true"].astype(int)], -1)
    one, two = aw.shapes(*(s[..., i:i+m.SPAN] for i in range(4)))
    lines = {}
    for j, v in enumerate(LIVES):
        q, full = f[:, :, j], al[:, :, j]
        lines[name[v]] = dict(total=st.describe(tot[name[v]].mean(1), 1.96), by_world=tot[name[v]].mean(0).tolist(),
                              alive=al[:, :, j, -1].mean(0).tolist(), per_room=float(tot[name[v]].sum()/a["lived"][:, :, j].sum()),
                              period=float(q[full].mean()), period_sd=float(q[full].std()), poor=float((q[full] < 66).mean()),
                              calm=float(q[full & ~one & ~two].mean()), after_one=float(q[full & one].mean()), after_two=float(q[full & two].mean()),
                              died=[float((before[:, :, j] & ~al[:, :, j])[..., i:i+16].sum()/len(q)/3) for i in range(0, 64, 16)],
                              rich=float(a["rich"][:, :, j].sum()/a["lived"][:, :, j].sum()), second=float(a["second"][:, :, j].sum()/before[:, :, j].sum()),
                              weight=a["weights"][:, :, j, 6:].mean(0).tolist())
    pairs = [("latest", "plain"), ("pair", "latest"), ("own", "pair"), ("own", "tokens"), ("tokens", "latest"), ("best", "own"), ("odds", "own"),
             ("taste", "plain"), ("today", "taste"), ("today", "own"), ("truth", "today"), ("best_today", "today")]
    pairs += [(f"{k}_{w}", f"today_{w}") for w in WAITS[1:] for k in ("own_today", "best_today")]
    more = {f"{p} - {q}": dict(st.describe((tot[p]-tot[q]).mean(1), 1.96), by_world=(tot[p]-tot[q]).mean(0).tolist()) for p, q in pairs}
    u = a["weights"][:, :, c][..., at]
    return dict(main=st.table_c(x), lives=lines, more=more, units=len(total), sd=x.std(0, ddof=1).tolist(),
                own_weights=dict(mean=u.mean(0).tolist(), sd=u.std(0, ddof=1).tolist(), above=(u > 0).mean(0).tolist(), zero=(u == 0).mean(0).tolist()),
                exchange=dict(by_world=gap.mean(0).tolist(), both=a["both"].mean(0).tolist(), level=float(a["after"][:, 0].mean()/8)),
                proceed=True)


# ---- running ----

def seed_check():
    new = [(b*10**6, b*10**6+32768) for p in BASE.values() for b in p]
    with (ROOT/"runs/registry.csv").open(newline="") as stream_:
        old = {int(b) for r in csv.DictReader(stream_) if not r["exp_id"].startswith("exp21")
               for b in re.findall(r"\d{6,}", r["seed"])}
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
    n = UNITS[name][j]
    base = BASE[name][j]*10**6

    def peak():
        return round(device.memory_stats()["peak_bytes_in_use"]/2**20, 2)
    report = dict(study=dict(token="21 and 21B", own="21C")[name], part=name, stage=stage, dtype="float32", tf32_disabled=True,
                  jax=jax.__version__, numpy=np.__version__, device=device.device_kind, seed_base=base, units=n, futures=FUTURES[name][j],
                  god_experiment=True, plan_commit=PLAN_COMMIT, status="failed",
                  intervention=dict(token="copies only: one point blocked or passed; two counters moved between individuals",
                                    own="whole lives with an added way to use memory or taste; three learned weights exchanged")[name])
    work = dict(token=token, own=own)[name]
    if opts.dry_run:
        report["_seeds"] = 700_800_000+100_000*list(BASE).index(name)+np.arange(n)     # outside every planned range
        work(None, report)
        print(json.dumps(report["checks"]), json.dumps([(r["name"], round(r.get("mean", r.get("value")), 4)) for r in report["main"]]))
        print("dry-run peak MiB", peak())
        return
    require(not git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    report["seeds"] = seed_check()
    proof = None
    if stage == "confirm":
        tag = f"exp21{name}_confirm"
        require(not list((ROOT/"runs").glob(tag+"_*")) and not (ARCHIVE/name/"confirm/summary.json").exists()
                and tag not in (ROOT/"runs/registry.csv").read_text(), "the confirmation has already been attempted")
        dev = json.loads((ARCHIVE/name/"dev/summary.json").read_text())
        require(dev["status"] == "ok" and dev["proceed"], "development does not allow the confirmation")
        require(name == "own" or n >= dev["size"]["units"], "fewer units than the planned formula asks")
        report["development"] = dict(exp_id=dev["exp_id"], git_commit=dev["git_commit"])
        blob = hashlib.sha256((ROOT/PLAN).read_bytes()).hexdigest()
        proof = receipt.verify(ROOT, PLAN, PLAN_COMMIT, blob, ref=REF)
        proof["notes"] = {k: git("rev-parse", f"{v}:{NOTES}") for k, v in dict(at_plan_commit=PLAN_COMMIT, at_execution="HEAD").items()}
    now = dt.datetime.now().astimezone()
    eid = now.strftime(f"exp21{name}_{stage}_%Y%m%d_%H%M%S")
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
                eid, stamp, sha[:7], f"exp21{name}_jax", report["status"], f"unit={base}+i (N={n}; {FUTURES[name][j]} futures)",
                "float32", True, vram, seconds, f"god_experiment;host_peak_rss_mib={rss};summary=runs/{eid}/summary.json"])
        print("seconds", seconds, "vram", vram, "rss", rss, report["status"], flush=True)


if __name__ == "__main__":
    main()
