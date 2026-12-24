"""One anomaly: hold on to yesterday's judgement, or change it? (experiments 21, 21B, 21C)"""
import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.anomaly_worlds import CHAINS, expect, shapes
from fluctlight.dynamics import phase1 as p
from fluctlight.models import durable as d, foresight as fs, forager as f, zones
from fluctlight.models.paid_cue import drive

LIVED, LATE, ROOMS, CALM = 32, 8, 64, 63                    # 21: periods that make the memory, periods just before
SPAN, MORE = 64, 16                                         # 21C: periods of a life, periods after an exchange


# ---- 21 and 21B: a life in one world, then equal food, then one decision by the researcher's rule ----

def dwell(marks, labels, noise, signs, leans, full=False):
    """periods*64 rooms of life and 63 rooms with equal food. Nothing but the ordinary individual."""
    n = len(signs)*ROOMS

    def meal(sign, lean):
        return (fs.PLAIN + (fs.RICH-fs.PLAIN)*sign*lean).astype(jnp.float32)

    def step(life, a):
        x, y, z, t = a
        q, first = t//ROOMS, t % ROOMS == 0
        after, pend, seen = d.room(life, (x, y, z, meal(jnp.where(first, 1, signs[q]), leans[q])))
        note = jnp.where(pend.active, jnp.sign(seen["eaten"]-fs.PLAIN)*leans[q][pend.gate], 0.)
        out = dict(gate=seen["gate"], side=seen["side"], note=note.astype(jnp.int8), alive=after.alive,
                   ok=seen["finite"], clips=seen["clips"])
        return after, dict(out, weights=after.weights, trace=after.trace, base=after.base) if full else out

    def calm(life, a):
        after, pend, seen = d.room(life, (*a, jnp.full(3, fs.PLAIN, jnp.float32)))
        return after, (pend, after, seen)
    life, first = jax.lax.scan(step, fs.birth(), (marks[:n], labels[:n], noise[:n], jnp.arange(n)))
    _, (pend, after, seen) = jax.lax.scan(calm, life, (marks[n:], labels[n:], noise[n:]))
    (own, _), ready, at = d.stop(pend, after)
    note = first["note"].reshape(-1, ROOMS)
    trail = {k: jnp.concatenate([first[k], getattr(after, k)]) for k in ("weights", "trace", "base")} if full else {}
    return own, dict(trail, ready=ready, at=at, gate=jnp.concatenate([first["gate"], seen["gate"]]),
                     side=jnp.concatenate([first["side"], seen["side"]]),
                     sign=jnp.sign(note[:, 1:].astype(jnp.int32).sum(1)).astype(jnp.int8),
                     rooms=note.astype(jnp.int32).sum(1).astype(jnp.int8),
                     odd=((note[:, 1:] > 0).any(1) & (note[:, 1:] < 0).any(1)).sum() + (note[:, 0] < 0).sum(),
                     alive=first["alive"].reshape(-1, ROOMS)[:, -1], ok=first["ok"].all() & seen["finite"].all(),
                     clips=first["clips"].sum()+seen["clips"].sum())


def ahead(pend, ready, lean, role, key, switches=(1., 0.)):
    """One future of one state: point passed or blocked, next period + or -. [switch, sign, room]"""
    x, y, z, _ = d.draws(key, ROOMS, role)
    signs = jnp.ones((2, ROOMS), jnp.int32).at[1, 1:].set(-1)

    def arm(passed):
        life, clips, ok = d.start(pend, ready, passed)
        end, out = jax.vmap(lambda s: d.live(life, x, y, z, s, lean))(signs)
        return end, dict(out, finite=out["finite"] & ok, clips=out["clips"].at[:, 0].add(clips))
    return jax.vmap(arm)(jnp.array(switches))


def wired(pend, ready, lean, role, key):
    """The switch does what it says: a fake one changes nothing, and passing the point is the untouched path."""
    real, fake = ahead(pend, ready, lean, role, key), ahead(pend, ready, lean, role, key, (1., 1.))
    alike = jax.tree.map(lambda a, b: (a[0] == b[0]).all(), real, fake)
    first = {k: real[1][k][:, :, 0] for k in ("gate", "side", "food", "need", "weights")}
    return dict(fake=d.same(fake), on=jax.tree.reduce(jnp.logical_and, alike),
                first=jax.tree.reduce(jnp.logical_and, jax.tree.map(lambda a: (a == a[:, :1]).all(), first)))


# ---- 21C: the same life, with a way to act on what one remembers or has just tasted ----

SOURCES = ("latest", "tally", "other", "one", "two", "sham_other", "sham_one", "sham_two", "tokens", "best",
           "odds", "taste", "today", "truth")
SHAPED = ("other", "one", "two")
USES = dict(plain=(), latest=("latest",), pair=("latest", "tally"), own=SHAPED, sham=("sham_other", "sham_one", "sham_two"),
            tokens=("tokens",), best=("best",), odds=("odds",), taste=("taste",), today=("today",), own_today=(*SHAPED, "today"),
            best_today=("best", "today"), truth=("truth",))
EXTRA = len(SOURCES)


def mask(name):
    return np.isin(SOURCES, USES[name]).astype(np.float32)


def memory():
    """What is kept from period to period: the last four signs, two tokens, the exact belief."""
    return dict(past=jnp.zeros(4, jnp.int32), sham=jnp.zeros(4, jnp.int32), tally=jnp.int32(0), tokens=jnp.zeros(2, jnp.int32), belief=jnp.zeros(6, jnp.float32),
                today=jnp.int32(0), tasted=jnp.zeros(3, jnp.int32))


def turn(mind, other, go, plus):
    """A period has ended: vote on the anomaly before it, then remember it. other: someone else's period."""
    past, now = mind["past"], mind["today"]
    one, two = shapes(*past)
    vote = jnp.stack([jnp.where(one, now*past[2], 0), jnp.where(two, now*past[1], 0)])
    return dict(past=jnp.append(past[1:], now), sham=jnp.append(mind["sham"][1:], other), tally=mind["tally"]+now,
                tokens=mind["tokens"]+vote, today=jnp.int32(0), belief=expect(mind["belief"], now, go, plus, jnp).astype(jnp.float32),
                tasted=jnp.zeros(3, jnp.int32))


def foretell(mind, plus):
    """Guesses at today's sign: from the two tokens, and from the exact filter that knows the world (with its odds)."""
    past, (first, second) = mind["past"], mind["tokens"]
    one, two = shapes(*past)
    newest = past[3]
    tokens = jnp.where(one & (first != 0), past[2]*jnp.sign(first),
                       jnp.where(two & (second != 0), past[1]*jnp.sign(second), newest))
    chance = (mind["belief"]*plus).sum()
    return one, two, newest, tokens, jnp.where(jnp.abs(chance-.5) < 1e-6, 0., jnp.sign(chance-.5)), 2*chance-1


def signals(mind, lean, plus, sign, wait, t, looks):
    """Feature of every source at every entrance, [source, entrance]. t: room within the period.

    looks: this individual can use today's taste. Then memory speaks until the taste does; without it, all day.
    """
    one, two, newest, tokens, best, odds = foretell(mind, plus)
    told = jnp.where((t >= wait) & looks, mind["today"], 0)
    fresh = told == 0
    sham_one, sham_two = shapes(*mind["sham"])
    level = jnp.array([newest, jnp.sign(mind["tally"]), newest*(~one & ~two), newest*one, newest*two,
                       newest*(~sham_one & ~sham_two), newest*sham_one, newest*sham_two, tokens, best, odds, 0., 0., 0.])*fresh
    level = level.at[-2:].set(jnp.array([told, sign], jnp.float32))
    x = level[:, None]*lean
    return jnp.where(t > 0, x.at[SOURCES.index("taste")].set(mind["tasted"]), 0).astype(jnp.float32)


def visit(life, x, labels, draws, meals, extra):
    """fs.visit with extra entrance features and one learned weight for each source."""
    food = jnp.concatenate([jnp.zeros(1), jnp.repeat(meals, 2)]).astype(jnp.float32)[None]
    world = p.World(jnp.zeros((1, 2), jnp.int32), jnp.array([1], jnp.int32), life.alive[None],
                    life.body[None], life.reserve[None], food)
    logits = life.weights[:3] + life.weights[6:] @ extra
    probs = jax.nn.softmax(logits)
    g = jnp.argmax(logits + draws[:3])
    w1, _, cost1 = p.step(world, p.EAT, brain_cost=f.BRAIN_COST)
    score = jnp.concatenate([jax.nn.one_hot(g, 3) - probs, jnp.zeros(3), extra[:, g] - extra @ probs])
    trace = f.TRACE_DECAY*life.trace + score
    new, base, clips, ok = fs.credit(life.weights, trace, life.base, drive(life.body)-drive(w1.body[0]), 0.)
    weights, trace, base = jax.tree.map(lambda a, b: jnp.where(life.alive, a, b),
                                        (new, trace, base), (life.weights, life.trace, life.base))
    active = w1.alive[0]
    logit = weights[3+g]*x
    side = (logit + draws[3] > 0).astype(jnp.int32)
    score = jnp.zeros_like(weights).at[3+g].set((side - jax.nn.sigmoid(logit))*x)
    y = labels[g]
    slot = jnp.array([[0, 1]]) + jnp.array([[0, 1]])*(2*g + side)
    w2, eaten, cost2 = p.step(w1._replace(pos=slot.astype(jnp.int32)), p.EAT, brain_cost=f.BRAIN_COST)
    trace = jnp.where(active, f.TRACE_DECAY*trace + score, trace)
    learned = zones.predict(life.theta, life.held, life.visits, g, x, y, "recent")
    theta, held, visits, point, _ = jax.tree.map(
        lambda a, b: jnp.where(active, a, b), learned, (life.theta, life.held, life.visits, 0., 0.))
    after = fs.Life(w2.alive[0], w2.body[0], w2.reserve[0], weights, trace, base, theta, held, visits)
    kept = life.body + life.reserve + eaten == after.body + after.reserve + cost1 + cost2
    pend = fs.Pending(after, active, drive(w1.body[0]) - drive(w2.body[0]), point, g)
    return pend, dict(gate=jnp.where(life.alive, g, -1), side=jnp.where(active, side, -1), eaten=eaten,
                      ok=ok & kept, clips=jnp.where(life.alive, clips, 0))


def newborn(world):
    life = fs.birth()
    zero = jnp.zeros(6+EXTRA, jnp.float32)
    return life._replace(weights=zero, trace=zero), dict(memory(), belief=jnp.asarray(CHAINS[2], jnp.float32)[world])


def spend(carry, marks, labels, noise, signs, other, leans, world, use, wait, full=False, passed=1.):
    """Whole periods of life. use: which sources reach the choice of entrance; wait: rooms before today's taste may be used.

    carry: a newborn, or a life at the end of a period. other: another individual's signs, for the sham.
    passed: 0 keeps the point for the own forecasts away from every update, while the forecasts go on (experiment 22).
    """
    go, plus = (jnp.asarray(c, jnp.float32)[world] for c in CHAINS[:2])
    looks = use[SOURCES.index("today")] > 0

    def step(carry, a):
        life, mind = carry
        x, y, z, n = a
        q, t = n//ROOMS, n % ROOMS
        sign = jnp.where(t == 0, 1, signs[q])
        extra = signals(mind, leans[q], plus, sign, wait, t, looks)*use[:, None]
        pend, seen = visit(life, x, y, z, (fs.PLAIN + (fs.RICH-fs.PLAIN)*sign*leans[q]).astype(jnp.float32), extra)
        after, clips, ok = fs.settle(pend, passed)
        taste = jnp.where(pend.active, jnp.sign(seen["eaten"]-fs.PLAIN), 0.).astype(jnp.int32)
        note = taste*leans[q][pend.gate]*(t > 0)
        now = jnp.where(note != 0, note, mind["today"])
        mind = dict(mind, today=now, tasted=jnp.where(pend.active, mind["tasted"].at[pend.gate].set(taste), mind["tasted"]))
        mind = jax.tree.map(lambda a, b: jnp.where(t == ROOMS-1, a, b), turn(mind, other[q], go, plus), mind)
        out = dict(gate=seen["gate"].astype(jnp.int8), side=seen["side"].astype(jnp.int8),
                   food=(seen["eaten"]*8).astype(jnp.int8), alive=after.alive, rich=pend.active & (taste > 0),
                   ok=seen["ok"] & ok, clips=seen["clips"]+clips, today=now.astype(jnp.int8))
        return (after, mind), dict(out, state=jnp.concatenate([after.weights, after.trace, after.base[None]])) if full else out
    return jax.lax.scan(step, carry, (marks, labels, noise, jnp.arange(len(marks))))


def ledger(carry, out):
    """What leaves the device for one life."""
    end, mind = carry
    room = {k: v.reshape(-1, ROOMS) for k, v in out.items()}
    return dict(food=room["food"].astype(jnp.int32).sum(1).astype(jnp.int16), alive=room["alive"][:, -1],
                lived=out["alive"].sum(), rich=room["rich"].sum(1).astype(jnp.int8), second=room["rich"][:, 1],
                sign=room["today"][:, -1], weights=end.weights, tokens=mind["tokens"], stock=end.body+end.reserve,
                ok=out["ok"].all(), clips=out["clips"].sum())


def exchange(marks, labels, noise, signs, other, leans, swaps):
    """Three worlds' own learners; then only the three learned weights are replaced, and life goes on at home.

    swaps[k, world]: whose weights that individual gets in arm k. Returns one ledger per arm and world.
    """
    n, use, worlds = SPAN*ROOMS, jnp.asarray(mask("own")), jnp.arange(len(signs))
    at = jnp.array([6+SOURCES.index(k) for k in SHAPED])

    def grow(s, o, w):
        return spend(newborn(w), marks[:n], labels[:n], noise[:n], s[:SPAN], o[:SPAN], leans[:SPAN], w, use, 1)[0]
    life, mind = jax.vmap(grow)(signs, other, worlds)

    def go(whose):
        weights = life.weights.at[:, at].set(life.weights[whose][:, at])

        def one(a, b, s, o, w):
            return ledger(*spend((a, b), marks[n:], labels[n:], noise[n:], s[SPAN:], o[SPAN:], leans[SPAN:], w, use, 1))
        return jax.vmap(one)(life._replace(weights=weights), mind, signs, other, worlds)
    return jax.vmap(go)(swaps), life.alive, life.weights[:, at]
