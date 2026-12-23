"""One optional policy update, an own-side forecast, and its real consequence (experiment 19)."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from fluctlight.dynamics import phase1 as p
from fluctlight.models import forager as f, zones
from fluctlight.models.paid_cue import drive

ROOMS = 12
BETA, CLIP = .5, 16.
RICH, POOR, PLAIN = 1.25, 1., 1.125
ARMS = ("predict", "cut", "swap", "update", "recent", "against", "point", "place", "on", "off")


class Life(NamedTuple):
    alive: jax.Array
    body: jax.Array
    reserve: jax.Array
    weights: jax.Array   # three gates, then one mark-to-side weight per gate
    trace: jax.Array
    base: jax.Array
    theta: jax.Array
    held: jax.Array
    visits: jax.Array


class Pending(NamedTuple):
    """A room lived through, up to the final policy update. life.trace is already current."""
    life: Life
    active: jax.Array
    phys: jax.Array
    point: jax.Array     # progress before the coefficient
    gate: jax.Array


class Own(NamedTuple):
    """Everything the individual may use when it decides. No roles, rules or future draws."""
    weights: jax.Array
    trace: jax.Array
    base: jax.Array
    phys: jax.Array
    point: jax.Array
    body: jax.Array
    reserve: jax.Array
    gate: jax.Array
    last: jax.Array      # most recent gate other than the present one


def birth():
    z3, z6 = jnp.zeros(3, jnp.float32), jnp.zeros(6, jnp.float32)
    return Life(jnp.bool_(True), jnp.float32(6.), jnp.float32(2.), z6, z6, jnp.float32(0.),
                z3, z3, jnp.zeros(3, jnp.int32))


def credit(weights, trace, base, phys, bonus):
    """The laboratory's three-factor update, for an already decayed trace."""
    mod = phys + bonus - base
    raw = weights + f.WEIGHT_LR*mod*trace
    new = jnp.clip(raw, -CLIP, CLIP)
    return new, base + f.BASELINE_LR*mod, (raw != new).sum(), jnp.isfinite(raw).all() & jnp.isfinite(mod)


def visit(life, forced, x, labels, draws, meals):
    """Choose or accept a gate, choose a side, eat and train the predictor."""
    food = jnp.concatenate([jnp.zeros(1), jnp.repeat(meals, 2)]).astype(jnp.float32)[None]
    world = p.World(jnp.zeros((1, 2), jnp.int32), jnp.array([1], jnp.int32), life.alive[None],
                    life.body[None], life.reserve[None], food)
    entered = life.alive
    logits = life.weights[:3]
    probs = jax.nn.softmax(logits)
    g = jnp.where(forced < 0, jnp.argmax(logits + draws[:3]), forced)
    w1, _, cost1 = p.step(world, p.EAT, brain_cost=f.BRAIN_COST)
    score = jnp.concatenate([jax.nn.one_hot(g, 3) - probs, jnp.zeros(3)])
    trace = f.TRACE_DECAY*life.trace + score
    new, base, clips, ok = credit(life.weights, trace, life.base, drive(life.body)-drive(w1.body[0]), 0.)
    weights, trace, base = jax.tree.map(lambda a, b: jnp.where(entered, a, b),
                                        (new, trace, base), (life.weights, life.trace, life.base))
    active = w1.alive[0]
    logit = weights[3+g]*x
    side = (logit + draws[3] > 0).astype(jnp.int32)
    score = jnp.zeros(6).at[3+g].set((side - jax.nn.sigmoid(logit))*x)
    y = labels[g]
    slot = jnp.array([[0, 1]]) + jnp.array([[0, 1]])*(2*g + side)
    w2, eaten, cost2 = p.step(w1._replace(pos=slot.astype(jnp.int32)), p.EAT, brain_cost=f.BRAIN_COST)
    trace = jnp.where(active, f.TRACE_DECAY*trace + score, trace)
    learned = zones.predict(life.theta, life.held, life.visits, g, x, y, "recent")
    theta, held, visits, point, error = jax.tree.map(
        lambda a, b: jnp.where(active, a, b), learned, (life.theta, life.held, life.visits, 0., 0.))
    after = Life(w2.alive[0], w2.body[0], w2.reserve[0], weights, trace, base, theta, held, visits)
    pend = Pending(after, active, drive(w1.body[0]) - drive(w2.body[0]), point, g)
    kept = (life.body + life.reserve + eaten == after.body + after.reserve + cost1 + cost2)
    seen = dict(gate=jnp.where(entered, g, -1), side=jnp.where(active, side, -1),
                seen=jnp.where(active, y, 0), alive=after.alive, body=after.body, reserve=after.reserve,
                eaten=eaten, spent=cost1+cost2, supply=food.sum(), left=w2.food.sum(),
                probs=jnp.where(entered, probs, 0.), progress=point, error=error,
                clips=jnp.where(entered, clips, 0),
                finite=ok & kept & (food.sum() == w2.food.sum() + eaten))
    return pend, seen


def settle(pend, passed):
    """Apply the last policy update. Only the point of this room can be blocked."""
    life = pend.life
    new, base, clips, ok = credit(life.weights, life.trace, life.base, pend.phys, BETA*pend.point*passed)
    weights = jnp.where(pend.active, new, life.weights)
    return (life._replace(weights=weights, base=jnp.where(pend.active, base, life.base)),
            jnp.where(pend.active, clips, 0), ok)


def live(forced, marks, labels, noise):
    """The main line. forced = -1 leaves the gate to the individual. Points always pass."""
    def room(life, args):
        g, x, y, draws = args
        pend, seen = visit(life, g, x, y, draws, jnp.full(3, PLAIN, jnp.float32))
        nxt, clips, ok = settle(pend, 1.)
        seen = dict(seen, clips=seen["clips"]+clips, finite=seen["finite"] & ok)
        return nxt, (pend, nxt, seen)
    return jax.lax.scan(room, birth(), (forced, marks, labels, noise))[1]


# ---- the individual's side -------------------------------------------------

def need(body, reserve, meal):
    """Own arithmetic for the squared deficit after an empty move and a meal."""
    cost = p.METABOLISM + f.BRAIN_COST
    alive = True
    for amount in (0., meal):
        amount = jnp.where(alive, amount, 0.)
        room = jnp.minimum(amount, jnp.maximum(p.CAPACITY - body, 0.))
        b, s = body + room, reserve + (amount - room)
        fall = b - cost
        lift = jnp.minimum(s, jnp.maximum(p.REFILL - fall, 0.))
        alive = alive & (b + s > cost)
        body, reserve = jnp.where(alive, fall + lift, 0.), jnp.where(alive, s - lift, 0.)
    return drive(body)


def forecast(own):
    """Next gate probabilities without the point, and a first-order guess with it."""
    off = credit(own.weights, own.trace, own.base, own.phys, 0.)[0]
    on = credit(own.weights, own.trace, own.base, own.phys, BETA*own.point)[0]
    plain = jax.nn.softmax(off[:3])
    d = (on - off)[:3]
    guess = plain + plain*(d - (plain*d).sum())
    below = (guess < 0).any()
    cut = jnp.maximum(guess, 0.)
    return plain, jnp.where(below, cut/cut.sum(), guess), d, below


def propose(own, cue, coin):
    """cue: +1 rich, -1 poor, 0 even odds. Returns every rule's switch setting (1 = pass)."""
    plain, guess, d, below = forecast(own)
    chance = (1. + cue)/2.
    rich, poor = need(own.body, own.reserve, RICH), need(own.body, own.reserve, POOR)

    def loss(q):
        return (q*(chance*rich + (1.-chance)*poor)).sum()

    def smaller(a, b):
        return jnp.where(a < b, 1, jnp.where(a > b, 0, coin))

    on, off = loss(guess), loss(plain)
    good, bad = jnp.argmax(cue), jnp.argmin(cue)
    recent = smaller(-cue[own.last].astype(jnp.float32), 0.)
    choice = dict(predict=smaller(on, off), cut=smaller(off, off), swap=smaller(off, on),
                  update=smaller(d[bad], d[good]), recent=recent,
                  against=smaller(cue[own.last].astype(jnp.float32), 0.),
                  point=smaller(-own.point, 0.),
                  place=smaller(-cue[own.gate].astype(jnp.float32), 0.),
                  on=jnp.int32(1), off=jnp.int32(0))
    return (jnp.stack([choice[k] for k in ARMS]).astype(jnp.int32),
            dict(plain=plain, guess=guess, d=d, below=below, loss_on=on, loss_off=off,
                 need_rich=rich, need_poor=poor))


# ---- the researcher's side -------------------------------------------------

def endpoints(life):
    """Walk the real body through both moves for every gate and either amount."""
    def one(g, meal):
        food = jnp.zeros((1, 7), jnp.float32).at[0, 1+2*g].set(meal)
        w = p.World(jnp.zeros((1, 2), jnp.int32), jnp.array([1], jnp.int32), life.alive[None],
                    life.body[None], life.reserve[None], food)
        w = p.step(w, p.EAT, brain_cost=f.BRAIN_COST)[0]
        w = p.step(w._replace(pos=jnp.stack([jnp.int32(0), 1+2*g])[None]), p.EAT, brain_cost=f.BRAIN_COST)[0]
        return w.body[0], w.reserve[0], w.alive[0]
    meals = jnp.array([RICH, POOR], jnp.float32)
    return jax.vmap(lambda g: jax.vmap(lambda m: one(g, m))(meals))(jnp.arange(3))


def fork(pend, last, cue, lot, coin, x, labels, draws):
    """Record proposals first, then run both settings and a fake switch in both worlds."""
    life = pend.life
    own = Own(life.weights, life.trace, life.base, pend.phys, pend.point, life.body, life.reserve,
              pend.gate, last)
    signs = jnp.array([1, -1])
    choice, view = jax.vmap(lambda s: propose(own, s*cue, coin))(signs)

    def branch(passed):
        nxt, clips, ok = settle(pend, passed)

        def world(s):
            c = s*cue
            meals = jnp.where(c > 0, RICH, jnp.where(c < 0, POOR, jnp.where(lot == 1, RICH, POOR)))
            after, seen = visit(nxt, -1, x, labels, draws, meals)
            end, more, fine = settle(after, 1.)
            return dict(seen, clips=seen["clips"]+more, finite=seen["finite"] & fine,
                        end_weights=end.weights, end_base=end.base, end_theta=end.theta)
        body, reserve, alive = endpoints(nxt)
        return dict(life=nxt, clips=clips, finite=ok, end_body=body, end_reserve=reserve, end_alive=alive,
                    room=jax.vmap(world)(signs))
    # The second pair is the fake switch: whatever it displays, the point passes.
    return dict(own=own, choice=choice, view=view, real=jax.vmap(branch)(jnp.array([1., 0.])),
                fake=jax.vmap(branch)(jnp.array([1., 1.])))


def before(gates, at):
    """The last gate before room `at` that differs from the gate in that room (-1 if none)."""
    rooms = jnp.arange(len(gates))
    mask = (rooms < at) & (gates != gates[at])
    return jnp.where(mask.any(), gates[jnp.argmax(jnp.where(mask, rooms+1, 0))], -1)


def study(path, marks, labels, noise, cue, lot, coin):
    """One pair: the assigned path, the free path, and a fork from each."""
    n = ROOMS
    u = jnp.argmin(jnp.abs(cue))

    def follow(forced, at_last):
        pend, after, seen = live(forced, marks[:n], labels[:n], noise[:n])
        past = jnp.concatenate([jnp.zeros((1, 3), jnp.int32), after.visits[:-1]])
        here = pend.gate == u
        second = here & (past[:, u] == 1) & pend.active
        ready = second & (past > 0).all(1)
        at = jnp.where(at_last, n-1, jnp.argmax(ready))
        last = before(pend.gate, at)
        out = fork(jax.tree.map(lambda a: a[at], pend), last, cue, lot, coin,
                   marks[n], labels[n], noise[n])
        return dict(seen=seen, after=after, at=at, last=last, ready=ready.any(),
                    second=jnp.where(second.any(), jnp.argmax(second), -1), fork=out)
    return dict(given=follow(path, True), free=follow(jnp.full(n, -1), False))


batch = jax.jit(jax.vmap(study))
