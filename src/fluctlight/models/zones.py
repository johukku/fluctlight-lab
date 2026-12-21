"""Three repeatedly accessible gates, with disjoint cue transitions (15B and 16)."""
import jax
import jax.numpy as jnp

from fluctlight.dynamics import phase1 as p
from fluctlight.models import forager as f
from fluctlight.models.paid_cue import drive

MODES = ("progress", "off", "error", "fixed")
ECOLOGIES = ("equal", "risk")


def validation(count, schedule):
    if schedule == "first":
        return count == 0
    if schedule in ("sparse", "recent"):
        return count % 2 == 0
    raise ValueError("unknown validation schedule")


def predict(theta, held, visits, gate, x, y, schedule="first"):
    """Keep validation observations disjoint from training, per gate."""
    product = (x*y).astype(jnp.float32)
    old = theta[gate]
    reserved = validation(visits[gate], schedule)
    replace = reserved & ((visits[gate] == 0) | (schedule == "recent"))
    new = jnp.where(reserved, old, old + .25*(product-old))
    v = held[gate]
    gain = ((v-old)**2 - (v-new)**2) / jnp.maximum(1, (visits > 0).sum())
    return (theta.at[gate].set(new), held.at[gate].set(jnp.where(replace, product, v)),
            visits.at[gate].add(1), jnp.where(reserved, 0., gain), (product-old)**2)


def rollout(roles, marks, outcomes, noise, ecology, mode, *, schedule="first"):
    if mode not in MODES or ecology not in ECOLOGIES:
        raise ValueError("bad zone condition")
    n = len(marks)
    if (not 1 <= n <= 256 or roles.shape != (3,) or marks.shape != (n,)
            or outcomes.shape != (n, 3) or noise.shape != (n, 4)):
        raise ValueError("invalid zone inputs")
    # Pair of slots per gate, preceded by an empty passage. The actor cannot see this array.
    food = jnp.where(outcomes[:, :, None] == jnp.array([-1, 1]), 2., 0.)
    food = jnp.where((roles[None, :, None] == 0) | (ecology == "equal"), 1.125, food)
    world = p.initial(jnp.pad(food.reshape(n, 6), ((0, 0), (1, 0))), jnp.array([0, 0]))
    z3, z6 = jnp.zeros(3, jnp.float32), jnp.zeros(6, jnp.float32)
    start = (world, z6, z6, jnp.float32(0.), z3, z3, jnp.zeros(3, jnp.int32))

    def step(w, weights, trace, base, room, slot, score, bonus):
        pos = jnp.stack([room, slot])[None, :]
        nxt, eaten, spent = p.step(w._replace(pos=pos), p.EAT, brain_cost=f.BRAIN_COST)
        mod = drive(w.body[0])-drive(nxt.body[0])+bonus-base
        tr = f.TRACE_DECAY*trace + score
        raw = weights if mode == "fixed" else weights + f.WEIGHT_LR*mod*tr
        new = jnp.clip(raw, -16., 16.)
        valid = (jnp.isfinite(raw).all() & jnp.isfinite(tr).all() & jnp.isfinite(mod)
                 & (w.body[0]+w.reserve[0]+eaten == nxt.body[0]+nxt.reserve[0]+spent)
                 & (w.food.sum() == nxt.food.sum()+eaten))
        result = (nxt, new, tr, base+f.BASELINE_LR*mod)
        state = jax.tree.map(lambda a,b: jnp.where(w.alive[0], a, b),
                             result, (w, weights, trace, base))
        return state, eaten, spent, valid, jnp.where(w.alive[0], (raw != new).sum(), 0)

    def room_step(carry, args):
        room, x, labels, draws = args
        w, weights, trace, base, theta, held, visits = carry
        entered = w.alive[0]
        logits = weights[:3]
        probs = jax.nn.softmax(logits)
        g = jnp.argmax(logits+draws[:3])
        score = jnp.concatenate([jax.nn.one_hot(g, 3)-probs, z3])
        state, _, cost1, ok1, c1 = step(w, weights, trace, base, room, 0, score, 0.)
        active = state[0].alive[0]
        logit = state[1][3+g]*x
        side = (logit+draws[3] > 0).astype(jnp.int32)
        eat_score = z6.at[3+g].set((side-jax.nn.sigmoid(logit))*x)
        # The visible outcome y arrives only after the side decision.
        y = labels[g]
        candidate = predict(theta, held, visits, g, x, y, schedule)
        old_loss = (held-theta)**2
        old_loss = jnp.sum(jnp.where(visits > 0, old_loss, 0.))/jnp.maximum(1,(visits>0).sum())
        reserved = active & validation(visits[g], schedule)
        theta, held, visits, progress, error = jax.tree.map(
            lambda a,b: jnp.where(active, a, b), candidate, (theta, held, visits, 0., 0.))
        loss = jnp.sum(jnp.where(visits>0, (held-theta)**2, 0.))/jnp.maximum(1,(visits>0).sum())
        bonus = {"progress": .5*progress, "error": .5*error, "off": 0., "fixed": 0.}[mode]
        state, eaten, cost2, ok2, c2 = step(*state, room, 1+2*g+side, eat_score, bonus)
        w, weights, trace, base = state
        result = dict(gate=jnp.where(entered,g,-1), side=jnp.where(active,side,-1),
                      seen=jnp.where(active,y,0), alive=w.alive[0], body=w.body[0],
                      reserve=w.reserve[0], eaten=eaten, spent=cost1+cost2, food_total=w.food.sum(),
                      baseline=base, weights=weights, trace=trace, visits=visits, theta=theta, held=held,
                      progress=progress, error=error, loss=loss, change=jnp.where(reserved,loss-old_loss,0.),
                      probs=jnp.where(entered,probs,z3), clips=c1+c2, finite=ok1 & ok2)
        return (*state, theta, held, visits), result

    return jax.lax.scan(room_step, start, (jnp.arange(n), marks, outcomes, noise))[1]
