"""Three repeatedly accessible gates with disjoint cue transitions (15B–18)."""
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


def predict(theta, held, visits, gate, x, y, schedule="first", *, reserve=None):
    """Keep validation observations disjoint from training, per gate."""
    product = (x*y).astype(jnp.float32)
    old = theta[gate]
    reserved = validation(visits[gate], schedule) if reserve is None else reserve
    replace = reserved & ((visits[gate] == 0) | (schedule == "recent"))
    new = jnp.where(reserved, old, old + .25*(product-old))
    v = held[gate]
    gain = ((v-old)**2 - (v-new)**2) / jnp.maximum(1, (visits > 0).sum())
    return (theta.at[gate].set(new), held.at[gate].set(jnp.where(replace, product, v)),
            visits.at[gate].add(1), jnp.where(reserved, 0., gain), (product-old)**2)


def reserve_at_switch(count, at_half, train_first):
    """Post-switch gate visits only. Never train on a missing validation example."""
    return (count - at_half) % 2 == (train_first & (at_half > 0))


def rollout(roles, marks, outcomes, noise, ecology, mode, *, schedule="first",
            meals=None, protocol=None):
    if mode not in MODES or ecology not in ECOLOGIES:
        raise ValueError("bad zone condition")
    n = len(marks)
    if (not 1 <= n <= 256 or roles.shape != (3,) or marks.shape != (n,)
            or outcomes.shape != (n, 3) or noise.shape != (n, 4)):
        raise ValueError("invalid zone inputs")
    # Pair of slots per gate, preceded by an empty passage. The actor cannot see this array.
    food = jnp.where(outcomes[:, :, None] == jnp.array([-1, 1]), 2., 0.)
    food = jnp.where((roles[None, :, None] == 0) | (ecology == "equal"), 1.125, food)
    old_example = protocol in ("old_on", "old_off")
    if protocol is not None:
        if (protocol not in ("adapt", "stop", "save_on", "save_off", "train_on", "train_off", "old_on", "old_off")
                or ecology != "equal" or schedule != "recent" or mode != "progress"
                or meals is None or meals.shape != (n, 3)):
            raise ValueError("invalid experiment 17/18 protocol")
        food = jnp.broadcast_to(meals[:, :, None], (n, 3, 2))
    elif meals is not None:
        raise ValueError("meals require experiment 17 protocol")
    world = p.initial(jnp.pad(food.reshape(n, 6), ((0, 0), (1, 0))), jnp.array([0, 0]))
    z3, z6 = jnp.zeros(3, jnp.float32), jnp.zeros(6, jnp.float32)
    start = (world, z6, z6, jnp.float32(0.), z3, z3, jnp.zeros(3, jnp.int32), jnp.zeros(3, jnp.int32), z3)

    def step(w, weights, trace, base, room, slot, score, bonus):
        pos = jnp.stack([room, slot])[None, :]
        nxt, eaten, spent = p.step(w._replace(pos=pos), p.EAT, brain_cost=f.BRAIN_COST)
        mod = drive(w.body[0])-drive(nxt.body[0])+bonus-base
        tr = f.TRACE_DECAY*trace + score
        raw = weights if mode == "fixed" else weights + f.WEIGHT_LR*mod*tr
        if protocol == "stop":
            raw = jnp.where(room >= 128, weights, raw)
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
        w, weights, trace, base, theta, held, visits, at_half, earlier = carry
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
        reserve = validation(visits[g], schedule)
        if old_example or protocol in ("save_on", "save_off", "train_on", "train_off"):
            # The experimental intervention acts only on the predictor after choice.
            at_half = jnp.where(room == 128, visits, at_half)
            order = reserve_at_switch(visits[g], at_half[g], protocol.startswith("train"))
            reserve = jnp.where((room >= 128) & (roles[g] == 0), order, reserve)
        candidate = predict(theta, held, visits, g, x, y, schedule, reserve=reserve)
        if old_example:
            # Keep the ordinary validation stream intact. Only the signal to the
            # policy can use the earlier example, once, at the second K visit.
            earlier = jnp.where(room == 128, held, earlier)
            use_earlier = ((room >= 128) & (roles[g] == 0) & (at_half[g] > 0)
                           & (visits[g] == at_half[g]+1) & active & ~reserve)
            old_score = ((earlier[g]-theta[g])**2 - (earlier[g]-candidate[0][g])**2)
            old_score /= jnp.maximum(1, (visits > 0).sum())
        old_loss = (held-theta)**2
        old_loss = jnp.sum(jnp.where(visits > 0, old_loss, 0.))/jnp.maximum(1,(visits>0).sum())
        reserved = active & reserve
        theta, held, visits, progress, error = jax.tree.map(
            lambda a,b: jnp.where(active, a, b), candidate, (theta, held, visits, 0., 0.))
        loss = jnp.sum(jnp.where(visits>0, (held-theta)**2, 0.))/jnp.maximum(1,(visits>0).sum())
        scored = jnp.where(use_earlier, old_score, progress) if old_example else progress
        bonus = {"progress": .5*scored, "error": .5*error, "off": 0., "fixed": 0.}[mode]
        if protocol in ("adapt", "stop"):
            bonus = 0.
        elif protocol in ("save_off", "train_off", "old_off"):
            bonus = jnp.where(room >= 128, 0., bonus)
        state, eaten, cost2, ok2, c2 = step(*state, room, 1+2*g+side, eat_score, bonus)
        w, weights, trace, base = state
        result = dict(gate=jnp.where(entered,g,-1), side=jnp.where(active,side,-1),
                      seen=jnp.where(active,y,0), alive=w.alive[0], body=w.body[0],
                      reserve=w.reserve[0], eaten=eaten, spent=cost1+cost2, food_total=w.food.sum(),
                      baseline=base, weights=weights, trace=trace, visits=visits, theta=theta, held=held,
                      progress=progress, error=error, loss=loss, change=jnp.where(reserved,loss-old_loss,0.),
                      probs=jnp.where(entered,probs,z3), clips=c1+c2, finite=ok1 & ok2)
        if old_example:
            result["scored"] = scored
        return (*state, theta, held, visits, at_half, earlier), result

    return jax.lax.scan(room_step, start, (jnp.arange(n), marks, outcomes, noise))[1]
