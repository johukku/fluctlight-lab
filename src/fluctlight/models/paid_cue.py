"""A finite sequence of forks with optional costly observations (experiments 14-15A)."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from fluctlight.dynamics import phase1 as p
from fluctlight.models import forager as f

MODES = ("learn", "blind", "fixed", "free", "direct")
GATES = ("off", "hunger", "constant")


def choose(weights, features, noise):
    """Only the visible features and the individual's weights affect this binary policy."""
    logit = weights @ features
    prob = jax.nn.sigmoid(logit)
    bit = (logit + noise > 0).astype(jnp.int32)
    return bit, prob, (bit - prob)*features


def drive(body):
    return jnp.square(jnp.maximum(0., 1. - body / 10.))


def gate_features(body, gate):
    """Entrance-gate feature vector for a single pre-gate scalar body."""
    if not isinstance(gate, str) or gate not in GATES:
        raise ValueError(f"unknown gate: {gate!r}")
    b = jnp.asarray(body, dtype=jnp.float32)
    if b.ndim != 0:
        raise ValueError("body must be a scalar")
    if gate == "off":
        return jnp.array([1., 0., 0.], dtype=jnp.float32)
    h = (jnp.float32(.4) if gate == "constant"
         else jnp.maximum(jnp.float32(0.), jnp.float32(1.) - b / jnp.float32(10.)))
    return jnp.stack([jnp.float32(1.), jnp.float32(0.), jnp.float32(0.), h])


def rollout(target, cue, noise, mode, *, gate="off"):
    if mode not in MODES or target.ndim != 1 or not 1 <= len(target) <= 32:
        raise ValueError("unknown policy or invalid room count")
    if not isinstance(gate, str) or gate not in GATES:
        raise ValueError(f"unknown gate: {gate!r}")
    if cue.shape != target.shape or noise.shape != (len(target), 2):
        raise ValueError("invalid cue/noise shape")
    # Column 0 is an empty passage for entry and inspection. The two other
    # columns are the food slots. Each row is accessible for one room only.
    idx = jnp.arange(len(target))
    food = jnp.zeros((len(target), 3), jnp.float32)
    food = food.at[idx, jnp.where(target == 1, 2, 1)].set(3.)
    world = p.initial(food, jnp.array([0, 0]))
    zeros = jnp.zeros(3 if gate == "off" else 4, jnp.float32)
    start = (world, zeros, zeros, jnp.float32(0.))

    def advance(state, room, slot, score, active):
        w, weights, trace, base = state
        # The one-way apparatus fixes which room is reachable. Phase 1 still
        # performs all physical intake, depletion, expenditure and death.
        positioned = w._replace(pos=jnp.stack([room, slot])[None, :])
        new, eaten, spent = p.step(positioned, p.EAT, brain_cost=f.BRAIN_COST)
        mod = drive(w.body[0]) - drive(new.body[0]) - base
        tr = f.TRACE_DECAY*trace + score
        raw = weights if mode == "fixed" else weights + f.WEIGHT_LR*mod*tr
        updated = jnp.clip(raw, -16., 16.)
        candidate = (new, updated, tr, base + f.BASELINE_LR*mod)
        finite = jnp.all(jnp.isfinite(raw)) & jnp.all(jnp.isfinite(tr)) & jnp.isfinite(mod)
        balanced = ((w.body[0] + w.reserve[0] + eaten ==
                     new.body[0] + new.reserve[0] + spent)
                    & (w.food.sum() == new.food.sum() + eaten))
        result = jax.tree.map(lambda a, b: jnp.where(active, a, b), candidate, state)
        clips = jnp.where(active, jnp.count_nonzero(raw != updated), 0)
        valid = finite & (~active | balanced)
        return result, jnp.where(active, eaten, 0.), jnp.where(active, spent, 0.), clips, valid

    def room_step(state, inputs):
        room, symbol, draws = inputs
        entered = state[0].alive[0]
        look, pl, score = choose(state[1], gate_features(state[0].body[0], gate), draws[0])
        if mode == "direct":
            look, pl, score = jnp.int32(0), jnp.float32(0.), zeros
        state, _, s1, c1, ok1 = advance(state, room, 0, score, entered)
        paid = state[0].alive[0] & (look == 1) & (mode != "free")
        state, _, s2, c2, ok2 = advance(state, room, 0, zeros, paid)
        can_eat = state[0].alive[0]
        seen = jnp.where(can_eat & (look == 1) & (mode != "blind"), symbol, 0)
        eat_feat = (jnp.array([0., 1., seen], jnp.float32) if gate == "off"
                    else jnp.array([0., 1., seen, 0.], jnp.float32))
        side, pr, score = choose(state[1], eat_feat, draws[1])
        state, eaten, s3, c3, ok3 = advance(state, room, 1 + side, score, can_eat)
        w, weights, trace, base = state
        result = dict(look=jnp.where(entered, look, -1), side=jnp.where(can_eat, side, -1),
                      seen=seen, p_look=jnp.where(entered, pl, 0.), p_right=jnp.where(can_eat, pr, 0.),
                      alive=w.alive[0], body=w.body[0], reserve=w.reserve[0], food_total=w.food.sum(),
                      eaten=eaten, spent=s1+s2+s3, extra=s2, weights=weights, trace=trace,
                      baseline=base, clips=c1+c2+c3, finite=ok1 & ok2 & ok3)
        return state, result

    return jax.lax.scan(room_step, start, (idx, cue, noise))[1]
