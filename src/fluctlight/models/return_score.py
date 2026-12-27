"""Exp 27. Signed improvement on the individual's own held-out transitions."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from fluctlight.models import observer

CONDITIONS = ("off", "all", "visual", "body")
MASKS = ((0, 0), (1, 1), (1, 0), (0, 1))


class Held(NamedTuple):
    obs: Array
    action: Array
    target: Array
    count: Array
    loss: Array


def empty(steps: int) -> Held:
    # Even an artificial all-storage tape must never overwrite an earlier example.
    return Held(jnp.zeros((steps, 20), jnp.float32), jnp.full(steps, -1, jnp.int32),
                jnp.zeros((steps, 20), jnp.float32), jnp.int32(0), jnp.float32(0))


def score(memory, before, after, obs, action, target, prediction, alive_before, holdout, mask):
    """The mask affects only the downstream scalar, never prediction or storage."""
    stored = alive_before & holdout
    trained = alive_before & ~holdout
    eligible = trained & (memory.count > 0)
    same = memory.action == action

    def squared_error(model):
        # Only the current action's matrix can change. Score that action in parallel.
        pred = jax.vmap(lambda o: observer.predict(model, o, action)[1])(memory.obs)
        return (pred - memory.target)**2

    delta = squared_error(before) - squared_error(after)
    # Other actions remain in the denominator. Every component has the same scale.
    kept = jnp.where(eligible & same[:, None], delta, 0.)
    components = kept.sum(axis=0) / (20 * jnp.maximum(memory.count, 1))
    food = components[:9].sum()
    walls = components[9:18].sum()
    body = components[18:].sum()
    progress = food + walls + body
    delivered = mask[0] * (food + walls) + mask[1] * body

    # Archive loss before minus loss after addition. The first insertion sets
    # the reference loss. Membership changes never enter the reward.
    example_loss = jnp.mean((prediction - target)**2)
    enlarged = (memory.count * memory.loss + example_loss) / (memory.count + 1)
    exchange = jnp.where(stored & (memory.count > 0), memory.loss - enlarged, 0.)
    loss = jnp.where(stored, enlarged, memory.loss - progress)
    count = memory.count + stored.astype(jnp.int32)

    def append(bank):
        i = bank.count
        return Held(bank.obs.at[i].set(obs), bank.action.at[i].set(action),
                    bank.target.at[i].set(target), bank.count, bank.loss)

    bank = jax.lax.cond(stored, append, lambda old: old, memory)
    bank = bank._replace(count=count, loss=loss)
    return bank, {
        "stored": stored, "trained": trained, "empty_eval": trained & (memory.count == 0),
        "same_action": jnp.where(trained, same.sum(), 0), "valid_eval": count,
        "components": components, "food_gain": food, "wall_gain": walls, "body_gain": body,
        "progress": progress, "delivered": delivered, "exchange": exchange, "eval_loss": loss,
    }
