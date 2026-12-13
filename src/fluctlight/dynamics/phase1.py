"""Phase 1: single-individual pure JAX transition separating position from slot."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

CAPACITY = 10.0
METABOLISM = 0.5
REFILL = 1.0

UP, RIGHT, DOWN, LEFT, EAT = range(5)


class World(NamedTuple):
    pos: Array      # int32[1, 2] as (y, x)
    uid: Array      # int32[1]
    alive: Array    # bool[1]
    body: Array     # float32[1]
    reserve: Array  # float32[1]
    food: Array     # float32[H, W]


def initial(food: Array, pos: Array) -> World:
    """Create a single live individual (B=6, S=2, uid=1) at (y, x) on a 2D food grid."""
    return World(
        pos=jnp.asarray(pos, dtype=jnp.int32).reshape(1, 2),
        uid=jnp.array([1], dtype=jnp.int32),
        alive=jnp.array([True], dtype=jnp.bool_),
        body=jnp.array([6.0], dtype=jnp.float32),
        reserve=jnp.array([2.0], dtype=jnp.float32),
        food=jnp.asarray(food, dtype=jnp.float32),
    )


def observe(w: World) -> tuple[Array, Array]:
    """Return local 3x3 (food, wall) views; out-of-bounds cells are 0 food and True wall."""
    y, x = w.pos[0, 0], w.pos[0, 1]
    padded_food = jnp.pad(w.food, 1, mode="constant", constant_values=jnp.float32(0.0))
    padded_wall = jnp.pad(
        jnp.zeros(w.food.shape, dtype=jnp.bool_), 1, mode="constant", constant_values=True
    )
    food3x3 = jax.lax.dynamic_slice(padded_food, (y, x), (3, 3))
    wall3x3 = jax.lax.dynamic_slice(padded_wall, (y, x), (3, 3))
    return food3x3, wall3x3


def act(w: World, action: Array | int, *, capacity: float = CAPACITY) -> tuple[World, Array]:
    """Move (0=up, 1=right, 2=down, 3=left) or eat all local food (4), without metabolism."""
    act_id = jnp.asarray(action, dtype=jnp.int32)
    deltas = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1], [0, 0]], dtype=jnp.int32)
    alive = w.alive[0]
    h, width = w.food.shape
    candidate = w.pos[0] + deltas[act_id]
    in_bounds = (
        (candidate[0] >= 0)
        & (candidate[0] < h)
        & (candidate[1] >= 0)
        & (candidate[1] < width)
    )
    next_pos = jnp.where(alive & in_bounds, candidate, w.pos[0])[None, :]

    y, x = next_pos[0, 0], next_pos[0, 1]
    eat_now = alive & (act_id == EAT)
    eaten = jnp.where(eat_now, w.food[y, x], jnp.float32(0.0))
    to_body = jnp.minimum(eaten, jnp.maximum(jnp.float32(capacity) - w.body[0], jnp.float32(0.0)))
    to_reserve = eaten - to_body

    new_food = w.food.at[y, x].set(jnp.where(eat_now, jnp.float32(0.0), w.food[y, x]))
    new_world = w._replace(
        pos=next_pos,
        body=w.body + to_body,
        reserve=w.reserve + to_reserve,
        food=new_food,
    )
    return new_world, eaten


def step(w: World, action: Array | int, *, brain_cost: float = 0.0) -> tuple[World, Array, Array]:
    """Apply action, then Phase 0 metabolism (0.5) + brain_cost, emergency refill (to 1.0), and death."""
    w, eaten = act(w, action)
    alive = w.alive
    cost = jnp.float32(METABOLISM) + jnp.float32(brain_cost)
    refill = jnp.float32(REFILL)
    zero = jnp.float32(0.0)

    total = w.body + w.reserve
    spent = jnp.where(alive, jnp.minimum(total, cost), zero)
    after = w.body - spent
    transfer = jnp.where(alive, jnp.minimum(w.reserve, jnp.maximum(refill - after, zero)), zero)
    # Avoid keeping a phantom survivor due to FP32 subtraction/addition roundoff.
    death = alive & (total <= cost)
    transfer = jnp.where(death, w.reserve, transfer)
    body = jnp.where(death, zero, after + transfer)
    reserve = w.reserve - transfer
    new_alive = alive & ~death

    new_world = w._replace(body=body, reserve=reserve, alive=new_alive)
    return new_world, eaten, spent[0]
