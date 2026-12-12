"""Phase 0: a pure transition on four stationary sites, with separate evaluation.

Each grid cell is one reusable slot. This is a test fixture for physics and
counterfactual replay, not a policy, mutable genome or an evolutionary loop.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, random

SHAPE = (2, 2)
N = SHAPE[0] * SHAPE[1]
CAPACITY = 10.0
METABOLISM = 0.5
REFILL = 1.0


class World(NamedTuple):
    clock: Array
    key: Array
    food: Array
    next_id: Array
    alive: Array
    uid: Array
    parent: Array
    born: Array
    body: Array
    reserve: Array
    marker: Array
    individual_keys: Array
    # Sentinels for the state reset test. No learning dynamics in Phase 0.
    memory: Array
    eligibility: Array
    peer_id: Array


class Ledger(NamedTuple):
    inflow: Array
    eaten: Array
    from_reserve: Array
    spent: Array
    deaths: Array
    draw: Array


class Observation(NamedTuple):
    body: Array
    reserve: Array
    local_food: Array


def initial(seed: int) -> World:
    key, first_key = random.split(random.PRNGKey(seed))
    idx = jnp.arange(N, dtype=jnp.int32)
    alive = idx == 0
    zero = jnp.zeros(N, dtype=jnp.int32)
    return World(
        clock=jnp.int32(0), key=key, food=jnp.zeros(SHAPE, jnp.float32),
        next_id=jnp.int32(2), alive=alive, uid=alive.astype(jnp.int32),
        parent=zero, born=zero, body=6.0 * alive, reserve=2.0 * alive,
        marker=zero, individual_keys=jnp.zeros((N, 2), jnp.uint32).at[0].set(first_key),
        memory=jnp.zeros(N, jnp.float32), eligibility=jnp.zeros(N, jnp.float32),
        peer_id=zero,
    )


def observe(w: World, i: int) -> Observation:
    return Observation(w.body[i], w.reserve[i], w.food.ravel()[i])


def drive(body: Array, setpoint: Array) -> Array:
    """For live individuals with positive setpoints. No feedback to physics."""
    return jnp.square(jnp.maximum(setpoint - body, 0.0) / setpoint)


def feed(w: World, request: Array, *, capacity: float = CAPACITY):
    """Transfer local food to body then reserve; no cost deducted here."""
    eaten = jnp.where(w.alive & request, w.food.ravel(), 0.0)
    to_body = jnp.minimum(eaten, jnp.maximum(capacity - w.body, 0.0))
    return w._replace(
        body=w.body + to_body,
        reserve=w.reserve + (eaten - to_body),
        food=w.food - eaten.reshape(SHAPE),
    ), eaten


def metabolize(w: World):
    """Body pays first; S covers a shortfall and refills B up to REFILL."""
    spent = jnp.where(w.alive, jnp.minimum(w.body + w.reserve, METABOLISM), 0.0)
    after = w.body - spent
    transfer = jnp.where(w.alive, jnp.minimum(w.reserve, jnp.maximum(REFILL - after, 0.0)), 0.0)
    # Avoid keeping a phantom survivor due to (B - (B + S)) + S roundoff.
    death = w.alive & (w.body + w.reserve <= METABOLISM)
    transfer = jnp.where(death, w.reserve, transfer)
    body = jnp.where(death, 0.0, after + transfer)
    alive = w.alive & ~death
    # References point to immutable identities, never to slot numbers.
    lost_peer = jnp.any((w.peer_id[:, None] == w.uid[None, :]) & death[None, :], axis=1)
    new = w._replace(
        body=body, reserve=w.reserve - transfer, alive=alive,
        uid=jnp.where(death, 0, w.uid), parent=jnp.where(death, 0, w.parent),
        born=jnp.where(death, 0, w.born), marker=jnp.where(death, 0, w.marker),
        individual_keys=jnp.where(death[:, None], 0, w.individual_keys),
        memory=jnp.where(death, 0.0, w.memory), eligibility=jnp.where(death, 0.0, w.eligibility),
        peer_id=jnp.where(death | lost_peer, 0, w.peer_id),
    )
    return new, transfer, spent, death


def step(w: World, request: Array):
    """Fixed exogenous food schedule, then intake, metabolism and death."""
    key, sub = random.split(w.key)
    t = w.clock + 1
    draw = random.bits(sub, (), dtype=jnp.uint32)
    # Bounded integer pulses, sampled deterministically from the world's stream.
    amount = jnp.where(t == 9, 3 + draw % 5, jnp.where(t == 14, 2 + draw % 4, 0))
    inflow = jnp.zeros_like(w.body).at[0].set(amount.astype(jnp.float32))
    w = w._replace(clock=t, key=key, food=w.food + inflow.reshape(SHAPE))
    w, eaten = feed(w, request)
    w, transfer, spent, death = metabolize(w)
    return w, Ledger(inflow, eaten, transfer, spent, death, draw)


def rollout(w: World, requests: Array):
    def advance(state, action):
        next_state, ledger = step(state, action)
        return next_state, (next_state, ledger)

    return jax.lax.scan(advance, w, requests)[1]


# Mock settlement, called after metabolism in the occupancy tests only.
NO_REQUEST, BORN, DEAD, INSUFFICIENT, FULL, LOST_DRAW = range(6)
BIRTH_COST = 4.0
CHILD_BODY = 3.0


class BirthEvent(NamedTuple):
    reason: Array
    paid: Array
    loss: Array


def settle_birth(w: World, request: Array):
    """One atomic admission per call. No mutation or reproductive policy."""
    key, lottery = random.split(w.key)
    eligible = request & w.alive & (w.reserve >= BIRTH_COST)
    free = ~w.alive
    slot = jnp.argmax(free)
    order = random.permutation(lottery, N)
    selected = order[jnp.argmax(eligible[order])]
    success = jnp.any(eligible) & jnp.any(free)
    winner = (jnp.arange(N) == selected) & success
    child = (jnp.arange(N) == slot) & success
    reason = jnp.select(
        [~request, ~w.alive, w.reserve < BIRTH_COST, ~jnp.any(free), winner],
        [NO_REQUEST, DEAD, INSUFFICIENT, FULL, BORN], default=LOST_DRAW,
    )
    paid = jnp.where(winner, BIRTH_COST, 0.0)
    new = w._replace(
        alive=w.alive | child, clock=w.clock, key=key,
        next_id=w.next_id + success.astype(jnp.int32),
        uid=jnp.where(child, w.next_id, w.uid),
        parent=jnp.where(child, w.uid[selected], w.parent),
        born=jnp.where(child, w.clock, w.born),
        body=jnp.where(child, CHILD_BODY, w.body),
        reserve=jnp.where(child, 0.0, w.reserve - paid),
        marker=jnp.where(child, 0, w.marker),
        individual_keys=jnp.where(child[:, None], random.fold_in(key, w.next_id), w.individual_keys),
        memory=jnp.where(child, 0.0, w.memory), eligibility=jnp.where(child, 0.0, w.eligibility),
        peer_id=jnp.where(child, 0, w.peer_id),
    )
    return new, BirthEvent(reason, paid, jnp.where(winner, BIRTH_COST - CHILD_BODY, 0.0))
