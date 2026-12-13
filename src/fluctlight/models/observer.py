"""Experiment 08. The learner sees normalized local observations and an action only."""
import jax.numpy as jnp
from jax import Array


def observation(food: Array, walls: Array, body: Array, reserve: Array) -> Array:
    return jnp.concatenate((food.ravel() / 3, walls.ravel().astype(jnp.float32),
                            jnp.stack([body, reserve]) / 10))


def initial() -> Array:
    return jnp.zeros((5, 21, 20), jnp.float32)


def predict(weights, obs, action):
    inputs = jnp.concatenate((jnp.ones(1, jnp.float32), obs))
    u = inputs / jnp.linalg.norm(inputs)
    prior = jnp.zeros(20, jnp.float32).at[:9].set(0.2)
    return u, prior + u @ weights[action]


def update(weights, action, u, prediction, target, train):
    # One SGD step of size 4 on the mean squared error across 20 outputs.
    increment = 0.4 * jnp.outer(u, target - prediction)
    return weights.at[action].add(jnp.where(train, increment, 0.0))
