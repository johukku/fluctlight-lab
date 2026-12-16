"""Phase 1 experiment 10: shared vs split approach weights (S, H, D) in pure JAX."""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from fluctlight.dynamics import phase1 as p
from fluctlight.models import forager as f

TRAIN_ARMS = ("S", "H", "D")
ARMS = ("S", "H", "D", "eval")
N_WEIGHTS = 7
BASE_WEIGHTS = (1.5, 2.5, -3.0, 0.0, 0.0, 0.0, 1.5)
APPROACH_LR = {
    "S": f.WEIGHT_LR,
    "H": f.WEIGHT_LR * 0.5,
    "D": f.WEIGHT_LR,
}
PROBE_BODY = 6.0
PROBE_RESERVE = 2.0


def _validate_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}. Expected one of {ARMS}.")


def initial_weights(arm: str) -> Array:
    """Return initial float32[7] weights: [wA, c, wall, eat, h*mc, s*mc, wB]."""
    _validate_arm(arm)
    return jnp.array(BASE_WEIGHTS, dtype=jnp.float32)


def _drive(body: Array) -> Array:
    h = jnp.maximum(jnp.float32(0.0), jnp.float32(1.0) - body / jnp.float32(f.BODY_SCALE))
    return h * h


def probe_probs(weights: Array) -> dict[str, Array]:
    """Evaluate fixed probes (B=6, S=2, no walls) on 7-weight vectors [..., 7].

    Empty probe: food=3 at right neighbor (1, 2), here (1, 1)=0 -> reads wA=w[..., 0].
    Occupied probe: food=3 at right neighbor (1, 2) and here (1, 1)=3 -> reads wB=w[..., 6].
    """
    w = jnp.asarray(weights, dtype=jnp.float32)
    if w.ndim < 1 or w.shape[-1] != N_WEIGHTS:
        raise ValueError("Expected weights with trailing dimension 7")

    wall3 = jnp.zeros((3, 3), dtype=jnp.bool_)
    body = jnp.float32(PROBE_BODY)
    reserve = jnp.float32(PROBE_RESERVE)
    food_unit = jnp.float32(f.FOOD_SCALE)

    food_empty = jnp.zeros((3, 3), dtype=jnp.float32).at[1, 2].set(food_unit)
    x_empty = f.features(food_empty, wall3, body, reserve)
    w_empty = w[..., :6]
    probs_empty = jax.nn.softmax(jnp.einsum("aj,...j->...a", x_empty, w_empty), axis=-1)

    food_occ = food_empty.at[1, 1].set(food_unit)
    x_occ = f.features(food_occ, wall3, body, reserve)
    w_occ = jnp.concatenate([w[..., 6:7], w[..., 1:6]], axis=-1)
    probs_occ = jax.nn.softmax(jnp.einsum("aj,...j->...a", x_occ, w_occ), axis=-1)

    return {
        "empty_approach": probs_empty[..., p.RIGHT],
        "empty_eat": probs_empty[..., p.EAT],
        "occupied_approach": probs_occ[..., p.RIGHT],
        "occupied_eat": probs_occ[..., p.EAT],
    }


def rollout(
    food: Array,
    noise: Array,
    arm: str,
    *,
    eval_weights: Array | None = None,
) -> dict[str, Array]:
    """Run a T-step rollout for S, H, D, or a detached frozen-weight eval clone."""
    _validate_arm(arm)
    food_arr = jnp.asarray(food, dtype=jnp.float32)
    noise_arr = jnp.asarray(noise, dtype=jnp.float32)

    if food_arr.shape != (16, 16) or noise_arr.ndim != 2 or noise_arr.shape[1] != 5:
        raise ValueError("Expected food[16,16] and noise[T,5]")

    if arm == "eval":
        # Detached evaluation clones only. Never initialize a learning arm from a snapshot.
        if eval_weights is None:
            raise ValueError("eval arm requires eval_weights[7]")
        weights0 = jnp.asarray(eval_weights, dtype=jnp.float32)
        if weights0.shape != (N_WEIGHTS,):
            raise ValueError("Expected eval_weights[7]")
    else:
        if eval_weights is not None:
            raise ValueError("Snapshots require the detached eval arm")
        weights0 = initial_weights(arm)

    w0 = p.initial(food_arr, jnp.array([8, 8], dtype=jnp.int32))
    baseline0 = jnp.float32(0.0)
    # Keep the original six-component arithmetic in the shared arms. The
    # duplicate slot is materialized only in the history, after the scan.
    shared = arm in ("S", "H")
    if shared:
        weights0 = weights0[:6]
    trace0 = jnp.zeros_like(weights0)

    decay = jnp.float32(f.TRACE_DECAY)
    zero = jnp.float32(0.0)
    clip_lim = jnp.float32(f.WEIGHT_CLIP)
    lr_full = jnp.float32(f.WEIGHT_LR)
    lr6_h = jnp.array(
        [APPROACH_LR["H"], f.WEIGHT_LR, f.WEIGHT_LR, f.WEIGHT_LR, f.WEIGHT_LR, f.WEIGHT_LR],
        dtype=jnp.float32,
    )

    def step_fn(
        carry: tuple[p.World, Array, Array, Array],
        noise_t: Array,
    ) -> tuple[tuple[p.World, Array, Array, Array], dict[str, Array]]:
        w, weights, baseline, trace = carry
        alive_before = w.alive[0]

        food3, wall3 = p.observe(w)
        old_body = w.body[0]
        old_reserve = w.reserve[0]

        x6 = f.features(food3, wall3, old_body, old_reserve)
        here_food = food3[1, 1]
        seen_here_live = here_food > zero
        if shared:
            w_eff6 = weights
        else:
            w_app = jnp.where(seen_here_live, weights[6], weights[0])
            w_eff6 = weights[:6].at[0].set(w_app)

        logits = x6 @ w_eff6
        probs = jax.nn.softmax(logits)
        act_live = jnp.argmax(logits + noise_t).astype(jnp.int32)

        adj_food = jnp.array(
            [food3[0, 1], food3[1, 2], food3[2, 1], food3[1, 0]],
            dtype=jnp.float32,
        )
        seen_adj_live = jnp.any(adj_food > zero)
        accessible_live = seen_here_live | seen_adj_live
        adj_food_5 = jnp.concatenate([adj_food, jnp.array([zero], dtype=jnp.float32)])
        aligned_live = jnp.where(
            seen_here_live, act_live == p.EAT, adj_food_5[act_live] > zero
        )

        w_step, eaten_live, spent_live = p.step(w, act_live, brain_cost=f.BRAIN_COST)
        reward_live = _drive(old_body) - _drive(w_step.body[0])
        mod_live = reward_live - baseline
        baseline_live = baseline + jnp.float32(f.BASELINE_LR) * mod_live

        onehot_a = jax.nn.one_hot(act_live, 5, dtype=jnp.float32)
        score6 = x6.T @ (onehot_a - probs)

        if shared:
            trace_live = decay * trace + score6
            lr = lr_full if arm == "S" else lr6_h
            delta_live = lr * mod_live * trace_live
            raw_weights_live = weights + delta_live
            weights_live = jnp.clip(raw_weights_live, -clip_lim, clip_lim)
            clipped_live = jnp.count_nonzero(weights_live != raw_weights_live).astype(jnp.int32)
        elif arm == "D":
            # Always decay both approach traces; add score only to the current observed context.
            g_empty = jnp.where(seen_here_live, zero, score6[0])
            g_occ = jnp.where(seen_here_live, score6[0], zero)
            score7 = jnp.array(
                [g_empty, score6[1], score6[2], score6[3], score6[4], score6[5], g_occ],
                dtype=jnp.float32,
            )
            trace_live = decay * trace + score7
            delta_live = lr_full * mod_live * trace_live
            raw_weights_live = weights + delta_live
            weights_live = jnp.clip(raw_weights_live, -clip_lim, clip_lim)
            clipped_live = jnp.count_nonzero(weights_live != raw_weights_live).astype(jnp.int32)
        else:
            g_empty = jnp.where(seen_here_live, zero, score6[0])
            g_occ = jnp.where(seen_here_live, score6[0], zero)
            score7 = jnp.array(
                [g_empty, score6[1], score6[2], score6[3], score6[4], score6[5], g_occ],
                dtype=jnp.float32,
            )
            trace_live = decay * trace + score7
            delta_live = jnp.zeros((N_WEIGHTS,), dtype=jnp.float32)
            raw_weights_live = weights
            weights_live = weights
            clipped_live = jnp.int32(0)

        finite_live = (
            jnp.all(jnp.isfinite(logits))
            & jnp.all(jnp.isfinite(probs))
            & jnp.isfinite(eaten_live)
            & jnp.isfinite(spent_live)
            & jnp.isfinite(w_step.body[0])
            & jnp.isfinite(w_step.reserve[0])
            & jnp.isfinite(reward_live)
            & jnp.isfinite(mod_live)
            & jnp.isfinite(baseline_live)
            & jnp.all(jnp.isfinite(trace_live))
            & jnp.all(jnp.isfinite(delta_live))
            & jnp.all(jnp.isfinite(raw_weights_live))
            & jnp.all(jnp.isfinite(weights_live))
        )

        next_weights = jnp.where(alive_before, weights_live, weights)
        next_baseline = jnp.where(alive_before, baseline_live, baseline)
        next_trace = jnp.where(alive_before, trace_live, jnp.zeros_like(trace))
        probe_val = f.probe(next_weights[:6], "learn")

        finite_out = jnp.where(
            alive_before,
            finite_live & jnp.isfinite(probe_val),
            jnp.all(jnp.isfinite(next_weights))
            & jnp.isfinite(next_baseline)
            & jnp.isfinite(probe_val),
        )

        out = {
            "y": w_step.pos[0, 0],
            "x": w_step.pos[0, 1],
            "alive": w_step.alive[0],
            "body": w_step.body[0],
            "reserve": w_step.reserve[0],
            "food_total": jnp.sum(w_step.food),
            "action": jnp.where(alive_before, act_live, jnp.int32(-1)),
            "eaten": jnp.where(alive_before, eaten_live, zero),
            "spent": jnp.where(alive_before, spent_live, zero),
            "reward": jnp.where(alive_before, reward_live, zero),
            "baseline": next_baseline,
            "modulator": jnp.where(alive_before, mod_live, zero),
            "trace_max": jnp.where(alive_before, jnp.max(jnp.abs(trace_live)), zero),
            "delta_max": jnp.where(alive_before, jnp.max(jnp.abs(delta_live)), zero),
            "clipped": jnp.where(alive_before, clipped_live, jnp.int32(0)),
            "finite": finite_out,
            "seen_here": jnp.where(alive_before, seen_here_live, False),
            "seen_adj": jnp.where(alive_before, seen_adj_live, False),
            "accessible": jnp.where(alive_before, accessible_live, False),
            "p_eat": jnp.where(alive_before, probs[p.EAT], zero),
            "aligned": jnp.where(alive_before, aligned_live, False),
            "probe": probe_val,
            "weights": next_weights,
        }
        return (w_step, next_weights, next_baseline, next_trace), out

    carry = (w0, weights0, baseline0, trace0)
    _, history = jax.lax.scan(step_fn, carry, noise_arr)
    if shared:
        w = history["weights"]
        history["weights"] = jnp.concatenate([w, w[:, :1]], axis=-1)
    return history
