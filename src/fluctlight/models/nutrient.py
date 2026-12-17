"""Phase 1 experiment 12: two-label nutrient discrimination rollout in pure JAX."""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from fluctlight.dynamics import phase1 as p
from fluctlight.models import forager as f

ARMS = ("F", "S", "D")
WEIGHT_CLIP = f.GAIN_WEIGHT_CLIP

BASE_WEIGHTS_6 = (1.5, 2.5, -3.0, 0.0, 0.0, 0.0)
BASE_WEIGHTS_10 = (1.5, 2.5, -3.0, 0.0, 0.0, 0.0, 1.5, 2.5, 0.0, 0.0)


def _validate_arm(arm: str) -> None:
    if not isinstance(arm, str) or arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}. Expected one of {ARMS}.")


def _validate_nutrient(nutrient: int) -> int:
    if isinstance(nutrient, bool) or not isinstance(nutrient, int) or nutrient not in (1, 2):
        raise ValueError(f"nutrient must be Python int 1 or 2, got {nutrient!r}")
    return nutrient


def weight_dim(arm: str) -> int:
    """Return coefficient dimension for arm (6 for F/S, 10 for D)."""
    _validate_arm(arm)
    return 10 if arm == "D" else 6


def initial_weights(arm: str) -> Array:
    """Return initial float32 policy weights for the given arm."""
    _validate_arm(arm)
    base = BASE_WEIGHTS_10 if arm == "D" else BASE_WEIGHTS_6
    return jnp.array(base, dtype=jnp.float32)


def _drive(body: Array) -> Array:
    h = jnp.maximum(jnp.float32(0.0), jnp.float32(1.0) - body / jnp.float32(f.BODY_SCALE))
    return h * h


def _features_shared(
    label3: Array, wall3: Array, body: Array | float, reserve: Array | float
) -> Array:
    """Build float32[5, 6] features treating both labels (1 and 2) as food=3."""
    food3_seen = jnp.where(
        label3 > jnp.int32(0), jnp.float32(f.FOOD_SCALE), jnp.float32(0.0)
    )
    return f.features(food3_seen, wall3, body, reserve)


def _features_split(
    label3: Array, wall3: Array, body: Array | float, reserve: Array | float
) -> Array:
    """Build float32[5, 10] features [mA, cA, wall, eat, hA, sA, mB, cB, hB, sB]."""
    is_a = (label3 == jnp.int32(1)).astype(jnp.float32)
    is_b = (label3 == jnp.int32(2)).astype(jnp.float32)
    w3 = jnp.asarray(wall3, dtype=jnp.float32)
    b = jnp.asarray(body, dtype=jnp.float32)
    s_raw = jnp.asarray(reserve, dtype=jnp.float32)

    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)

    m_a = jnp.array(
        [is_a[0, 1], is_a[1, 2], is_a[2, 1], is_a[1, 0], zero], dtype=jnp.float32
    )
    c_a = jnp.array([zero, zero, zero, zero, is_a[1, 1]], dtype=jnp.float32)
    m_b = jnp.array(
        [is_b[0, 1], is_b[1, 2], is_b[2, 1], is_b[1, 0], zero], dtype=jnp.float32
    )
    c_b = jnp.array([zero, zero, zero, zero, is_b[1, 1]], dtype=jnp.float32)
    wall_flag = jnp.array(
        [w3[0, 1], w3[1, 2], w3[2, 1], w3[1, 0], zero], dtype=jnp.float32
    )
    eat_flag = jnp.array([zero, zero, zero, zero, one], dtype=jnp.float32)

    h = jnp.maximum(zero, one - b / jnp.float32(f.BODY_SCALE))
    s = jnp.clip(s_raw / jnp.float32(f.RESERVE_SCALE), zero, one)
    mc_a = m_a + c_a
    mc_b = m_b + c_b
    return jnp.stack(
        [m_a, c_a, wall_flag, eat_flag, h * mc_a, s * mc_a, m_b, c_b, h * mc_b, s * mc_b],
        axis=-1,
    )


def _policy_features(
    label3: Array, wall3: Array, body: Array | float, reserve: Array | float, arm: str
) -> Array:
    if arm == "D":
        return _features_split(label3, wall3, body, reserve)
    return _features_shared(label3, wall3, body, reserve)


def rollout(
    labels: Array,
    noise: Array,
    nutrient: int,
    arm: str,
    *,
    eval_weights: Array | None = None,
    season: tuple[int, bool, str] | None = None,
) -> dict[str, Array]:
    """Run a single-world T-step rollout on a 16x16 two-label grid (0=empty, 1=A, 2=B)."""
    _validate_arm(arm)
    nut_id = _validate_nutrient(nutrient)

    labels_raw = jnp.asarray(labels)
    if labels_raw.shape != (16, 16) or not jnp.issubdtype(labels_raw.dtype, jnp.integer):
        raise ValueError("Expected integer labels[16, 16]")
    labels0 = labels_raw.astype(jnp.int32)

    noise_arr = jnp.asarray(noise, dtype=jnp.float32)
    if noise_arr.ndim != 2 or noise_arr.shape[1] != 5:
        raise ValueError("Expected noise[T, 5]")

    if season is not None:
        if not isinstance(season, tuple) or len(season) != 3:
            raise ValueError("season must be (cut, flip, mode)")
        cut, flip, mode = season
        if (arm != "D" or eval_weights is not None or type(cut) is not int
                or not 1 <= cut < len(noise_arr) or type(flip) is not bool
                or not isinstance(mode, str) or mode not in ("full", "hold", "common")):
            raise ValueError("invalid season or incompatible policy")

    n_weights = weight_dim(arm)
    if eval_weights is not None:
        weights0 = jnp.asarray(eval_weights, dtype=jnp.float32)
        if weights0.shape != (n_weights,):
            raise ValueError(f"Expected eval_weights[{n_weights}] for arm {arm!r}")
        learns = False
    else:
        weights0 = initial_weights(arm)
        learns = arm in ("S", "D")

    food0 = jnp.where(
        labels0 == jnp.int32(nut_id), jnp.float32(f.FOOD_SCALE), jnp.float32(0.0)
    )
    w0 = p.initial(food0, jnp.array([8, 8], dtype=jnp.int32))
    baseline0 = jnp.float32(0.0)
    trace0 = jnp.zeros((n_weights,), dtype=jnp.float32)

    zero = jnp.float32(0.0)
    decay = jnp.float32(f.TRACE_DECAY)
    base_lr = jnp.float32(f.BASELINE_LR)
    weight_lr = jnp.float32(f.WEIGHT_LR)
    clip_lim = jnp.float32(WEIGHT_CLIP)

    def step_fn(
        carry: tuple[p.World, Array, Array, Array, Array],
        inputs,
    ) -> tuple[tuple[p.World, Array, Array, Array, Array], dict[str, Array]]:
        w, label_grid, weights, baseline, trace = carry
        if season is None:
            noise_t = inputs
        else:
            noise_t, t = inputs
            if flip:
                # Only the external appearance changes. Physical stores stay in place.
                label_grid = jnp.where((t == cut) & (label_grid > 0), 3 - label_grid, label_grid)
        alive_before = w.alive[0]

        # Expose only local 3x3 labels, walls, body, and reserve; never physical w.food or nutrient.
        label_f3, wall3 = p.observe(w._replace(food=label_grid.astype(jnp.float32)))
        label3 = label_f3.astype(jnp.int32)
        old_body = w.body[0]
        old_reserve = w.reserve[0]
        here_live = label3[1, 1]

        x_feat = _policy_features(label3, wall3, old_body, old_reserve, arm)
        logits = x_feat @ weights
        probs = jax.nn.softmax(logits)
        act_live = jnp.argmax(logits + noise_t).astype(jnp.int32)

        y_before = w.pos[0, 0]
        x_before = w.pos[0, 1]
        eat_now = alive_before & (act_live == p.EAT)
        consumed_live = jnp.where(eat_now, here_live, jnp.int32(0))
        next_labels = label_grid.at[y_before, x_before].set(
            jnp.where(eat_now, jnp.int32(0), label_grid[y_before, x_before])
        )

        w_step, eaten_live, spent_live = p.step(w, act_live, brain_cost=f.BRAIN_COST)
        food_total = jnp.sum(w_step.food)

        reward_live = _drive(old_body) - _drive(w_step.body[0])
        mod_live = reward_live - baseline
        baseline_live = baseline + base_lr * mod_live

        onehot_a = jax.nn.one_hot(act_live, 5, dtype=jnp.float32)
        trace_live = decay * trace + x_feat.T @ (onehot_a - probs)

        if learns:
            delta_live = weight_lr * mod_live * trace_live
            if season is not None and mode == "hold":
                delta_live = jnp.where(t >= cut, zero, delta_live)
            if season is not None and mode == "common":
                # Project increments, retaining the preference acquired before the switch.
                twin = delta_live[jnp.array([6, 7, 2, 3, 8, 9, 0, 1, 4, 5])]
                delta_live = jnp.where(t >= cut, (delta_live + twin) * .5, delta_live)
            raw_weights_live = weights + delta_live
            weights_live = jnp.clip(raw_weights_live, -clip_lim, clip_lim)
            clipped_live = jnp.count_nonzero(weights_live != raw_weights_live).astype(jnp.int32)
        else:
            delta_live = jnp.zeros((n_weights,), dtype=jnp.float32)
            raw_weights_live = weights
            weights_live = weights
            clipped_live = jnp.int32(0)

        finite_live = (
            jnp.all(jnp.isfinite(noise_t))
            & jnp.all(jnp.isfinite(logits))
            & jnp.all(jnp.isfinite(probs))
            & jnp.isfinite(eaten_live)
            & jnp.isfinite(spent_live)
            & jnp.isfinite(w_step.body[0])
            & jnp.isfinite(w_step.reserve[0])
            & jnp.isfinite(food_total)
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

        finite_out = jnp.where(
            alive_before,
            finite_live,
            jnp.all(jnp.isfinite(next_weights))
            & jnp.isfinite(next_baseline)
            & jnp.isfinite(w_step.body[0])
            & jnp.isfinite(w_step.reserve[0])
            & jnp.isfinite(food_total),
        )

        out = {
            "action": jnp.where(alive_before, act_live, jnp.int32(-1)),
            "y": w_step.pos[0, 0],
            "x": w_step.pos[0, 1],
            "alive": w_step.alive[0],
            "body": w_step.body[0],
            "reserve": w_step.reserve[0],
            "eaten": jnp.where(alive_before, eaten_live, zero),
            "spent": jnp.where(alive_before, spent_live, zero),
            "food_total": food_total,
            "reward": jnp.where(alive_before, reward_live, zero),
            "modulator": jnp.where(alive_before, mod_live, zero),
            "baseline": next_baseline,
            "weights": next_weights,
            "raw_weights": jnp.where(alive_before, raw_weights_live, weights),
            "clipped": jnp.where(alive_before, clipped_live, jnp.int32(0)),
            "finite": finite_out,
            "trace_max": jnp.where(alive_before, jnp.max(jnp.abs(trace_live)), zero),
            "p_eat": jnp.where(alive_before, probs[p.EAT], zero),
            "here": jnp.where(alive_before, here_live, jnp.int32(0)),
            "consumed": consumed_live,
        }
        return (w_step, next_labels, next_weights, next_baseline, next_trace), out

    carry0 = (w0, labels0, weights0, baseline0, trace0)
    xs = noise_arr if season is None else (noise_arr, jnp.arange(len(noise_arr)))
    _, history = jax.lax.scan(step_fn, carry0, xs)
    return history
