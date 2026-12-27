"""Phase 1 local-policy forager in pure JAX."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array

from fluctlight.dynamics import phase1 as p
from fluctlight.models import observer, return_score

ARMS = ("random", "blind", "reflex", "learn", "instant", "no_body", "blank")
_ZERO_INIT_ARMS = ("random", "blank")
_LEARNING_ARMS = ("learn", "instant", "no_body", "blank")

BRAIN_COST = 0.0625
FOOD_SCALE = 3.0
BODY_SCALE = 10.0
RESERVE_SCALE = 10.0
BASELINE_LR = 0.1
TRACE_DECAY = 0.8
WEIGHT_LR = 1.5
WEIGHT_CLIP = 4.0
GAIN_WEIGHT_CLIP = 16.0

_BASE_WEIGHTS = (1.5, 2.5, -3.0, 0.0, 0.0, 0.0)


def _validate_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}. Expected one of {ARMS}.")


def initial_weights(arm: str) -> Array:
    """Return initial float32[6] policy weights for the given arm."""
    _validate_arm(arm)
    if arm in _ZERO_INIT_ARMS:
        return jnp.zeros((6,), dtype=jnp.float32)
    return jnp.array(_BASE_WEIGHTS, dtype=jnp.float32)


def features(food3: Array, wall3: Array, body: Array | float, reserve: Array | float) -> Array:
    """Build float32[5, 6] action features (UP, RIGHT, DOWN, LEFT, EAT) from local views and B, S."""
    f3 = jnp.asarray(food3, dtype=jnp.float32)
    w3 = jnp.asarray(wall3, dtype=jnp.float32)
    b = jnp.asarray(body, dtype=jnp.float32)
    s_raw = jnp.asarray(reserve, dtype=jnp.float32)

    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    food_scale = jnp.float32(FOOD_SCALE)

    m = jnp.array(
        [f3[0, 1], f3[1, 2], f3[2, 1], f3[1, 0], zero],
        dtype=jnp.float32,
    ) / food_scale
    c = jnp.array([zero, zero, zero, zero, f3[1, 1]], dtype=jnp.float32) / food_scale
    wall_flag = jnp.array(
        [w3[0, 1], w3[1, 2], w3[2, 1], w3[1, 0], zero],
        dtype=jnp.float32,
    )
    eat_flag = jnp.array([zero, zero, zero, zero, one], dtype=jnp.float32)

    h = jnp.maximum(zero, one - b / jnp.float32(BODY_SCALE))
    s = jnp.clip(s_raw / jnp.float32(RESERVE_SCALE), zero, one)
    mc = m + c
    return jnp.stack([m, c, wall_flag, eat_flag, h * mc, s * mc], axis=-1)


def _policy_features(
    food3: Array, wall3: Array, body: Array | float, reserve: Array | float, arm: str
) -> Array:
    f3 = jnp.zeros_like(food3, dtype=jnp.float32) if arm == "blind" else food3
    x = features(f3, wall3, body, reserve)
    if arm == "no_body":
        x = x.at[:, 4:6].set(jnp.float32(0.0))
    return x


def _readout(weights: Array, here: Array, cut_empty: bool) -> Array:
    """Mask only the learned EAT intercept on empty cells, never its stored value."""
    if not cut_empty:
        return weights
    return weights.at[3].set(jnp.where(here == 0, _BASE_WEIGHTS[3], weights[3]))


def probe(weights: Array, arm: str, *, cut_empty: bool = False) -> Array:
    """Return P(RIGHT) on the shared probe input (B=3, S=2, no walls, right food=3, here=0)."""
    _validate_arm(arm)
    food3 = jnp.zeros((3, 3), dtype=jnp.float32).at[1, 2].set(jnp.float32(3.0))
    wall3 = jnp.zeros((3, 3), dtype=jnp.bool_)
    x = _policy_features(food3, wall3, jnp.float32(3.0), jnp.float32(2.0), arm)
    w = jnp.asarray(weights, dtype=jnp.float32)
    return jax.nn.softmax(x @ _readout(w, food3[1, 1], cut_empty))[p.RIGHT]


def _drive(body: Array) -> Array:
    h = jnp.maximum(jnp.float32(0.0), jnp.float32(1.0) - body / jnp.float32(BODY_SCALE))
    return h * h


def rollout(
    food: Array, noise: Array, arm: str, *, cut_empty: bool = False,
    reflex_scale: float = 1.0, forced_modulator: Array | None = None,
    observer_holdout: Array | None = None, log_grid: bool = False,
    eval_weights: Array | None = None,
) -> dict[str, Array]:
    """Run a T-step rollout on a 16x16 food grid with pre-sampled Gumbel noise[T, 5]."""
    _validate_arm(arm)
    food_arr = jnp.asarray(food, dtype=jnp.float32)
    noise_arr = jnp.asarray(noise, dtype=jnp.float32)

    w0 = p.initial(food_arr, jnp.array([8, 8], dtype=jnp.int32))
    if food_arr.shape != (16, 16) or noise_arr.ndim != 2 or noise_arr.shape[1] != 5:
        raise ValueError("Expected food[16,16] and noise[T,5]")
    weights0 = initial_weights(arm)
    if eval_weights is not None:
        # Detached evaluation clones only. Never initialize a learning arm from a snapshot.
        if (arm != "reflex" or reflex_scale != 1. or cut_empty
                or forced_modulator is not None or observer_holdout is not None):
            raise ValueError("Snapshots require an isolated, unmodified fixed policy")
        weights0 = jnp.asarray(eval_weights, dtype=jnp.float32)
        if weights0.shape != (6,):
            raise ValueError("Expected eval_weights[6]")
    elif arm == "reflex":
        weights0 = weights0 * jnp.float32(reflex_scale)
    elif reflex_scale != 1.0:
        raise ValueError("Only a fixed reflex can be rescaled")
    if forced_modulator is not None:
        forced_modulator = jnp.asarray(forced_modulator, dtype=jnp.float32)
        if arm != "learn" or forced_modulator.shape != (noise_arr.shape[0],):
            raise ValueError("Only learn accepts an external modulator of shape [T]")
    watching = observer_holdout is not None
    if watching and (observer_holdout.shape != noise_arr.shape[:1] or observer_holdout.dtype != jnp.bool_):
        raise ValueError("Observer split must be a boolean vector of length T")
    return _run_policy(
        w0, weights0, noise_arr, arm, clip_lim=jnp.float32(WEIGHT_CLIP),
        cut_empty=cut_empty, forced_modulator=forced_modulator,
        observer_holdout=observer_holdout, log_grid=log_grid,
    )


def _run_policy(
    w0: p.World, weights0: Array, noise_arr: Array, arm: str, *,
    clip_lim: Array | None, cut_empty: bool = False,
    forced_modulator: Array | None = None, observer_holdout: Array | None = None,
    log_grid: bool = False, log_raw_weights: bool = False, progress_mask: Array | None = None,
) -> dict[str, Array]:
    """Use one physical and policy update for legacy and gain experiments."""
    watching = observer_holdout is not None
    connecting = progress_mask is not None
    if connecting and (not watching or arm != "learn" or forced_modulator is not None):
        raise ValueError("Progress requires a learning actor with an observer and no forced modulator")
    baseline0 = jnp.float32(0.0)
    trace0 = jnp.zeros((6,), dtype=jnp.float32)

    learns = arm in _LEARNING_ARMS
    decay = jnp.float32(0.0 if arm == "instant" else TRACE_DECAY)
    zero = jnp.float32(0.0)

    def step_fn(
        carry: tuple[p.World, Array, Array, Array, Array | None, return_score.Held | None],
        inputs: tuple[Array, Array | None, Array | None],
    ) -> tuple[tuple[p.World, Array, Array, Array, Array | None], dict[str, Array]]:
        noise_t, supplied, holdout = inputs
        w, weights, baseline, trace, model, held = carry
        alive_before = w.alive[0]

        food3, wall3 = p.observe(w)
        old_body = w.body[0]
        old_reserve = w.reserve[0]

        x_feat = _policy_features(food3, wall3, old_body, old_reserve, arm)
        # Diagnostic readout intervention. Keep X and stored weights intact for updates.
        logits = x_feat @ _readout(weights, food3[1, 1], cut_empty)
        probs = jax.nn.softmax(logits)
        act_live = jnp.argmax(logits + noise_t).astype(jnp.int32)

        here_food = food3[1, 1]
        adj_food = jnp.array(
            [food3[0, 1], food3[1, 2], food3[2, 1], food3[1, 0]],
            dtype=jnp.float32,
        )
        seen_here_live = here_food > zero
        seen_adj_live = jnp.any(adj_food > zero)
        accessible_live = seen_here_live | seen_adj_live
        adj_food_5 = jnp.concatenate([adj_food, jnp.array([zero], dtype=jnp.float32)])
        aligned_live = jnp.where(
            seen_here_live, act_live == p.EAT, adj_food_5[act_live] > zero
        )

        if watching:
            obs = observer.observation(food3, wall3, old_body, old_reserve)
            u, prediction = observer.predict(model, obs, act_live)
        w_step, eaten_live, spent_live = p.step(w, act_live, brain_cost=BRAIN_COST)
        if watching:
            target = observer.observation(*p.observe(w_step), w_step.body[0], w_step.reserve[0])
            before = model
            model = observer.update(model, act_live, u, prediction, target, alive_before & ~holdout)
        reward_live = _drive(old_body) - _drive(w_step.body[0])
        combined = reward_live
        if connecting:
            held, scores = return_score.score(
                held, before, model, obs, act_live, target, prediction, alive_before, holdout, progress_mask)
            combined = reward_live + scores["delivered"]
        own_mod = combined - baseline
        baseline_live = baseline + jnp.float32(BASELINE_LR) * own_mod
        # The diagnostic intervention replaces only the third factor, never physiology.
        mod_live = own_mod if supplied is None else supplied

        onehot_a = jax.nn.one_hot(act_live, 5, dtype=jnp.float32)
        trace_live = decay * trace + x_feat.T @ (onehot_a - probs)

        if learns:
            delta_live = jnp.float32(WEIGHT_LR) * mod_live * trace_live
            raw_weights_live = weights + delta_live
            weights_live = (raw_weights_live if clip_lim is None else
                            jnp.clip(raw_weights_live, -clip_lim, clip_lim))
        else:
            delta_live = jnp.zeros((6,), dtype=jnp.float32)
            raw_weights_live = weights
            weights_live = weights

        # A fixed reflex may legitimately exceed the learning clip limit.
        clipped_live = jnp.count_nonzero(weights_live != raw_weights_live).astype(jnp.int32)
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
        probe_val = probe(next_weights, arm, cut_empty=cut_empty)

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
        if log_raw_weights:
            out["raw_weights"] = jnp.where(alive_before, raw_weights_live, weights)
        if log_grid:
            out["grid"] = w_step.food
        if watching:
            out.update(obs=obs, target=target, prediction=prediction, model=model)
        if connecting:
            out.update(scores, combined=jnp.where(alive_before, combined, zero))
            out["finite"] &= (jnp.isfinite(held.loss) & jnp.isfinite(scores["exchange"])
                              & jnp.all(jnp.isfinite(scores["components"])) & jnp.all(jnp.isfinite(model)))
        return (w_step, next_weights, next_baseline, next_trace, model, held), out

    carry = (w0, weights0, baseline0, trace0, observer.initial() if watching else None,
             return_score.empty(noise_arr.shape[0]) if connecting else None)
    _, history = jax.lax.scan(step_fn, carry, (noise_arr, forced_modulator, observer_holdout))
    return history


def return_arms(food: Array, noise: Array, split: Array) -> dict[str, Array]:
    """Exp 27 only. One world, four conditions sharing a tape. No seed generation."""
    food = jnp.asarray(food, jnp.float32)
    noise = jnp.asarray(noise, jnp.float32)
    split = jnp.asarray(split)
    if food.shape != (16, 16) or noise.ndim != 2 or noise.shape[1] != 5:
        raise ValueError("Expected food[16,16] and noise[T,5]")
    if split.shape != noise.shape[:1] or split.dtype != jnp.bool_ or not 1 <= noise.shape[0] <= 96:
        raise ValueError("Expected one boolean per step, 1 to 96 steps")
    world = p.initial(food, jnp.array([8, 8], dtype=jnp.int32))

    def one(mask):
        return _run_policy(world, initial_weights("learn"), noise, "learn",
                           clip_lim=jnp.float32(WEIGHT_CLIP), observer_holdout=split, progress_mask=mask)

    # Keep the same within-world reduction order as the passive observer.
    return jax.lax.map(one, jnp.asarray(return_score.MASKS, jnp.float32))


def _is_bool_like(value: object) -> bool:
    if isinstance(value, bool):
        return True
    dtype = getattr(value, "dtype", None)
    return getattr(dtype, "kind", None) == "b"


def rollout_gain(
    food: Array,
    noise: Array,
    *,
    gain: float,
    learn: bool,
    weight_clip: float | None = GAIN_WEIGHT_CLIP,
    log_raw_weights: bool = True,
) -> dict[str, Array]:
    """Explicit experiment-11 rollout with scaled initial weights and configurable learning clip."""
    if _is_bool_like(gain):
        raise ValueError("gain must be a finite positive real number")
    try:
        gain_val = float(gain)
    except (TypeError, ValueError) as exc:
        raise ValueError("gain must be a finite positive real number") from exc
    if not math.isfinite(gain_val) or gain_val <= 0.0:
        raise ValueError(f"gain must be finite and positive, got {gain!r}")

    if not _is_bool_like(learn):
        raise ValueError(f"learn must be a boolean, got {learn!r}")
    learns = bool(learn)

    if not _is_bool_like(log_raw_weights):
        raise ValueError(f"log_raw_weights must be a boolean, got {log_raw_weights!r}")
    keep_raw = bool(log_raw_weights)

    if weight_clip is None:
        clip_lim = None
    else:
        if _is_bool_like(weight_clip):
            raise ValueError("weight_clip must be None or a finite positive real number")
        try:
            clip_val = float(weight_clip)
        except (TypeError, ValueError) as exc:
            raise ValueError("weight_clip must be None or a finite positive real number") from exc
        if not math.isfinite(clip_val) or clip_val <= 0.0:
            raise ValueError(f"weight_clip must be finite and positive, got {weight_clip!r}")
        clip_lim = jnp.float32(clip_val)

    food_arr = jnp.asarray(food, dtype=jnp.float32)
    noise_arr = jnp.asarray(noise, dtype=jnp.float32)
    if food_arr.shape != (16, 16) or noise_arr.ndim != 2 or noise_arr.shape[1] != 5:
        raise ValueError("Expected food[16,16] and noise[T,5]")

    arm = "learn" if learns else "reflex"
    w0 = p.initial(food_arr, jnp.array([8, 8], dtype=jnp.int32))
    base_weights = initial_weights(arm)
    weights0 = base_weights if gain_val == 1.0 else base_weights * jnp.float32(gain_val)
    return _run_policy(
        w0, weights0, noise_arr, arm, clip_lim=clip_lim, log_raw_weights=keep_raw,
    )
