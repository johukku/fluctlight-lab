#!/usr/bin/env python3
"""Stage 0-1 / Experiment 1: pymdp (JAX) T-Maze Active Inference.

Demonstrates:
1. Cue-seeking under zero external reward (C_reward = 0). In the archived run,
   it reached 94% in trials 1-5 and averaged 58.25% across all 40 trials.
2. Online likelihood learning (learn_A=True) + belief adaptation across 40 trials with
   a rule reversal at Trial 21 (Reward Left -> Reward Right), exhibiting a sharp VFE
   spike at Trial 21 and spontaneous belief/reward re-adaptation within 3-5 trials.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") != "false":
    print(
        "[ERROR] XLA_PYTHON_CLIENT_PREALLOCATE must be 'false'. "
        "Run via ~/research/fluctlight-lab/scripts/run_jax.sh",
        file=sys.stderr,
    )
    sys.exit(1)

import equinox as eqx
import jax
import jax.numpy as jnp

# Enforce strict IEEE FP32 (TF32 explicitly disabled)
jax.config.update("jax_enable_x64", False)
jax.config.update("jax_default_matmul_precision", "highest")

from functools import partial
import jax.tree_util as jtu
from pymdp import control as pymdp_control  # noqa: E402
from pymdp.agent import Agent  # noqa: E402

EPS = 1e-16
LOC_CENTER, LOC_LEFT, LOC_RIGHT, LOC_CUE = 0, 1, 2, 3
OBS_NEUTRAL, OBS_REWARD, OBS_PUNISH = 0, 1, 2
CUE_NONE, CUE_LEFT, CUE_RIGHT = 0, 1, 2
CTX_LEFT, CTX_RIGHT = 0, 1


def normalize_prob(arr: jax.Array, axis: int = 1, eps: float = EPS) -> jax.Array:
    """Add eps=1e-16 and normalize along `axis` in strict float32, asserting simplex validity."""
    arr = jnp.asarray(arr, dtype=jnp.float32)
    arr_eps = arr + jnp.asarray(eps, dtype=jnp.float32)
    denom = jnp.sum(arr_eps, axis=axis, keepdims=True)
    out = (arr_eps / denom).astype(jnp.float32)
    assert out.dtype == jnp.float32, f"Expected float32, got {out.dtype}"
    assert bool(jnp.all(jnp.isfinite(out))), "Non-finite values in probability tensor"
    assert bool(jnp.all(out > 0.0)), "Non-positive probability after eps addition"
    col_sums = jnp.sum(out, axis=axis)
    assert bool(jnp.allclose(col_sums, 1.0, atol=1e-6, rtol=0.0)), (
        f"Probability normalization failed: min={float(jnp.min(col_sums))}, "
        f"max={float(jnp.max(col_sums))}"
    )
    return out


def build_generative_model(
    zero_reward: bool = False,
    p_reward_init: float = 0.80,
    p_cue: float = 0.99,
    kappa_loc: float = 200.0,
    kappa_rew: float = 10.0,
    kappa_cue: float = 200.0,
) -> tuple[list[jax.Array], list[jax.Array], list[jax.Array], list[jax.Array], list[jax.Array]]:
    """Build batched (batch_size=1) T-Maze A, B, C, D, pA in strict float32."""
    a0 = np.zeros((4, 4, 2), dtype=np.float32)
    for loc in range(4):
        a0[loc, loc, :] = 1.0

    a1 = np.zeros((3, 4, 2), dtype=np.float32)
    a1[OBS_NEUTRAL, LOC_CENTER, :] = 1.0
    a1[OBS_NEUTRAL, LOC_CUE, :] = 1.0
    a1[OBS_REWARD, LOC_LEFT, CTX_LEFT] = p_reward_init
    a1[OBS_PUNISH, LOC_LEFT, CTX_LEFT] = 1.0 - p_reward_init
    a1[OBS_REWARD, LOC_LEFT, CTX_RIGHT] = 1.0 - p_reward_init
    a1[OBS_PUNISH, LOC_LEFT, CTX_RIGHT] = p_reward_init
    a1[OBS_REWARD, LOC_RIGHT, CTX_LEFT] = 1.0 - p_reward_init
    a1[OBS_PUNISH, LOC_RIGHT, CTX_LEFT] = p_reward_init
    a1[OBS_REWARD, LOC_RIGHT, CTX_RIGHT] = p_reward_init
    a1[OBS_PUNISH, LOC_RIGHT, CTX_RIGHT] = 1.0 - p_reward_init

    a2 = np.zeros((3, 4, 2), dtype=np.float32)
    a2[CUE_NONE, [LOC_CENTER, LOC_LEFT, LOC_RIGHT], :] = 1.0
    a2[CUE_LEFT, LOC_CUE, CTX_LEFT] = p_cue
    a2[CUE_RIGHT, LOC_CUE, CTX_LEFT] = 1.0 - p_cue
    a2[CUE_LEFT, LOC_CUE, CTX_RIGHT] = 1.0 - p_cue
    a2[CUE_RIGHT, LOC_CUE, CTX_RIGHT] = p_cue

    A = [
        normalize_prob(jnp.asarray(a0, dtype=jnp.float32)[None, ...], axis=1),
        normalize_prob(jnp.asarray(a1, dtype=jnp.float32)[None, ...], axis=1),
        normalize_prob(jnp.asarray(a2, dtype=jnp.float32)[None, ...], axis=1),
    ]

    pA = [
        (A[0] * jnp.asarray(kappa_loc, dtype=jnp.float32)).astype(jnp.float32),
        (A[1] * jnp.asarray(kappa_rew, dtype=jnp.float32)).astype(jnp.float32),
        (A[2] * jnp.asarray(kappa_cue, dtype=jnp.float32)).astype(jnp.float32),
    ]

    b0 = np.zeros((4, 4, 4), dtype=np.float32)
    for s_prev in (LOC_CENTER, LOC_CUE):
        for act in range(4):
            b0[act, s_prev, act] = 1.0
    for s_abs in (LOC_LEFT, LOC_RIGHT):
        for act in range(4):
            b0[s_abs, s_abs, act] = 1.0

    b1 = np.eye(2, dtype=np.float32)[..., None]

    B = [
        normalize_prob(jnp.asarray(b0, dtype=jnp.float32)[None, ...], axis=1),
        normalize_prob(jnp.asarray(b1, dtype=jnp.float32)[None, ...], axis=1),
    ]

    c_rew = np.array([0.0, 0.0, 0.0], dtype=np.float32) if zero_reward else np.array([0.0, 2.0, -3.0], dtype=np.float32)
    C = [
        jnp.zeros((1, 4), dtype=jnp.float32),
        jnp.asarray(c_rew, dtype=jnp.float32)[None, :],
        jnp.zeros((1, 3), dtype=jnp.float32),
    ]

    D = [
        normalize_prob(jnp.array([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float32), axis=1),
        normalize_prob(jnp.array([[0.5, 0.5]], dtype=jnp.float32), axis=1),
    ]

    return A, B, C, D, pA


def env_step(loc: int, action: int, true_ctx: int) -> tuple[int, tuple[int, int, int]]:
    """Deterministic true generative process for the T-Maze."""
    next_loc = loc if loc in (LOC_LEFT, LOC_RIGHT) else int(action)
    obs_loc = next_loc
    if next_loc == LOC_LEFT:
        obs_rew = OBS_REWARD if true_ctx == CTX_LEFT else OBS_PUNISH
    elif next_loc == LOC_RIGHT:
        obs_rew = OBS_REWARD if true_ctx == CTX_RIGHT else OBS_PUNISH
    else:
        obs_rew = OBS_NEUTRAL

    if next_loc == LOC_CUE:
        obs_cue = CUE_LEFT if true_ctx == CTX_LEFT else CUE_RIGHT
    else:
        obs_cue = CUE_NONE

    return next_loc, (obs_loc, obs_rew, obs_cue)


@eqx.filter_jit
def _jit_infer_states(agent: Agent, obs_jax: list[jax.Array], prior: list[jax.Array]):
    return agent.infer_states(obs_jax, prior, return_info=True)


@eqx.filter_jit
def _jit_sample_action(agent: Agent, q_pi: jax.Array, rng_key: jax.Array):
    return agent.sample_action(q_pi, rng_key=rng_key)


@eqx.filter_jit
def _jit_update_prior(agent: Agent, act: jax.Array, qs: list[jax.Array]):
    return agent.update_empirical_prior(act, qs)


@eqx.filter_jit
def _jit_infer_params(agent: Agent, qs_seq: list[jax.Array], obs_seq: list[jax.Array], lr_pA: float):
    return agent.infer_parameters(qs_seq, obs_seq, actions=None, lr_pA=lr_pA)


@eqx.filter_jit
def _eval_efe_components(agent: Agent, qs: list[jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    q_pi, neg_efe = agent.infer_policies(qs)
    latest_belief = jtu.tree_map(lambda x: x[:, -1], qs)
    fn_prag = partial(
        pymdp_control.update_posterior_policies_inductive,
        agent.policies.policy_arr,
        A_dependencies=agent.A_dependencies,
        B_dependencies=agent.B_dependencies,
        use_utility=True,
        use_states_info_gain=False,
        use_param_info_gain=False,
        use_inductive=False,
    )
    fn_epi = partial(
        pymdp_control.update_posterior_policies_inductive,
        agent.policies.policy_arr,
        A_dependencies=agent.A_dependencies,
        B_dependencies=agent.B_dependencies,
        use_utility=False,
        use_states_info_gain=True,
        use_param_info_gain=False,
        use_inductive=False,
    )
    _, neg_efe_prag = jax.vmap(fn_prag)(
        latest_belief, agent.A, agent.B, agent.C, agent.E, agent.pA, agent.pB,
        I=agent.I, gamma=agent.gamma, inductive_epsilon=agent.inductive_epsilon,
    )
    _, neg_efe_epi = jax.vmap(fn_epi)(
        latest_belief, agent.A, agent.B, agent.C, agent.E, agent.pA, agent.pB,
        I=agent.I, gamma=agent.gamma, inductive_epsilon=agent.inductive_epsilon,
    )
    return q_pi, neg_efe, neg_efe_prag, neg_efe_epi


def decompose_efe(agent: Agent, qs: list[jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return (q_pi, neg_efe, neg_efe_prag, neg_efe_epi) and assert exact additivity."""
    q_pi, neg_efe, neg_efe_prag, neg_efe_epi = _eval_efe_components(agent, qs)
    assert bool(jnp.all(jnp.isfinite(neg_efe))), "Non-finite neg_efe"
    assert bool(jnp.allclose(neg_efe, neg_efe_prag + neg_efe_epi, atol=1e-5, rtol=1e-4)), (
        f"EFE decomposition mismatch: max_err={float(jnp.max(jnp.abs(neg_efe - (neg_efe_prag + neg_efe_epi))))}"
    )
    return q_pi, neg_efe, neg_efe_prag, neg_efe_epi

def run_single_seed(
    seed: int,
    num_trials: int,
    reversal_trial: int,
    zero_reward: bool,
    gamma: float = 4.0,
    alpha: float = 2.0,
    lr_pA: float = 0.5,
    lambda_pA: float = 0.05,
    eta_D: float = 0.35,
    omega: float = 0.05,
    learn_a: bool = True,
    condition: str = "",
) -> list[dict[str, Any]]:
    """Run one seed for `num_trials` trials, returning per-trial metrics.

    Two across-trial memories can carry the reversal:
    - the context prior D (updated with rate `eta_D`; eta_D=0 resets it to [0.5, 0.5] every trial)
    - the reward likelihood A[1] (Dirichlet learning when `learn_a`)
    Turning each off isolates which one drives habit formation and reversal recovery.
    """
    A, B, C, D, pA0 = build_generative_model(zero_reward=zero_reward)
    agent = Agent(
        A=A,
        B=B,
        C=C,
        D=D,
        pA=pA0,
        control_fac_idx=[0],
        policy_len=2,
        gamma=jnp.asarray(gamma, dtype=jnp.float32),
        alpha=jnp.asarray(alpha, dtype=jnp.float32),
        use_utility=True,
        use_states_info_gain=True,
        use_param_info_gain=False,
        learn_A=True,
        action_selection="stochastic",
        batch_size=1,
    )

    key = jax.random.PRNGKey(seed)
    d_ctx = D[1]
    d_loc_init = D[0]
    u_unif = jnp.array([[0.5, 0.5]], dtype=jnp.float32)

    records: list[dict[str, Any]] = []
    for trial in range(1, num_trials + 1):
        true_ctx = CTX_LEFT if trial < reversal_trial else CTX_RIGHT
        loc = LOC_CENTER
        obs_tuple = (LOC_CENTER, OBS_NEUTRAL, CUE_NONE)

        prior = [d_loc_init, d_ctx]
        prior_true_ctx = float(d_ctx[0, true_ctx])
        qs_list_0: list[jax.Array] = []
        qs_list_1: list[jax.Array] = []
        obs_hist: list[list[jax.Array]] = [[], [], []]
        vfe_steps: list[float] = []
        visited_cue = 0
        got_reward = 0
        got_punish = 0
        epistemic_step0 = 0.0
        pragmatic_step0 = 0.0
        first_action = -1

        for step in range(3):
            obs_jax = [jnp.array([[obs_tuple[m]]], dtype=jnp.int32) for m in range(3)]
            qs, info = _jit_infer_states(agent, obs_jax, prior)
            vfe_val = float(info["vfe"][0].block_until_ready())
            assert np.isfinite(vfe_val), f"Non-finite VFE at seed={seed}, trial={trial}, step={step}"
            assert bool(jnp.all(jnp.isfinite(qs[0]))) and bool(jnp.all(jnp.isfinite(qs[1]))), "Non-finite qs"
            vfe_steps.append(vfe_val)

            qs_list_0.append(qs[0])
            qs_list_1.append(qs[1])
            for m in range(3):
                obs_hist[m].append(obs_jax[m])

            if step < 2:
                q_pi, _, neg_efe_prag, neg_efe_epi = decompose_efe(agent, qs)
                if step == 0:
                    epistemic_step0 = float(jnp.sum(q_pi * neg_efe_epi))
                    pragmatic_step0 = float(jnp.sum(q_pi * neg_efe_prag))

                key, subkey = jax.random.split(key)
                act = _jit_sample_action(agent, q_pi, jax.random.split(subkey, 1))
                act_loc = int(act[0, 0])
                if step == 0:
                    first_action = act_loc
                    if act_loc == LOC_CUE:
                        visited_cue = 1

                prior = _jit_update_prior(agent, act, qs)
                loc, obs_tuple = env_step(loc, act_loc, true_ctx)
                if obs_tuple[1] == OBS_REWARD:
                    got_reward = 1
                elif obs_tuple[1] == OBS_PUNISH:
                    got_punish = 1

        if learn_a:
            qs_seq = [jnp.concatenate(qs_list_0, axis=1), jnp.concatenate(qs_list_1, axis=1)]
            obs_seq = [jnp.concatenate(obs_hist[m], axis=1) for m in range(3)]
            agent_updated = _jit_infer_params(agent, qs_seq, obs_seq, lr_pA)

            new_pA = [
                ((1.0 - lambda_pA) * agent_updated.pA[m] + lambda_pA * pA0[m]).astype(jnp.float32)
                for m in range(3)
            ]
            new_A = [normalize_prob(new_pA[m], axis=1) for m in range(3)]
            for m in range(3):
                assert bool(jnp.all(jnp.isfinite(new_pA[m]))), f"Non-finite pA[{m}]"
            agent = eqx.tree_at(lambda a: (a.pA, a.A), agent_updated, (new_pA, new_A))
        else:
            new_A = list(agent.A)

        # How much the learned reward likelihood still depends on the context (0.6 at init with
        # p_reward_init=0.8). If it collapses toward 0, the agent has learned a context-free habit
        # ("this arm pays") and no longer needs the cue.
        a1 = new_A[1][0]
        a_ctx_contrast = 0.5 * (
            float(a1[OBS_REWARD, LOC_LEFT, CTX_LEFT] - a1[OBS_REWARD, LOC_LEFT, CTX_RIGHT])
            + float(a1[OBS_REWARD, LOC_RIGHT, CTX_RIGHT] - a1[OBS_REWARD, LOC_RIGHT, CTX_LEFT])
        )

        q_ctx_end = qs_list_1[-1][0, -1]
        belief_true_ctx = float(q_ctx_end[true_ctx])

        d_ctx_next = (1.0 - eta_D) * d_ctx + eta_D * ((1.0 - omega) * q_ctx_end[None, :] + omega * u_unif)
        d_ctx = normalize_prob(d_ctx_next, axis=1)

        records.append(
            {
                "condition": condition,
                "seed": seed,
                "trial": trial,
                "true_ctx": true_ctx,
                "first_action": first_action,
                "cue_visit": visited_cue,
                "reward": got_reward,
                "punish": got_punish,
                "vfe_mean": float(np.mean(vfe_steps)),
                "vfe_max": float(np.max(vfe_steps)),
                "belief_true_ctx": belief_true_ctx,
                "prior_true_ctx": prior_true_ctx,
                "a_ctx_contrast": a_ctx_contrast,
                "epistemic_val": epistemic_step0,
                "pragmatic_val": pragmatic_step0,
                "p_rew_learned": float(new_A[1][0, OBS_REWARD, LOC_LEFT, CTX_LEFT]),
            }
        )

    return records


def query_nvidia_smi_used_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def get_jax_vram_mb() -> dict[str, float]:
    stats = jax.devices()[0].memory_stats() or {}
    return {
        "bytes_in_use_mb": stats.get("bytes_in_use", 0) / (1024**2),
        "peak_bytes_in_use_mb": stats.get("peak_bytes_in_use", 0) / (1024**2),
        "pool_bytes_mb": stats.get("pool_bytes", 0) / (1024**2),
    }


def get_git_commit(repo_root: Path) -> str:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--", ".", ":(exclude)runs"],  # run outputs/registry are not code
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "uncommitted"


def summarize_condition(rows: list[dict[str, Any]], num_trials: int, reversal_trial: int) -> dict[str, Any]:
    seeds = sorted({r["seed"] for r in rows})
    n_seeds = len(seeds)
    seed_to_idx = {s: i for i, s in enumerate(seeds)}

    metrics = [
        "cue_visit", "reward", "vfe_mean", "vfe_max", "belief_true_ctx", "epistemic_val", "pragmatic_val",
        "prior_true_ctx", "a_ctx_contrast",
    ]
    mat = {m: np.zeros((n_seeds, num_trials), dtype=np.float64) for m in metrics}
    for r in rows:
        si = seed_to_idx[r["seed"]]
        ti = r["trial"] - 1
        for m in metrics:
            mat[m][si, ti] = r[m]

    mean = {m: mat[m].mean(axis=0) for m in metrics}
    sd = {m: mat[m].std(axis=0, ddof=1 if n_seeds > 1 else 0) for m in metrics}
    ci95 = {m: 1.96 * sd[m] / np.sqrt(max(n_seeds, 1)) for m in metrics}

    init_cue_t1 = float(mean["cue_visit"][0])
    init_cue_t1_5_per_seed = mat["cue_visit"][:, : min(5, num_trials)].mean(axis=1)
    init_cue_t1_5_mean = float(init_cue_t1_5_per_seed.mean())
    init_cue_t1_5_sd = float(init_cue_t1_5_per_seed.std(ddof=1 if n_seeds > 1 else 0))

    rev_idx = reversal_trial - 1
    if num_trials >= reversal_trial and rev_idx >= 5:
        vfe_base_mean = float(mat["vfe_max"][:, rev_idx - 5 : rev_idx].mean())
        vfe_base_sd = float(mat["vfe_max"][:, rev_idx - 5 : rev_idx].mean(axis=1).std(ddof=1 if n_seeds > 1 else 0))
        vfe_rev_mean = float(mat["vfe_max"][:, rev_idx].mean())
        vfe_rev_sd = float(mat["vfe_max"][:, rev_idx].std(ddof=1 if n_seeds > 1 else 0))
        dvfe_spike = vfe_rev_mean - vfe_base_mean

        belief_rec_trials = None
        reward_rec_trials = None
        prior_rec_trials = None
        for offset in range(0, num_trials - rev_idx):
            t_idx = rev_idx + offset
            if belief_rec_trials is None and mean["belief_true_ctx"][t_idx] >= 0.80:
                belief_rec_trials = offset + 1
            if reward_rec_trials is None and mean["reward"][t_idx] >= 0.80:
                reward_rec_trials = offset + 1
            if prior_rec_trials is None and mean["prior_true_ctx"][t_idx] >= 0.80:
                prior_rec_trials = offset + 1
    else:
        vfe_base_mean = vfe_base_sd = vfe_rev_mean = vfe_rev_sd = dvfe_spike = float("nan")
        belief_rec_trials = reward_rec_trials = prior_rec_trials = None

    def window_mean(key: str, start_trial: int, end_trial: int) -> float:
        lo, hi = max(start_trial - 1, 0), min(end_trial, num_trials)
        return float(mat[key][:, lo:hi].mean()) if hi > lo else float("nan")

    return {
        "n_seeds": n_seeds,
        "mean": mean,
        "sd": sd,
        "ci95": ci95,
        "init_cue_t1": init_cue_t1,
        "init_cue_t1_5_mean": init_cue_t1_5_mean,
        "init_cue_t1_5_sd": init_cue_t1_5_sd,
        "vfe_base_mean": vfe_base_mean,
        "vfe_base_sd": vfe_base_sd,
        "vfe_rev_mean": vfe_rev_mean,
        "vfe_rev_sd": vfe_rev_sd,
        "dvfe_spike": dvfe_spike,
        "belief_recovery_trials": belief_rec_trials,
        "reward_recovery_trials": reward_rec_trials,
        "prior_recovery_trials": prior_rec_trials,
        "cue_t1_5": window_mean("cue_visit", 1, 5),
        "cue_pre_rev5": window_mean("cue_visit", reversal_trial - 5, reversal_trial - 1),
        "reward_pre_rev5": window_mean("reward", reversal_trial - 5, reversal_trial - 1),
        "reward_post_rev5": window_mean("reward", reversal_trial, reversal_trial + 4),
        "reward_all": float(mat["reward"].mean()),
        "a_contrast_pre_rev": float(mean["a_ctx_contrast"][rev_idx - 1]) if 0 < rev_idx <= num_trials else float("nan"),
        "a_contrast_end": float(mean["a_ctx_contrast"][-1]),
    }


def save_diagnostics_figure(
    std_sum: dict[str, Any],
    zero_sum: dict[str, Any],
    num_trials: int,
    reversal_trial: int,
    exp_id: str,
    git_commit: str,
    out_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
        }
    )
    trials = np.arange(1, num_trials + 1)
    c_blue = "#0072B2"
    c_orange = "#E69F00"
    c_green = "#009E73"
    c_purple = "#CC79A7"
    c_red = "#D55E00"

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.875), dpi=160)
    fig.subplots_adjust(wspace=0.26, hspace=0.36, top=0.88, bottom=0.11, left=0.08, right=0.97)
    fig.suptitle(
        f"T-Maze Active Inference Diagnostics - {exp_id} ({num_trials} Trials x {std_sum['n_seeds']} Seeds)",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.plot(trials, std_sum["mean"]["cue_visit"], color=c_blue, lw=1.8, label="Standard (C=[0, +2, -3])")
    ax.fill_between(
        trials,
        np.clip(std_sum["mean"]["cue_visit"] - std_sum["ci95"]["cue_visit"], 0, 1),
        np.clip(std_sum["mean"]["cue_visit"] + std_sum["ci95"]["cue_visit"], 0, 1),
        color=c_blue,
        alpha=0.18,
    )
    ax.plot(trials, zero_sum["mean"]["cue_visit"], color=c_orange, lw=1.8, ls="--", label="Zero-Reward (C=[0, 0, 0])")
    ax.fill_between(
        trials,
        np.clip(zero_sum["mean"]["cue_visit"] - zero_sum["ci95"]["cue_visit"], 0, 1),
        np.clip(zero_sum["mean"]["cue_visit"] + zero_sum["ci95"]["cue_visit"], 0, 1),
        color=c_orange,
        alpha=0.18,
    )
    ax.axvline(reversal_trial, color=c_red, ls="--", lw=1.2, alpha=0.85)
    ax.text(reversal_trial + 0.5, 0.96, f"Reversal (T={reversal_trial})", color=c_red, fontsize=8, va="top")
    ax.text(
        0.98,
        0.06,
        f"Init (T1-5): Std {std_sum['init_cue_t1_5_mean']*100:.1f}% | Zero {zero_sum['init_cue_t1_5_mean']*100:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9),
    )
    ax.set_title("A. Cue-Seeking Rate (Standard vs. Zero-Reward)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Cue Visit Rate")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(loc="center right", fontsize=7.8, frameon=True)

    ax = axes[0, 1]
    ax.plot(trials, std_sum["mean"]["vfe_max"], color=c_blue, lw=1.8, label="Standard Peak VFE")
    ax.fill_between(
        trials,
        std_sum["mean"]["vfe_max"] - std_sum["ci95"]["vfe_max"],
        std_sum["mean"]["vfe_max"] + std_sum["ci95"]["vfe_max"],
        color=c_blue,
        alpha=0.20,
    )
    ax.plot(trials, zero_sum["mean"]["vfe_max"], color=c_orange, lw=1.3, ls=":", alpha=0.85, label="Zero-Reward Peak VFE")
    ax.axvline(reversal_trial, color=c_red, ls="--", lw=1.2, alpha=0.85)
    rev_val = std_sum["vfe_rev_mean"]
    ax.scatter([reversal_trial], [rev_val], color=c_red, s=36, zorder=5)
    ax.annotate(
        f"Spike: {rev_val:.2f} nats\n(+{std_sum['dvfe_spike']:.2f} vs T16-20)",
        xy=(reversal_trial, rev_val),
        xytext=(reversal_trial + 4.0, rev_val * 0.85),
        arrowprops=dict(arrowstyle="->", color=c_red, lw=1.1),
        fontsize=8,
        color=c_red,
        fontweight="bold",
    )
    ax.set_title("B. Variational Free Energy (VFE) Spike", fontsize=10, fontweight="bold")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Peak VFE per Trial (nats)")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    ax = axes[1, 0]
    ax.plot(trials, std_sum["mean"]["reward"], color=c_green, lw=1.8, label="Reward Rate")
    ax.fill_between(
        trials,
        np.clip(std_sum["mean"]["reward"] - std_sum["ci95"]["reward"], 0, 1),
        np.clip(std_sum["mean"]["reward"] + std_sum["ci95"]["reward"], 0, 1),
        color=c_green,
        alpha=0.18,
    )
    ax.plot(trials, std_sum["mean"]["prior_true_ctx"], color=c_purple, lw=1.4, ls=":", label="Prior P(True Context) at trial start")
    ax.plot(trials, std_sum["mean"]["belief_true_ctx"], color=c_blue, lw=1.8, ls="--", label="P(True Context | o) at trial end")
    ax.fill_between(
        trials,
        np.clip(std_sum["mean"]["belief_true_ctx"] - std_sum["ci95"]["belief_true_ctx"], 0, 1),
        np.clip(std_sum["mean"]["belief_true_ctx"] + std_sum["ci95"]["belief_true_ctx"], 0, 1),
        color=c_blue,
        alpha=0.15,
    )
    ax.axhline(0.80, color="#666666", ls=":", lw=1.0, alpha=0.7)
    ax.axvline(reversal_trial, color=c_red, ls="--", lw=1.2, alpha=0.85)
    b_rec = std_sum["belief_recovery_trials"]
    r_rec = std_sum["reward_recovery_trials"]
    if r_rec is not None:
        ax.axvspan(reversal_trial, reversal_trial + r_rec - 1, color=c_red, alpha=0.08)
    ax.text(
        0.98,
        0.06,
        f"Recovery (>=0.80): Belief {b_rec} tr | Reward {r_rec} tr",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9),
    )
    ax.set_title("C. Reward Rate & Context Belief Re-Adaptation", fontsize=10, fontweight="bold")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Rate / Posterior Probability")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True)

    ax = axes[1, 1]
    ax.plot(trials, std_sum["mean"]["epistemic_val"], color=c_purple, lw=1.8, label="Epistemic Value (Info Gain)")
    ax.fill_between(
        trials,
        std_sum["mean"]["epistemic_val"] - std_sum["ci95"]["epistemic_val"],
        std_sum["mean"]["epistemic_val"] + std_sum["ci95"]["epistemic_val"],
        color=c_purple,
        alpha=0.18,
    )
    ax.plot(trials, std_sum["mean"]["pragmatic_val"], color=c_green, lw=1.8, label="Pragmatic Value (Utility)")
    ax.fill_between(
        trials,
        std_sum["mean"]["pragmatic_val"] - std_sum["ci95"]["pragmatic_val"],
        std_sum["mean"]["pragmatic_val"] + std_sum["ci95"]["pragmatic_val"],
        color=c_green,
        alpha=0.18,
    )
    ax.axhline(0.0, color="#666666", ls=":", lw=1.0, alpha=0.7)
    ax.axvline(reversal_trial, color=c_red, ls="--", lw=1.2, alpha=0.85)
    ax.set_title("D. EFE Decomposition (Higher = Preferred)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Expected Value at Step 0 (nats)")
    ax.legend(loc="best", fontsize=7.8, frameon=True)

    fig.text(
        0.97,
        0.02,
        f"Shaded: Mean +/- 95% CI (n={std_sum['n_seeds']} seeds) | commit:{git_commit} | dtype:float32 | tf32_disabled:true",
        ha="right",
        fontsize=7.5,
        color="#555555",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


ABLATION_STYLES = {
    "full": ("#0072B2", "-", "Full (learn A + carry D)"),
    "no_learn_A": ("#009E73", "--", "No A learning (carry D only)"),
    "no_carry_D": ("#E69F00", "-.", "No D carry-over (learn A only)"),
    "neither": ("#999999", ":", "Neither"),
}


def save_ablation_figure(
    sums: dict[str, dict[str, Any]],
    num_trials: int,
    reversal_trial: int,
    exp_id: str,
    git_commit: str,
    out_path: Path,
) -> None:
    """Which across-trial memory (A learning / D carry-over) drives habit and reversal recovery."""
    trials = np.arange(1, num_trials + 1)
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.875), dpi=160)
    fig.subplots_adjust(wspace=0.26, hspace=0.36, top=0.88, bottom=0.11, left=0.08, right=0.97)
    n_seeds = next(iter(sums.values()))["n_seeds"]
    fig.suptitle(f"T-Maze Recovery-Pathway Ablation - {exp_id} (Standard C, n={n_seeds} seeds)", fontsize=12, fontweight="bold")
    panels = [
        (axes[0, 0], "cue_visit", "A. Cue-Seeking Rate", "Cue visit rate", (-0.05, 1.08)),
        (axes[0, 1], "reward", "B. Reward Rate", "Reward rate", (-0.05, 1.08)),
        (axes[1, 0], "prior_true_ctx", "C. Prior P(True Context) at Trial Start", "Probability", (-0.05, 1.08)),
        (axes[1, 1], "a_ctx_contrast", "D. Context-Dependence of Learned A[reward]", "Contrast (0.6 = init, 0 = habit)", None),
    ]
    for ax, key, title, ylabel, ylim in panels:
        for cond, (color, ls, label) in ABLATION_STYLES.items():
            if cond not in sums:
                continue
            mu = sums[cond]["mean"][key]
            ci = sums[cond]["ci95"][key]
            ax.plot(trials, mu, color=color, ls=ls, lw=1.7, label=label)
            ax.fill_between(trials, mu - ci, mu + ci, color=color, alpha=0.12)
        ax.axvline(reversal_trial, color="#D55E00", ls="--", lw=1.2, alpha=0.85)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Trial")
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
    axes[0, 1].legend(loc="lower left", fontsize=7.5, frameon=True)
    fig.text(
        0.97, 0.02,
        f"Shaded: Mean +/- 95% CI | commit:{git_commit} | dtype:float32 | tf32_disabled:true",
        ha="right", fontsize=7.5, color="#555555",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Experiment 1: pymdp (JAX) T-Maze Active Inference")
    parser.add_argument("--dry-run", action="store_true", help="Run minimal check with 0 bytes written to disk.")
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--num-trials", type=int, default=40)
    parser.add_argument("--reversal-trial", type=int, default=21)
    parser.add_argument("--exp-id", type=str, default=None)
    parser.add_argument("--no-ablation", action="store_true", help="Skip the A-learning / D-carry-over ablation.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    assert jax.devices()[0].platform == "gpu", f"Expected GPU, got {jax.devices()[0].platform}"
    git_commit = get_git_commit(repo_root)

    A, B, C, D, pA = build_generative_model(zero_reward=False)
    print("=== Generative Model Shapes & Dtypes (strict FP32 / highest) ===")
    print("A:", [(tuple(a.shape), str(a.dtype)) for a in A])
    print("B:", [(tuple(b.shape), str(b.dtype)) for b in B])
    print("C:", [(tuple(c.shape), str(c.dtype)) for c in C])
    print("D:", [(tuple(d.shape), str(d.dtype)) for d in D])
    print("pA:", [(tuple(p.shape), str(p.dtype)) for p in pA])

    if args.dry_run:
        t0 = time.perf_counter()
        _ = run_single_seed(seed=0, num_trials=2, reversal_trial=2, zero_reward=False)
        t_warmup = time.perf_counter() - t0

        t1 = time.perf_counter()
        _ = run_single_seed(seed=1, num_trials=2, reversal_trial=2, zero_reward=True)
        t_steady = time.perf_counter() - t1
        abl = run_single_seed(seed=2, num_trials=2, reversal_trial=2, zero_reward=False, learn_a=False, eta_D=0.0)
        assert abs(abl[-1]["a_ctx_contrast"] - abl[0]["a_ctx_contrast"]) < 1e-6, "A changed with learn_a=False"
        assert abs(abl[-1]["prior_true_ctx"] - 0.5) < 1e-4, "D carried over with eta_D=0"
        print(f"[DRY-RUN] ablation path OK (a_ctx_contrast={abl[0]['a_ctx_contrast']:.4f}, prior={abl[-1]['prior_true_ctx']:.4f})")

        vram = get_jax_vram_mb()
        smi = query_nvidia_smi_used_mb()
        print(f"[DRY-RUN PASS] warmup_2trials={t_warmup:.3f}s | steady_2trials={t_steady:.3f}s")
        print(
            f"VRAM: jax_peak={vram['peak_bytes_in_use_mb']:.2f} MB, "
            f"jax_pool={vram['pool_bytes_mb']:.2f} MB, nvidia_smi_used={smi} MB"
        )
        print("[DRY-RUN] Persistent disk writes: 0 bytes.")
        return 0

    exp_id = args.exp_id or f"exp01_tmaze_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = repo_root / "runs" / exp_id
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / f"tmaze_diagnostics_{exp_id}.png"

    t_total_start = time.perf_counter()
    t_warm_start = time.perf_counter()
    std_seed0 = run_single_seed(0, args.num_trials, args.reversal_trial, zero_reward=False, condition="full")
    t_seed0 = time.perf_counter() - t_warm_start

    t_steady_start = time.perf_counter()
    std_rows: list[dict[str, Any]] = list(std_seed0)
    for s in range(1, args.num_seeds):
        std_rows.extend(run_single_seed(s, args.num_trials, args.reversal_trial, zero_reward=False, condition="full"))

    zero_rows: list[dict[str, Any]] = []
    for s in range(args.num_seeds):
        zero_rows.extend(run_single_seed(s, args.num_trials, args.reversal_trial, zero_reward=True, condition="zero_reward"))

    ablation_cfg = {
        "no_learn_A": {"learn_a": False},
        "no_carry_D": {"eta_D": 0.0},
        "neither": {"learn_a": False, "eta_D": 0.0},
    }
    abl_rows: dict[str, list[dict[str, Any]]] = {"full": std_rows}
    if not args.no_ablation:
        for cond, kw in ablation_cfg.items():
            rows_c: list[dict[str, Any]] = []
            for s in range(args.num_seeds):
                rows_c.extend(
                    run_single_seed(s, args.num_trials, args.reversal_trial, zero_reward=False, condition=cond, **kw)
                )
            abl_rows[cond] = rows_c
            print(f"[ablation] {cond} done")
    t_steady = time.perf_counter() - t_steady_start
    t_total = time.perf_counter() - t_total_start

    std_sum = summarize_condition(std_rows, args.num_trials, args.reversal_trial)
    zero_sum = summarize_condition(zero_rows, args.num_trials, args.reversal_trial)
    abl_sums = {c: summarize_condition(r, args.num_trials, args.reversal_trial) for c, r in abl_rows.items()}

    vram = get_jax_vram_mb()
    smi_used = query_nvidia_smi_used_mb()

    write_csv_rows(run_dir / "seeds_standard.csv", std_rows)
    write_csv_rows(run_dir / "seeds_zero_reward.csv", zero_rows)
    save_diagnostics_figure(std_sum, zero_sum, args.num_trials, args.reversal_trial, exp_id, git_commit, fig_path)
    abl_fig_path = fig_dir / f"tmaze_ablation_{exp_id}.png"
    if not args.no_ablation:
        write_csv_rows(run_dir / "seeds_ablation.csv", [r for c in ablation_cfg for r in abl_rows[c]])
        save_ablation_figure(abl_sums, args.num_trials, args.reversal_trial, exp_id, git_commit, abl_fig_path)

    def cond_block(sm: dict[str, Any]) -> dict[str, Any]:
        def r4(x):
            return None if x is None else round(float(x), 4)
        return {
            "cue_t1_5": r4(sm["cue_t1_5"]),
            "cue_pre_rev5": r4(sm["cue_pre_rev5"]),
            "reward_pre_rev5": r4(sm["reward_pre_rev5"]),
            "reward_post_rev5": r4(sm["reward_post_rev5"]),
            "reward_all": r4(sm["reward_all"]),
            "vfe_spike_delta": r4(sm["dvfe_spike"]),
            "belief_end_recovery_trials": sm["belief_recovery_trials"],
            "prior_recovery_trials": sm["prior_recovery_trials"],
            "reward_recovery_trials": sm["reward_recovery_trials"],
            "a_contrast_pre_rev": r4(sm["a_contrast_pre_rev"]),
            "a_contrast_end": r4(sm["a_contrast_end"]),
        }

    summary_payload = {
        "exp_id": exp_id,
        "git_commit": git_commit,
        "num_seeds": args.num_seeds,
        "num_trials": args.num_trials,
        "reversal_trial": args.reversal_trial,
        "dtype": "float32",
        "tf32_disabled": True,
        "jax_peak_vram_mb": round(vram["peak_bytes_in_use_mb"], 2),
        "jax_pool_vram_mb": round(vram["pool_bytes_mb"], 2),
        "nvidia_smi_used_mb": smi_used,
        "duration_seed0_warmup_sec": round(t_seed0, 3),
        "duration_steady_sec": round(t_steady, 3),
        "duration_total_sec": round(t_total, 3),
        "standard": {
            "init_cue_t1": round(std_sum["init_cue_t1"], 4),
            "init_cue_t1_5_mean": round(std_sum["init_cue_t1_5_mean"], 4),
            "init_cue_t1_5_sd": round(std_sum["init_cue_t1_5_sd"], 4),
            "vfe_baseline_t16_20_mean": round(std_sum["vfe_base_mean"], 4),
            "vfe_baseline_t16_20_sd": round(std_sum["vfe_base_sd"], 4),
            "vfe_reversal_t21_mean": round(std_sum["vfe_rev_mean"], 4),
            "vfe_reversal_t21_sd": round(std_sum["vfe_rev_sd"], 4),
            "vfe_spike_delta": round(std_sum["dvfe_spike"], 4),
            "belief_recovery_trials": std_sum["belief_recovery_trials"],
            "reward_recovery_trials": std_sum["reward_recovery_trials"],
            "trial20_reward_rate": round(float(std_sum["mean"]["reward"][19]), 4),
            "trial21_reward_rate": round(float(std_sum["mean"]["reward"][20]), 4),
            "trial21_to_26_belief": [round(float(std_sum["mean"]["belief_true_ctx"][i]), 4) for i in range(20, 26)],
            "trial21_to_26_reward": [round(float(std_sum["mean"]["reward"][i]), 4) for i in range(20, 26)],
            "trial21_to_26_vfe": [round(float(std_sum["mean"]["vfe_max"][i]), 4) for i in range(20, 26)],
        },
        "zero_reward": {
            "init_cue_t1": round(zero_sum["init_cue_t1"], 4),
            "init_cue_t1_5_mean": round(zero_sum["init_cue_t1_5_mean"], 4),
            "init_cue_t1_5_sd": round(zero_sum["init_cue_t1_5_sd"], 4),
            "all_trials_cue_mean": round(float(zero_sum["mean"]["cue_visit"].mean()), 4),
        },
        "ablation": {c: cond_block(sm) for c, sm in abl_sums.items()} if not args.no_ablation else None,
        "figure_path": str(fig_path),
        "ablation_figure_path": str(abl_fig_path) if not args.no_ablation else None,
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    registry_path = repo_root / "runs" / "registry.csv"
    ts = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    rel_fig = fig_path.relative_to(repo_root)
    notes = (
        f"cond=std+zero;init_cue_std_t1={std_sum['init_cue_t1']:.3f};"
        f"init_cue_std_t1_5={std_sum['init_cue_t1_5_mean']:.3f};"
        f"init_cue_zero_t1={zero_sum['init_cue_t1']:.3f};"
        f"init_cue_zero_t1_5={zero_sum['init_cue_t1_5_mean']:.3f};"
        f"vfe_t21={std_sum['vfe_rev_mean']:.3f};dvfe={std_sum['dvfe_spike']:.3f};"
        f"belief_rec={std_sum['belief_recovery_trials']};"
        f"reward_rec={std_sum['reward_recovery_trials']};fig={rel_fig}"
    )
    if not args.no_ablation:
        notes += ";abl=" + "|".join(
            f"{c}:rew_post5={abl_sums[c]['reward_post_rev5']:.2f},cue_pre5={abl_sums[c]['cue_pre_rev5']:.2f},"
            f"aC_end={abl_sums[c]['a_contrast_end']:.2f}"
            for c in abl_sums
        )
    with registry_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                exp_id,
                ts,
                git_commit,
                "exp01_pymdp_tmaze_jax",
                "ok",
                f"0-{args.num_seeds - 1}(n={args.num_seeds})",
                "float32",
                "true",
                f"{vram['peak_bytes_in_use_mb']:.2f}",
                f"{t_total:.2f}",
                notes,
            ]
        )

    print("\n=== EXPERIMENT 1 SUMMARY ===")
    print(json.dumps(summary_payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
