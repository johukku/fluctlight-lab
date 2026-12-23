#!/usr/bin/env python3
"""Stage 0-2 / Experiment 2: Flow-Lenia (JAX) vs Standard Lenia.

Measures (over multiple seeds; seed controls the initial-state noise):
1. Strict mass-conserving advection via square-kernel Reintegration Tracking (Plantec et al., 2023)
   in strict IEEE FP32 (TF32 disabled), with zero external reward.
2. Pattern maintenance (Steps 0-199), a 30% mass lesion at Step 200, and 300 steps of
   follow-up (Steps 200-499, including the intervention frame). Track shape similarity
   and its difference from an intact copy. Neither endpoint alone establishes recovery.
3. Locomotion is reported as net COM displacement and straightness, not only per-step speed,
   so that jitter is not mistaken for movement.
4. Individuality is reported as the number of connected active components and the mass
   fraction of the largest one (a localized individual = 1 component holding ~all mass).
5. Comparison against non-mass-conserving Standard Lenia on the identical grid, kernels,
   growth functions, initial state, and lesion rule. NOTE: with these parameters Standard Lenia
   does not form an individual (it fills the grid), so its "lesion" removes a band of the grid.
   It is a demonstration that the same growth rule without conservation loses its boundary,
   not a matched individual-vs-individual comparison.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label as nd_label
from scipy.ndimage import rotate as nd_rotate

if os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") != "false":
    print(
        "[ERROR] XLA_PYTHON_CLIENT_PREALLOCATE must be 'false'. "
        "Run via ~/research/fluctlight-lab/scripts/run_jax.sh",
        file=sys.stderr,
    )
    sys.exit(1)

def configure_determinism(requested: bool) -> bool:
    """Resolve the optional GPU setting before the first import of JAX."""
    flags = os.environ.get("XLA_FLAGS", "")
    name = "--xla_gpu_deterministic_ops"
    values = [item.partition("=")[2].lower() if "=" in item else "true"
              for item in shlex.split(flags) if item.split("=")[0] == name]
    if len(values) > 1 or any(v not in {"true", "false", "0", "1"} for v in values):
        raise ValueError(f"Ambiguous {name} in XLA_FLAGS")
    if requested and values and values[0] not in {"true", "1"}:
        raise ValueError("--deterministic conflicts with XLA_FLAGS")
    if requested and not values:
        os.environ["XLA_FLAGS"] = (flags + " " + name + "=true").strip()
    return requested or bool(values and values[0] in {"true", "1"})


DETERMINISTIC = configure_determinism(__name__ == "__main__" and "--deterministic" in sys.argv[1:])

import jax
import jax.numpy as jnp

# Enforce strict IEEE FP32 (TF32 explicitly disabled)
jax.config.update("jax_enable_x64", False)
jax.config.update("jax_default_matmul_precision", "highest")

EPS = 1e-12


def make_shell_kernel_fft(h: int, w: int, radius: float, peak: float, width: float) -> jax.Array:
    """Create normalized radial Gaussian shell kernel in rFFT2 domain (strict float32)."""
    y = jnp.fft.fftfreq(h) * h
    x = jnp.fft.fftfreq(w) * w
    yy, xx = jnp.meshgrid(y, x, indexing="ij")
    r = jnp.sqrt(xx**2 + yy**2) / jnp.asarray(radius, dtype=jnp.float32)
    k = jnp.where(r <= 1.0, jnp.exp(-((r - peak) ** 2) / (2.0 * width**2)), 0.0)
    k = (k / jnp.sum(k)).astype(jnp.float32)
    assert k.dtype == jnp.float32
    assert bool(jnp.allclose(jnp.sum(k), 1.0, atol=1e-6))
    return jnp.fft.rfft2(k)


def grad_2d_periodic(z: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Central-difference periodic spatial gradient."""
    gy = 0.5 * (jnp.roll(z, -1, axis=0) - jnp.roll(z, 1, axis=0))
    gx = 0.5 * (jnp.roll(z, -1, axis=1) - jnp.roll(z, 1, axis=1))
    return gy.astype(jnp.float32), gx.astype(jnp.float32)


def reintegration_tracking(
    a: jax.Array,
    fy: jax.Array,
    fx: jax.Array,
    dt_step: float,
    sigma: float = 0.65,
    max_disp: float = 2.0,
) -> jax.Array:
    """Exact mass-conserving square-kernel reintegration tracking (Plantec et al., 2023)."""
    h, w = a.shape
    dy = jnp.clip(dt_step * fy, -max_disp, max_disp).astype(jnp.float32)
    dx = jnp.clip(dt_step * fx, -max_disp, max_disp).astype(jnp.float32)
    iy0 = jnp.floor(dy + 0.5).astype(jnp.int32)
    ix0 = jnp.floor(dx + 0.5).astype(jnp.int32)
    uy = (dy - iy0.astype(jnp.float32)).astype(jnp.float32)
    ux = (dx - ix0.astype(jnp.float32)).astype(jnp.float32)

    y_idx, x_idx = jnp.meshgrid(
        jnp.arange(h, dtype=jnp.int32),
        jnp.arange(w, dtype=jnp.int32),
        indexing="ij",
    )
    out = jnp.zeros_like(a, dtype=jnp.float32)
    inv_2s = jnp.asarray(1.0 / (2.0 * sigma), dtype=jnp.float32)
    s_val = jnp.asarray(sigma, dtype=jnp.float32)

    for oy in (-1, 0, 1):
        oy_f = jnp.asarray(float(oy), dtype=jnp.float32)
        wy = jnp.maximum(0.0, jnp.minimum(uy + s_val, oy_f + 0.5) - jnp.maximum(uy - s_val, oy_f - 0.5)) * inv_2s
        ny = (y_idx + iy0 + oy) % h
        for ox in (-1, 0, 1):
            ox_f = jnp.asarray(float(ox), dtype=jnp.float32)
            wx = jnp.maximum(0.0, jnp.minimum(ux + s_val, ox_f + 0.5) - jnp.maximum(ux - s_val, ox_f - 0.5)) * inv_2s
            nx = (x_idx + ix0 + ox) % w
            out = out.at[ny, nx].add(a * (wy * wx))
    return out.astype(jnp.float32)


def make_initial_state(h: int, w: int, seed: int, init_noise: float = 0.05) -> jax.Array:
    """Create asymmetric 2-channel initial organism (tail=ch0, head=ch1) in float32.

    `init_noise` is the half-width of the multiplicative uniform noise (default 0.05 = the
    original Stage 0-2 setting, i.e. U[0.95, 1.05]).
    """
    key = jax.random.PRNGKey(seed)
    yy, xx = jnp.meshgrid(
        jnp.arange(h, dtype=jnp.float32) - h / 2.0,
        jnp.arange(w, dtype=jnp.float32) - w / 2.0,
        indexing="ij",
    )
    noise = jax.random.uniform(
        key, (2, h, w), minval=1.0 - init_noise, maxval=1.0 + init_noise, dtype=jnp.float32
    )
    b0 = jnp.exp(-((xx + 4.0) ** 2 + yy**2) / (2.0 * 5.0**2)) * 0.9 * noise[0]
    b1 = jnp.exp(-((xx - 4.0) ** 2 + yy**2) / (2.0 * 5.0**2)) * 0.9 * noise[1]
    state = jnp.stack([b0, b1], axis=0).astype(jnp.float32)
    assert state.dtype == jnp.float32
    return state


def build_step_fns(
    h: int,
    w: int,
    radius: float = 13.0,
    mu: float = 0.16,
    sigma_g: float = 0.05,
    w_chase: float = 2.2,
    w_flee: float = 1.4,
    theta_a: float = 1.4,
    n_alpha: float = 2.0,
    dt_flow: float = 3.0,
    dt_lenia: float = 0.1,
):
    k_self = make_shell_kernel_fft(h, w, radius=radius, peak=0.50, width=0.15)
    k_cross = make_shell_kernel_fft(h, w, radius=radius, peak=0.40, width=0.22)

    def _compute_growth(a: jax.Array) -> tuple[jax.Array, jax.Array]:
        a0, a1 = a[0], a[1]
        u00 = jnp.fft.irfft2(jnp.fft.rfft2(a0) * k_self, s=(h, w)).astype(jnp.float32)
        u01 = jnp.fft.irfft2(jnp.fft.rfft2(a1) * k_cross, s=(h, w)).astype(jnp.float32)
        u10 = jnp.fft.irfft2(jnp.fft.rfft2(a0) * k_cross, s=(h, w)).astype(jnp.float32)
        u11 = jnp.fft.irfft2(jnp.fft.rfft2(a1) * k_self, s=(h, w)).astype(jnp.float32)
        g0 = (2.0 * jnp.exp(-((u00 - mu) ** 2) / (2.0 * sigma_g**2)) - 1.0) + w_chase * u01
        g1 = (2.0 * jnp.exp(-((u11 - mu) ** 2) / (2.0 * sigma_g**2)) - 1.0) - w_flee * u10
        return g0.astype(jnp.float32), g1.astype(jnp.float32)

    @jax.jit
    def step_flow_lenia(a: jax.Array) -> jax.Array:
        a0, a1 = a[0], a[1]
        a_tot = (a0 + a1).astype(jnp.float32)
        g0, g1 = _compute_growth(a)
        alpha = jnp.clip((a_tot / theta_a) ** n_alpha, 0.0, 1.0).astype(jnp.float32)
        gy_at, gx_at = grad_2d_periodic(a_tot)
        gy0, gx0 = grad_2d_periodic(g0)
        gy1, gx1 = grad_2d_periodic(g1)
        fy0 = (1.0 - alpha) * gy0 - alpha * gy_at
        fx0 = (1.0 - alpha) * gx0 - alpha * gx_at
        fy1 = (1.0 - alpha) * gy1 - alpha * gy_at
        fx1 = (1.0 - alpha) * gx1 - alpha * gx_at
        a0_n = reintegration_tracking(a0, fy0, fx0, dt_flow)
        a1_n = reintegration_tracking(a1, fy1, fx1, dt_flow)
        return jnp.stack([a0_n, a1_n], axis=0).astype(jnp.float32)

    @jax.jit
    def step_standard_lenia(a: jax.Array) -> jax.Array:
        g0, g1 = _compute_growth(a)
        out = jnp.stack([a[0] + dt_lenia * g0, a[1] + dt_lenia * g1], axis=0)
        return jnp.clip(out, 0.0, 1.0).astype(jnp.float32)

    return k_self, k_cross, step_flow_lenia, step_standard_lenia


def periodic_com(tot: np.ndarray) -> tuple[float, float]:
    """Toroidal center of mass on periodic 2D grid."""
    h, w = tot.shape
    s = float(np.sum(tot))
    if s < EPS:
        return h / 2.0, w / 2.0
    ang_y = np.arange(h, dtype=np.float64) * (2.0 * np.pi / h)
    ang_x = np.arange(w, dtype=np.float64) * (2.0 * np.pi / w)
    cy = np.arctan2(np.sum(tot * np.sin(ang_y)[:, None]) / s, np.sum(tot * np.cos(ang_y)[:, None]) / s)
    cx = np.arctan2(np.sum(tot * np.sin(ang_x)[None, :]) / s, np.sum(tot * np.cos(ang_x)[None, :]) / s)
    return float((cy * h / (2.0 * np.pi)) % h), float((cx * w / (2.0 * np.pi)) % w)


def periodic_dist(c1: tuple[float, float], c2: tuple[float, float], h: int, w: int) -> float:
    dy = (c2[0] - c1[0] + h / 2.0) % h - h / 2.0
    dx = (c2[1] - c1[1] + w / 2.0) % w - w / 2.0
    return float(np.hypot(dy, dx))


def periodic_step(c1: tuple[float, float], c2: tuple[float, float], h: int, w: int) -> tuple[float, float]:
    """Minimal-image COM displacement vector (dy, dx) on the torus."""
    dy = (c2[0] - c1[0] + h / 2.0) % h - h / 2.0
    dx = (c2[1] - c1[1] + w / 2.0) % w - w / 2.0
    return float(dy), float(dx)


def individuality_stats(tot: np.ndarray, thresh: float = 0.05) -> tuple[int, float]:
    """(number of 8-connected active components, mass fraction of the largest component).

    The grid is first rolled so that the periodic COM sits at the centre, so a localized
    organism is not split in two by the periodic boundary.
    """
    h, w = tot.shape
    cy, cx = periodic_com(tot)
    centred = np.roll(np.roll(tot, int(round(h / 2 - cy)), axis=0), int(round(w / 2 - cx)), axis=1)
    lab, n = nd_label(centred > thresh, structure=np.ones((3, 3), dtype=np.int32))
    if n == 0:
        return 0, 0.0
    comp_mass = np.bincount(lab.ravel(), weights=centred.ravel())[1:]
    total = float(np.sum(centred))
    return int(n), float(np.max(comp_mass) / max(total, EPS))


def path_stats(steps_vec: list[tuple[float, float]]) -> tuple[float, float, float]:
    """(net displacement px, path length px, straightness = net/path) of a COM step sequence."""
    if not steps_vec:
        return 0.0, 0.0, 0.0
    arr = np.asarray(steps_vec, dtype=np.float64)
    net = float(np.hypot(*arr.sum(axis=0)))
    path = float(np.sum(np.hypot(arr[:, 0], arr[:, 1])))
    return net, path, (net / path if path > EPS else 0.0)


def spatial_entropy(tot: np.ndarray) -> float:
    """Shannon entropy (nats) of normalized spatial density distribution."""
    s = float(np.sum(tot))
    if s < EPS:
        return 0.0
    p = tot / s
    return float(-np.sum(p * np.log(p + EPS)))


def apply_30pct_local_lesion(a: jax.Array, frac: float = 0.30) -> jax.Array:
    """Zero out a contiguous 30% mass region (top side of active organism relative to COM)."""
    a_np = np.asarray(a, dtype=np.float32)
    tot = np.sum(a_np, axis=0)
    h, w = tot.shape
    cy, _ = periodic_com(tot)
    yy = np.arange(h, dtype=np.float32)[:, None]
    dy = (yy - cy + h / 2.0) % h - h / 2.0
    dy_grid = np.broadcast_to(dy, (h, w))

    flat_m = tot.reshape(-1)
    flat_dy = dy_grid.reshape(-1)
    order = np.argsort(-flat_dy)
    cum_m = np.cumsum(flat_m[order])
    target = frac * float(np.sum(flat_m))
    kill_sorted = cum_m <= target
    mask = np.ones_like(flat_m, dtype=np.float32)
    mask[order[kill_sorted]] = 0.0
    mask_2d = mask.reshape(h, w)
    return jnp.asarray(a_np * mask_2d[None, :, :], dtype=jnp.float32)


def precompute_rotated_ref_ffts(ref_tot: np.ndarray, n_angles: int = 24) -> tuple[list[np.ndarray], list[float]]:
    """Precompute rFFT2 of centered rotated reference templates for translation+rotation-invariant similarity."""
    h, w = ref_tot.shape
    cy, cx = periodic_com(ref_tot)
    centered = np.roll(np.roll(ref_tot, int(round(h / 2 - cy)), axis=0), int(round(w / 2 - cx)), axis=1)
    ref_ffts: list[np.ndarray] = []
    ref_norms: list[float] = []
    for k in range(n_angles):
        ang = k * (360.0 / n_angles)
        rot = nd_rotate(centered, ang, reshape=False, order=1, mode="constant", cval=0.0).astype(np.float32)
        rot = np.maximum(rot, 0.0)
        nrm = float(np.linalg.norm(rot))
        ref_ffts.append(np.fft.rfft2(rot))
        ref_norms.append(nrm)
    return ref_ffts, ref_norms


def morph_similarity_invar(cur_tot: np.ndarray, ref_ffts: list[np.ndarray], ref_norms: list[float]) -> float:
    """Max normalized 2D cross-correlation over all translations and 24 rotations."""
    nc = float(np.linalg.norm(cur_tot))
    if nc < 1e-8:
        return 0.0
    h, w = cur_tot.shape
    cur_fft_conj = np.conj(np.fft.rfft2(cur_tot))
    best = 0.0
    for r_fft, nr in zip(ref_ffts, ref_norms):
        if nr < 1e-8:
            continue
        corr = np.fft.irfft2(r_fft * cur_fft_conj, s=(h, w))
        val = float(np.max(corr) / (nr * nc))
        if val > best:
            best = val
    return min(best, 1.0)


def state_to_rgb(a_np: np.ndarray) -> np.ndarray:
    """Convert (2, H, W) state to false-color RGB uint8 (ch0=cyan/blue, ch1=amber/orange)."""
    a0 = np.clip(a_np[0] / 1.0, 0.0, 1.0)
    a1 = np.clip(a_np[1] / 1.0, 0.0, 1.0)
    r = np.clip(0.15 * a0 + 0.98 * a1, 0.0, 1.0)
    g = np.clip(0.75 * a0 + 0.55 * a1, 0.0, 1.0)
    b = np.clip(0.98 * a0 + 0.15 * a1, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def make_side_by_side_frame(a_flow: np.ndarray, a_std: np.ndarray, step: int, lesion_step: int) -> Image.Image:
    h, w = a_flow.shape[1], a_flow.shape[2]
    scale = 2
    img_f = Image.fromarray(state_to_rgb(a_flow)).resize((w * scale, h * scale), Image.NEAREST)
    img_s = Image.fromarray(state_to_rgb(a_std)).resize((w * scale, h * scale), Image.NEAREST)
    pad = 12
    header_h = 34
    canvas = Image.new("RGB", (w * scale * 2 + pad * 3, h * scale + header_h + pad), (18, 20, 26))
    canvas.paste(img_f, (pad, header_h))
    canvas.paste(img_s, (w * scale + pad * 2, header_h))
    draw = ImageDraw.Draw(canvas)
    phase = "Phase 1: Maintenance" if step < lesion_step else ("LESION (-30%)" if step == lesion_step else "Phase 2: Recovery")
    draw.text((pad, 8), f"Flow-Lenia (Mass-Conserving) | Step {step:03d} [{phase}]", fill=(230, 240, 255))
    draw.text((w * scale + pad * 2, 8), "Standard Lenia (No Mass Conservation)", fill=(255, 210, 170))
    return canvas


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


def save_timeseries_figure(rows: list[dict[str, Any]], lesion_step: int, exp_id: str, git_commit: str, out_path: Path) -> None:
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
    steps = np.array([r["step"] for r in rows])
    c_blue = "#0072B2"
    c_orange = "#E69F00"
    c_red = "#D55E00"

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), dpi=160)
    fig.subplots_adjust(wspace=0.28, hspace=0.36, top=0.88, bottom=0.10, left=0.08, right=0.97)
    fig.suptitle(f"Flow-Lenia vs. Standard Lenia Diagnostics - {exp_id} (30% Lesion at Step {lesion_step})", fontsize=12.2, fontweight="bold")

    # Panel A: Total Mass
    ax = axes[0, 0]
    ax.plot(steps, [r["flow_mass"] for r in rows], color=c_blue, lw=2.0, label="Flow-Lenia (Mass-Conserving)")
    ax.plot(steps, [r["std_mass"] for r in rows], color=c_orange, lw=1.8, ls="--", label="Standard Lenia (No Conservation)")
    ax.axvline(lesion_step, color=c_red, ls="--", lw=1.2)
    ax.set_yscale("log")
    ax.set_title("A. Total Mass (Log Scale)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Total Mass (log)")
    ax.legend(loc="best", fontsize=8)

    # Panel B: Individuality (largest connected component mass fraction)
    ax = axes[0, 1]
    ax.plot(steps, [r["flow_largest_frac"] for r in rows], color=c_blue, lw=2.0, label="Flow-Lenia")
    ax.plot(steps, [r["std_largest_frac"] for r in rows], color=c_orange, lw=1.8, ls="--", label="Standard Lenia")
    ax.axvline(lesion_step, color=c_red, ls="--", lw=1.2)
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("B. Individuality (Largest Component Mass Fraction)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Mass in largest component (1 = one individual)")
    ax.legend(loc="best", fontsize=8)

    # Panel C: Cumulative net COM displacement (locomotion vs. jitter)
    ax = axes[1, 0]
    ax.plot(steps, [r["flow_net_disp"] for r in rows], color=c_blue, lw=2.0, label="Flow-Lenia net displacement")
    ax.plot(steps, [r["flow_path_len"] for r in rows], color=c_blue, lw=1.0, ls=":", label="Flow-Lenia path length")
    ax.axvline(lesion_step, color=c_red, ls="--", lw=1.2)
    ax.set_title("C. COM Net Displacement vs. Path Length (Flow-Lenia)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Distance from t=0 COM (px)")
    ax.legend(loc="best", fontsize=8)

    # Panel D: Morphological Similarity vs Pre-Lesion (Step 199)
    ax = axes[1, 1]
    ax.plot(steps, [r["flow_morph_sim"] for r in rows], color=c_blue, lw=2.0, label="Flow-Lenia")
    ax.plot(steps, [r["std_morph_sim"] for r in rows], color=c_orange, lw=1.8, ls="--", label="Standard Lenia")
    ax.axvline(lesion_step, color=c_red, ls="--", lw=1.2)
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("D. Morphological Similarity vs. Pre-Lesion (t=199)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Inv. Cosine Similarity (0-1)")
    ax.legend(loc="best", fontsize=8)

    fig.text(
        0.97,
        0.02,
        f"commit:{git_commit} | dtype:float32 | tf32_disabled:true | grid:128x128x2",
        ha="right",
        fontsize=7.5,
        color="#555555",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_snapshots_figure(
    snaps_flow: dict[int, np.ndarray],
    snaps_std: dict[int, np.ndarray],
    snap_steps: list[int],
    exp_id: str,
    out_path: Path,
) -> None:
    labels = {
        snap_steps[0]: f"Pre-Lesion (t={snap_steps[0]})",
        snap_steps[1]: f"Post-Lesion -30% (t={snap_steps[1]})",
        snap_steps[2]: f"Mid-Recovery (t={snap_steps[2]})",
        snap_steps[3]: f"Re-Stabilized (t={snap_steps[3]})",
    }
    fig, axes = plt.subplots(2, 4, figsize=(12.0, 6.2), dpi=160)
    fig.subplots_adjust(wspace=0.08, hspace=0.22, top=0.88, bottom=0.05, left=0.06, right=0.98)
    fig.suptitle(f"Lesion & Re-Stabilization Snapshots - {exp_id}", fontsize=12.5, fontweight="bold")

    for col, st in enumerate(snap_steps):
        ax0 = axes[0, col]
        ax0.imshow(state_to_rgb(snaps_flow[st]))
        ax0.set_title(labels[st], fontsize=9.5, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])
        if col == 0:
            ax0.set_ylabel("Flow-Lenia\n(Mass-Conserving)", fontsize=9.5, fontweight="bold")

        ax1 = axes[1, col]
        ax1.imshow(state_to_rgb(snaps_std[st]))
        ax1.set_xticks([])
        ax1.set_yticks([])
        if col == 0:
            ax1.set_ylabel("Standard Lenia\n(No Conservation)", fontsize=9.5, fontweight="bold")

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_multiseed_figure(
    seed_rows: dict[int, list[dict[str, Any]]],
    lesion_step: int,
    exp_id: str,
    git_commit: str,
    out_path: Path,
) -> None:
    """Mean +/- 95% CI across seeds for the Flow-Lenia individual (and Standard Lenia where useful)."""
    seeds = sorted(seed_rows)
    n = len(seeds)
    steps = np.array([r["step"] for r in seed_rows[seeds[0]]])

    def mat(key: str) -> np.ndarray:
        return np.array([[r[key] for r in seed_rows[s]] for s in seeds], dtype=np.float64)

    def band(ax, key: str, color: str, label: str, ls: str = "-") -> None:
        m = mat(key)
        mu = m.mean(axis=0)
        ci = 1.96 * m.std(axis=0, ddof=1 if n > 1 else 0) / np.sqrt(n)
        ax.plot(steps, mu, color=color, lw=1.8, ls=ls, label=label)
        ax.fill_between(steps, mu - ci, mu + ci, color=color, alpha=0.18)

    c_blue, c_orange, c_red = "#0072B2", "#E69F00", "#D55E00"
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), dpi=160)
    fig.subplots_adjust(wspace=0.28, hspace=0.36, top=0.88, bottom=0.10, left=0.08, right=0.97)
    fig.suptitle(f"Flow-Lenia Multi-Seed Summary - {exp_id} (n={n} seeds, lesion at {lesion_step})", fontsize=12, fontweight="bold")

    ax = axes[0, 0]
    band(ax, "flow_mass_rel_err", c_blue, "Flow-Lenia")
    ax.set_yscale("log")
    ax.set_title("A. Mass Rel. Error vs. Phase Reference", fontsize=10, fontweight="bold")
    ax.set_ylabel("|M - M_ref| / M_ref")

    ax = axes[0, 1]
    band(ax, "flow_largest_frac", c_blue, "Flow-Lenia")
    band(ax, "std_largest_frac", c_orange, "Standard Lenia", ls="--")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("B. Largest Component Mass Fraction", fontsize=10, fontweight="bold")

    ax = axes[1, 0]
    band(ax, "flow_net_disp", c_blue, "Net displacement")
    band(ax, "flow_path_len", "#56B4E9", "Path length", ls=":")
    ax.set_title("C. Flow-Lenia COM Net Displacement vs. Path", fontsize=10, fontweight="bold")
    ax.set_ylabel("px from t=0 COM")

    ax = axes[1, 1]
    band(ax, "flow_morph_sim", c_blue, "Flow-Lenia")
    band(ax, "std_morph_sim", c_orange, "Standard Lenia", ls="--")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("D. Shape Similarity vs. Own Pre-Lesion (t=lesion-1)", fontsize=10, fontweight="bold")

    for ax in axes.ravel():
        ax.axvline(lesion_step, color=c_red, ls="--", lw=1.2)
        ax.set_xlabel("Step")
        ax.legend(loc="best", fontsize=8)

    fig.text(0.97, 0.02, f"Shaded: mean +/- 95% CI | commit:{git_commit} | dtype:float32 | tf32_disabled:true",
             ha="right", fontsize=7.5, color="#555555")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_seed(
    seed: int,
    h: int,
    w: int,
    step_flow,
    step_std,
    maint_steps: int,
    recover_steps: int,
    init_noise: float,
    keep_states: bool,
) -> dict[str, Any]:
    """Simulate one seed for both models and compute per-step metrics.

    Full state histories are kept in memory only when `keep_states` (needed for the GIF);
    otherwise only the snapshot steps are kept, to bound RAM.
    """
    if maint_steps < 1 or recover_steps <= 10:
        raise ValueError("Need a pre-lesion state and a post-lesion frame at offset 10")
    total_steps = maint_steps + recover_steps
    lesion_step = maint_steps
    snap_steps = [lesion_step - 1, lesion_step, lesion_step + 60, total_steps - 1]

    a0 = make_initial_state(h, w, seed, init_noise=init_noise)
    af = a0
    al = a0
    m0 = float(jnp.sum(a0))
    m_flow_post0 = m0
    m_std_post0 = m0

    flow_states: list[np.ndarray] = []
    std_states: list[np.ndarray] = []
    tot_f_hist: list[np.ndarray] = []
    tot_s_hist: list[np.ndarray] = []
    intact_hist: list[np.ndarray] = []
    snaps_flow: dict[int, np.ndarray] = {}
    snaps_std: dict[int, np.ndarray] = {}

    t0 = time.perf_counter()
    for step in range(total_steps):
        if step == lesion_step:
            a_intact = af
            af = apply_30pct_local_lesion(af, frac=0.30)
            al = apply_30pct_local_lesion(al, frac=0.30)
            m_flow_post0 = float(jnp.sum(af))
            m_std_post0 = float(jnp.sum(al))
        elif step > 0:
            af = step_flow(af)
            al = step_std(al)

        af_np = np.asarray(af.block_until_ready(), dtype=np.float32)
        al_np = np.asarray(al.block_until_ready(), dtype=np.float32)
        assert np.all(np.isfinite(af_np)) and np.all(np.isfinite(al_np)), f"Non-finite at seed={seed} step={step}"
        tot_f_hist.append(np.sum(af_np, axis=0))
        # The lesion replaces one update. The sham also skips that update.
        if step < lesion_step:
            intact_hist.append(tot_f_hist[-1])
        else:
            if step > lesion_step:
                a_intact = step_flow(a_intact)
            intact = np.asarray(a_intact.block_until_ready(), dtype=np.float32)
            if not np.isfinite(intact).all():
                raise FloatingPointError(f"Non-finite intact branch seed={seed} step={step}")
            intact_hist.append(np.sum(intact, axis=0))
        tot_s_hist.append(np.sum(al_np, axis=0))
        if keep_states:
            flow_states.append(af_np)
            std_states.append(al_np)
        if step in snap_steps:
            snaps_flow[step] = af_np.copy()
            snaps_std[step] = al_np.copy()
    t_sim = time.perf_counter() - t0

    ref_flow_ffts, ref_flow_norms = precompute_rotated_ref_ffts(tot_f_hist[lesion_step - 1], n_angles=24)
    ref_std_ffts, ref_std_norms = precompute_rotated_ref_ffts(tot_s_hist[lesion_step - 1], n_angles=24)

    rows: list[dict[str, Any]] = []
    prev_com_f = periodic_com(tot_f_hist[0])
    prev_com_s = periodic_com(tot_s_hist[0])
    flow_steps_vec: list[tuple[float, float]] = []

    for step in range(total_steps):
        tot_f = tot_f_hist[step]
        tot_s = tot_s_hist[step]
        mf = float(np.sum(tot_f))
        ms = float(np.sum(tot_s))
        ref_mf = m0 if step < lesion_step else m_flow_post0
        ref_ms = m0 if step < lesion_step else m_std_post0

        com_f = periodic_com(tot_f)
        com_s = periodic_com(tot_s)
        # The lesion itself shifts the COM; that jump is not locomotion, so it is excluded.
        if step in (0, lesion_step):
            d_f = (0.0, 0.0)
            sp_s = 0.0
        else:
            d_f = periodic_step(prev_com_f, com_f, h, w)
            sp_s = periodic_dist(prev_com_s, com_s, h, w)
        prev_com_f, prev_com_s = com_f, com_s
        flow_steps_vec.append(d_f)
        net_f, path_f, _ = path_stats(flow_steps_vec)

        ncomp_f, lfrac_f = individuality_stats(tot_f)
        ncomp_s, lfrac_s = individuality_stats(tot_s)

        rows.append(
            {
                "seed": seed,
                "step": step,
                "phase": "maintenance" if step < lesion_step else "recovery",
                "flow_mass": mf,
                "flow_intact_mass": float(intact_hist[step].sum()),
                "flow_intact_sim": morph_similarity_invar(intact_hist[step], ref_flow_ffts, ref_flow_norms),
                "flow_mass_rel_err": abs(mf - ref_mf) / max(ref_mf, EPS),
                "flow_entropy": spatial_entropy(tot_f),
                "flow_speed": float(np.hypot(*d_f)),
                "flow_net_disp": net_f,
                "flow_path_len": path_f,
                "flow_active_area": int(np.sum(tot_f > 0.05)),
                "flow_n_components": ncomp_f,
                "flow_largest_frac": lfrac_f,
                "flow_morph_sim": morph_similarity_invar(tot_f, ref_flow_ffts, ref_flow_norms),
                "std_mass": ms,
                "std_mass_rel_err": abs(ms - ref_ms) / max(ref_ms, EPS),
                "std_entropy": spatial_entropy(tot_s),
                "std_speed": sp_s,
                "std_active_area": int(np.sum(tot_s > 0.05)),
                "std_n_components": ncomp_s,
                "std_largest_frac": lfrac_s,
                "std_morph_sim": morph_similarity_invar(tot_s, ref_std_ffts, ref_std_norms),
            }
        )

    # Per-seed summary
    p1 = rows[:lesion_step]
    p2 = rows[lesion_step:]
    p1_net, p1_path, p1_straight = path_stats(flow_steps_vec[50:lesion_step])
    p2_net, p2_path, p2_straight = path_stats(flow_steps_vec[lesion_step + 50 :])
    sim_p2 = [r["flow_morph_sim"] for r in p2]
    seed_summary = {
        "seed": seed,
        "sim_sec": round(t_sim, 3),
        "flow_initial_mass": round(m0, 4),
        "flow_phase1_max_mass_rel_err": max(r["flow_mass_rel_err"] for r in p1),
        "flow_phase2_max_mass_rel_err": max(r["flow_mass_rel_err"] for r in p2),
        "flow_mass_retained_pct": round(m_flow_post0 / m0 * 100.0, 2),
        "flow_p1_net_disp_px": round(p1_net, 3),
        "flow_p1_path_px": round(p1_path, 3),
        "flow_p1_straightness": round(p1_straight, 4),
        "flow_p2_net_disp_px": round(p2_net, 3),
        "flow_p2_path_px": round(p2_path, 3),
        "flow_p2_straightness": round(p2_straight, 4),
        "flow_ncomp_t_pre": rows[lesion_step - 1]["flow_n_components"],
        "flow_ncomp_t_end": rows[-1]["flow_n_components"],
        "flow_largest_frac_t_pre": round(rows[lesion_step - 1]["flow_largest_frac"], 4),
        "flow_largest_frac_t_end": round(rows[-1]["flow_largest_frac"], 4),
        "flow_active_area_t_pre": rows[lesion_step - 1]["flow_active_area"],
        "flow_active_area_t_end": rows[-1]["flow_active_area"],
        "flow_sim_t_lesion": round(rows[lesion_step]["flow_morph_sim"], 4),
        "flow_sim_t_end": round(rows[-1]["flow_morph_sim"], 4),
        "flow_sim_peak_after10": round(max(sim_p2[10:]), 4),
        "flow_sim_t_end_intact": round(rows[-1]["flow_intact_sim"], 4),
        "flow_sim_end_lesion_minus_intact": round(
            rows[-1]["flow_morph_sim"] - rows[-1]["flow_intact_sim"], 4),
        # Historical endpoint rule. The paired difference measures lesion effects only.
        "flow_shape_repaired": bool(rows[-1]["flow_morph_sim"] > rows[lesion_step]["flow_morph_sim"]),
        "std_mass_ratio_t_pre": round(rows[lesion_step - 1]["std_mass"] / m0, 3),
        "std_ncomp_t_pre": rows[lesion_step - 1]["std_n_components"],
        "std_largest_frac_t_pre": round(rows[lesion_step - 1]["std_largest_frac"], 4),
        "std_sim_t_lesion": round(rows[lesion_step]["std_morph_sim"], 4),
        "std_sim_t_end": round(rows[-1]["std_morph_sim"], 4),
    }
    return {
        "rows": rows,
        "summary": seed_summary,
        "snaps_flow": snaps_flow,
        "snaps_std": snaps_std,
        "snap_steps": snap_steps,
        "flow_states": flow_states,
        "std_states": std_states,
        "t_sim": t_sim,
    }


def mean_sd(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def parse_seeds(text: str) -> list[int]:
    seeds = [int(s) for s in text.split(",") if s.strip()]
    assert seeds, "--seeds must list at least one seed"
    assert len(set(seeds)) == len(seeds), "--seeds contains duplicates"
    return seeds


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0-2: Flow-Lenia (JAX) vs Standard Lenia", allow_abbrev=False)
    parser.add_argument("--deterministic", action="store_true", help="Request deterministic GPU operations before JAX starts.")
    parser.add_argument("--dry-run", action="store_true", help="Run minimal check with 0 bytes written to disk.")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--maint-steps", type=int, default=200)
    parser.add_argument("--recover-steps", type=int, default=300)
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,0,1,2,3,4,5,6,7,8",
        help="Comma-separated seeds. The first one is the primary seed (snapshots + GIF).",
    )
    parser.add_argument("--init-noise", type=float, default=0.05, help="Half-width of multiplicative init noise.")
    parser.add_argument("--exp-id", type=str, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    assert jax.devices()[0].platform == "gpu", f"Expected GPU, got {jax.devices()[0].platform}"
    git_commit = get_git_commit(repo_root)
    seeds = parse_seeds(args.seeds)
    primary = seeds[0]

    h = w = args.grid_size
    a0 = make_initial_state(h, w, primary, init_noise=args.init_noise)
    k_self, k_cross, step_flow, step_std = build_step_fns(h, w)

    print("=== Flow-Lenia Model Shapes & Dtypes (strict FP32 / highest) ===")
    print(f"A: {tuple(a0.shape)} ({a0.dtype}) | seeds={seeds} | init_noise={args.init_noise}")
    print(f"K_self_fft: {tuple(k_self.shape)} ({k_self.dtype}), K_cross_fft: {tuple(k_cross.shape)} ({k_cross.dtype})")

    if args.dry_run:
        m0 = float(jnp.sum(a0))
        t0 = time.perf_counter()
        af = step_flow(a0).block_until_ready()
        al = step_std(a0).block_until_ready()
        t_warm = time.perf_counter() - t0

        t1 = time.perf_counter()
        for _ in range(5):
            af = step_flow(af)
            al = step_std(al)
        af.block_until_ready()
        al.block_until_ready()
        t_steady = time.perf_counter() - t1

        err_f = abs(float(jnp.sum(af)) - m0) / m0
        err_l = abs(float(jnp.sum(al)) - m0) / m0
        assert bool(jnp.all(jnp.isfinite(af))) and bool(jnp.all(jnp.isfinite(al)))
        tot = np.sum(np.asarray(af), axis=0)
        ncomp, lfrac = individuality_stats(tot)
        vram = get_jax_vram_mb()
        smi = query_nvidia_smi_used_mb()
        print(
            f"[DRY-RUN PASS] warmup_1step={t_warm:.3f}s | steady_5steps={t_steady:.4f}s "
            f"({t_steady / 5.0 * 1000.0:.2f} ms/step)"
        )
        print(f"Mass rel err (6 steps): Flow-Lenia={err_f:.3e} | Standard Lenia={err_l:.3e}")
        print(f"Individuality (Flow, 6 steps): components={ncomp}, largest_frac={lfrac:.4f}")
        print(
            f"VRAM: jax_peak={vram['peak_bytes_in_use_mb']:.2f} MB, "
            f"jax_pool={vram['pool_bytes_mb']:.2f} MB, nvidia_smi_used={smi} MB"
        )
        print("[DRY-RUN] Persistent disk writes: 0 bytes.")
        return 0

    lesion_step = args.maint_steps
    exp_id = args.exp_id or f"exp02_flow_lenia_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = repo_root / "runs" / exp_id
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    t_total_start = time.perf_counter()
    t_warm_start = time.perf_counter()
    _ = step_flow(a0).block_until_ready()
    _ = step_std(a0).block_until_ready()
    t_warmup = time.perf_counter() - t_warm_start

    seed_rows: dict[int, list[dict[str, Any]]] = {}
    seed_summaries: list[dict[str, Any]] = []
    primary_res: dict[str, Any] | None = None
    for s in seeds:
        res = run_seed(
            s, h, w, step_flow, step_std, args.maint_steps, args.recover_steps, args.init_noise,
            keep_states=(s == primary),
        )
        seed_rows[s] = res["rows"]
        seed_summaries.append(res["summary"])
        ss = res["summary"]
        print(
            f"[seed {s}] merr_p2={ss['flow_phase2_max_mass_rel_err']:.2e} "
            f"net_p1={ss['flow_p1_net_disp_px']:.2f}px net_p2={ss['flow_p2_net_disp_px']:.2f}px "
            f"ncomp_end={ss['flow_ncomp_t_end']} lfrac_end={ss['flow_largest_frac_t_end']:.3f} "
            f"sim {ss['flow_sim_t_lesion']:.3f}->{ss['flow_sim_t_end']:.3f}"
        )
        if s == primary:
            primary_res = res
    assert primary_res is not None

    # Figures (primary seed: time series, snapshots, GIF; all seeds: multi-seed summary)
    ts_fig_path = fig_dir / f"flow_lenia_timeseries_{exp_id}.png"
    snap_fig_path = fig_dir / f"flow_lenia_snapshots_{exp_id}.png"
    ms_fig_path = fig_dir / f"flow_lenia_multiseed_{exp_id}.png"
    gif_path = fig_dir / f"flow_lenia_animation_{exp_id}.gif"

    save_timeseries_figure(primary_res["rows"], lesion_step, f"{exp_id} (seed {primary})", git_commit, ts_fig_path)
    save_snapshots_figure(
        primary_res["snaps_flow"], primary_res["snaps_std"], primary_res["snap_steps"], f"{exp_id} (seed {primary})", snap_fig_path
    )
    save_multiseed_figure(seed_rows, lesion_step, exp_id, git_commit, ms_fig_path)

    total_steps = args.maint_steps + args.recover_steps
    gif_frames: list[Image.Image] = []
    for step in range(total_steps):
        if step % 5 == 0 or step in (lesion_step - 1, lesion_step, lesion_step + 1, total_steps - 1):
            gif_frames.append(
                make_side_by_side_frame(primary_res["flow_states"][step], primary_res["std_states"][step], step, lesion_step)
            )
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=60, loop=0)
    primary_res["flow_states"].clear()
    primary_res["std_states"].clear()

    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        all_rows = [r for s in seeds for r in seed_rows[s]]
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    t_total = time.perf_counter() - t_total_start
    vram = get_jax_vram_mb()
    smi_used = query_nvidia_smi_used_mb()

    def agg(key: str) -> dict[str, float]:
        return {k: float(f"{v:.4g}") for k, v in mean_sd([ss[key] for ss in seed_summaries]).items()}

    n_repaired = sum(1 for ss in seed_summaries if ss["flow_shape_repaired"])
    n_single = sum(1 for ss in seed_summaries if ss["flow_ncomp_t_end"] == 1)
    summary = {
        "exp_id": exp_id,
        "git_commit": git_commit,
        "seeds": seeds,
        "primary_seed": primary,
        "init_noise": args.init_noise,
        "grid_size": args.grid_size,
        "jax_version": jax.__version__,
        "gpu_deterministic_ops_requested": DETERMINISTIC,
        "intact_updates_after_branch": args.recover_steps - 1,
        "maint_steps": args.maint_steps,
        "recover_steps": args.recover_steps,
        "dtype": "float32",
        "tf32_disabled": True,
        "jax_peak_vram_mb": round(vram["peak_bytes_in_use_mb"], 2),
        "jax_pool_vram_mb": round(vram["pool_bytes_mb"], 2),
        "nvidia_smi_used_mb": smi_used,
        "duration_warmup_sec": round(t_warmup, 3),
        "duration_total_sec": round(t_total, 3),
        "flow_lenia_across_seeds": {
            "phase1_max_mass_rel_err": agg("flow_phase1_max_mass_rel_err"),
            "phase2_max_mass_rel_err": agg("flow_phase2_max_mass_rel_err"),
            "p1_net_disp_px_t50_to_lesion": agg("flow_p1_net_disp_px"),
            "p1_straightness": agg("flow_p1_straightness"),
            "p2_net_disp_px_lesion50_to_end": agg("flow_p2_net_disp_px"),
            "p2_straightness": agg("flow_p2_straightness"),
            "ncomp_t_end": agg("flow_ncomp_t_end"),
            "largest_frac_t_pre": agg("flow_largest_frac_t_pre"),
            "largest_frac_t_end": agg("flow_largest_frac_t_end"),
            "sim_t_lesion": agg("flow_sim_t_lesion"),
            "sim_t_end": agg("flow_sim_t_end"),
            "sim_t_end_intact": agg("flow_sim_t_end_intact"),
            "sim_end_lesion_minus_intact": agg("flow_sim_end_lesion_minus_intact"),
            "n_seeds_single_component_at_end": n_single,
            "n_seeds_shape_repaired": n_repaired,
        },
        "standard_lenia_across_seeds": {
            "mass_ratio_t_pre": agg("std_mass_ratio_t_pre"),
            "ncomp_t_pre": agg("std_ncomp_t_pre"),
            "largest_frac_t_pre": agg("std_largest_frac_t_pre"),
            "sim_t_end": agg("std_sim_t_end"),
        },
        "per_seed": seed_summaries,
        "artifacts": {
            "timeseries_png": str(ts_fig_path),
            "snapshots_png": str(snap_fig_path),
            "multiseed_png": str(ms_fig_path),
            "animation_gif": str(gif_path),
            "metrics_csv": str(run_dir / "metrics.csv"),
        },
    }

    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fl = summary["flow_lenia_across_seeds"]
    registry_path = repo_root / "runs" / "registry.csv"
    ts = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    notes = (
        f"n_seeds={len(seeds)};init_noise={args.init_noise};"
        f"flow_merr_p2_max={fl['phase2_max_mass_rel_err']['max']:.2e};"
        f"p1_net_disp={fl['p1_net_disp_px_t50_to_lesion']['mean']:.2f}px;"
        f"single_comp_end={n_single}/{len(seeds)};"
        f"shape_repaired={n_repaired}/{len(seeds)};"
        f"sim_end={fl['sim_t_end']['mean']:.3f};"
        f"fig={ms_fig_path.relative_to(repo_root)}"
    )
    with registry_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                exp_id,
                ts,
                git_commit,
                "exp02_flow_lenia_jax",
                "ok",
                f"{','.join(str(s) for s in seeds)}(n={len(seeds)})",
                "float32",
                "true",
                f"{vram['peak_bytes_in_use_mb']:.2f}",
                f"{t_total:.2f}",
                notes,
            ]
        )

    print("\n=== EXPERIMENT 2 SUMMARY (across seeds) ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_seed"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
