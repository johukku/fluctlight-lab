#!/usr/bin/env python3
"""Stage 0-2 / Experiment 2: Flow-Lenia (JAX) vs Standard Lenia.

Demonstrates:
1. Strict mass-conserving advection via square-kernel Reintegration Tracking (Plantec et al., 2023)
   in strict IEEE FP32 (TF32 disabled), with zero external reward.
2. Autonomous pattern maintenance & locomotion (Steps 0-199), followed by a 30% local mass
   lesion at Step 200 and 300-step self-repair / re-stabilization (Steps 200-499).
3. Direct ablation against non-mass-conserving Standard Lenia on the identical grid, kernels,
   growth functions, initial state, and Step-200 lesion.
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
from PIL import Image, ImageDraw
from scipy.ndimage import rotate as nd_rotate

if os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") != "false":
    print(
        "[ERROR] XLA_PYTHON_CLIENT_PREALLOCATE must be 'false'. "
        "Run via ~/research/fluctlight-lab/scripts/run_jax.sh",
        file=sys.stderr,
    )
    sys.exit(1)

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


def make_initial_state(h: int, w: int, seed: int) -> jax.Array:
    """Create asymmetric 2-channel initial organism (tail=ch0, head=ch1) in float32."""
    key = jax.random.PRNGKey(seed)
    yy, xx = jnp.meshgrid(
        jnp.arange(h, dtype=jnp.float32) - h / 2.0,
        jnp.arange(w, dtype=jnp.float32) - w / 2.0,
        indexing="ij",
    )
    noise = jax.random.uniform(key, (2, h, w), minval=0.95, maxval=1.05, dtype=jnp.float32)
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
            ["git", "-C", str(repo_root), "status", "--porcelain"],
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

    # Panel B: Spatial Entropy
    ax = axes[0, 1]
    ax.plot(steps, [r["flow_entropy"] for r in rows], color=c_blue, lw=2.0, label="Flow-Lenia")
    ax.plot(steps, [r["std_entropy"] for r in rows], color=c_orange, lw=1.8, ls="--", label="Standard Lenia")
    ax.axvline(lesion_step, color=c_red, ls="--", lw=1.2)
    ax.set_title("B. Spatial Entropy (Pattern Localization)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Entropy (nats, lower = more localized)")
    ax.legend(loc="best", fontsize=8)

    # Panel C: COM Velocity
    ax = axes[1, 0]
    ax.plot(steps, [r["flow_speed"] for r in rows], color=c_blue, lw=1.8, label="Flow-Lenia")
    ax.plot(steps, [r["std_speed"] for r in rows], color=c_orange, lw=1.5, ls="--", alpha=0.85, label="Standard Lenia")
    ax.axvline(lesion_step, color=c_red, ls="--", lw=1.2)
    ax.set_title("C. Center-of-Mass Speed (Autonomous Locomotion)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("COM Speed (px/step)")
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
    fig.suptitle(f"Morphological Self-Repair Snapshots - {exp_id}", fontsize=12.5, fontweight="bold")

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0-2: Flow-Lenia (JAX) vs Standard Lenia")
    parser.add_argument("--dry-run", action="store_true", help="Run minimal check with 0 bytes written to disk.")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--maint-steps", type=int, default=200)
    parser.add_argument("--recover-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-id", type=str, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    assert jax.devices()[0].platform == "gpu", f"Expected GPU, got {jax.devices()[0].platform}"
    git_commit = get_git_commit(repo_root)

    h = w = args.grid_size
    a0 = make_initial_state(h, w, args.seed)
    k_self, k_cross, step_flow, step_std = build_step_fns(h, w)

    print("=== Flow-Lenia Model Shapes & Dtypes (strict FP32 / highest) ===")
    print(f"A: {tuple(a0.shape)} ({a0.dtype})")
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
        vram = get_jax_vram_mb()
        smi = query_nvidia_smi_used_mb()
        print(
            f"[DRY-RUN PASS] warmup_1step={t_warm:.3f}s | steady_5steps={t_steady:.4f}s "
            f"({t_steady / 5.0 * 1000.0:.2f} ms/step)"
        )
        print(f"Mass rel err (6 steps): Flow-Lenia={err_f:.3e} | Standard Lenia={err_l:.3e}")
        print(
            f"VRAM: jax_peak={vram['peak_bytes_in_use_mb']:.2f} MB, "
            f"jax_pool={vram['pool_bytes_mb']:.2f} MB, nvidia_smi_used={smi} MB"
        )
        print("[DRY-RUN] Persistent disk writes: 0 bytes.")
        return 0

    total_steps = args.maint_steps + args.recover_steps
    lesion_step = args.maint_steps
    snap_steps = [lesion_step - 1, lesion_step, lesion_step + 60, total_steps - 1]

    exp_id = args.exp_id or f"exp02_flow_lenia_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = repo_root / "runs" / exp_id
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # JIT warmup (timed separately)
    t_total_start = time.perf_counter()
    t_warm_start = time.perf_counter()
    _ = step_flow(a0).block_until_ready()
    _ = step_std(a0).block_until_ready()
    t_warmup = time.perf_counter() - t_warm_start

    t_sim_start = time.perf_counter()
    af = a0
    al = a0
    m0 = float(jnp.sum(a0))

    flow_states: list[np.ndarray] = []
    std_states: list[np.ndarray] = []
    snaps_flow: dict[int, np.ndarray] = {}
    snaps_std: dict[int, np.ndarray] = {}

    m_flow_post0 = 0.0
    m_std_post0 = 0.0

    for step in range(total_steps):
        if step == lesion_step:
            af = apply_30pct_local_lesion(af, frac=0.30)
            al = apply_30pct_local_lesion(al, frac=0.30)
            m_flow_post0 = float(jnp.sum(af))
            m_std_post0 = float(jnp.sum(al))
        elif step > 0:
            af = step_flow(af)
            al = step_std(al)

        af_np = np.asarray(af.block_until_ready(), dtype=np.float32)
        al_np = np.asarray(al.block_until_ready(), dtype=np.float32)
        assert np.all(np.isfinite(af_np)) and np.all(np.isfinite(al_np)), f"Non-finite at step {step}"

        flow_states.append(af_np)
        std_states.append(al_np)
        if step in snap_steps:
            snaps_flow[step] = af_np.copy()
            snaps_std[step] = al_np.copy()

    t_sim = time.perf_counter() - t_sim_start

    # Precompute rotation-invariant reference templates at pre-lesion step (t=199)
    ref_flow_ffts, ref_flow_norms = precompute_rotated_ref_ffts(np.sum(snaps_flow[lesion_step - 1], axis=0), n_angles=24)
    ref_std_ffts, ref_std_norms = precompute_rotated_ref_ffts(np.sum(snaps_std[lesion_step - 1], axis=0), n_angles=24)

    rows: list[dict[str, Any]] = []
    prev_com_f = periodic_com(np.sum(flow_states[0], axis=0))
    prev_com_s = periodic_com(np.sum(std_states[0], axis=0))
    gif_frames: list[Image.Image] = []

    for step in range(total_steps):
        tot_f = np.sum(flow_states[step], axis=0)
        tot_s = np.sum(std_states[step], axis=0)

        mf = float(np.sum(tot_f))
        ms = float(np.sum(tot_s))
        ref_mf = m0 if step < lesion_step else m_flow_post0
        ref_ms = m0 if step < lesion_step else m_std_post0
        err_f = abs(mf - ref_mf) / max(ref_mf, EPS)
        err_s = abs(ms - ref_ms) / max(ref_ms, EPS)

        com_f = periodic_com(tot_f)
        com_s = periodic_com(tot_s)
        sp_f = 0.0 if step in (0, lesion_step) else periodic_dist(prev_com_f, com_f, h, w)
        sp_s = 0.0 if step in (0, lesion_step) else periodic_dist(prev_com_s, com_s, h, w)
        prev_com_f, prev_com_s = com_f, com_s

        # Evaluate morphological similarity at every 5 steps + key steps (interpolate visually or compute all 500)
        sim_f = morph_similarity_invar(tot_f, ref_flow_ffts, ref_flow_norms)
        sim_s = morph_similarity_invar(tot_s, ref_std_ffts, ref_std_norms)

        rows.append(
            {
                "step": step,
                "phase": "maintenance" if step < lesion_step else "recovery",
                "flow_mass": mf,
                "flow_mass_rel_err": err_f,
                "flow_entropy": spatial_entropy(tot_f),
                "flow_speed": sp_f,
                "flow_active_area": int(np.sum(tot_f > 0.05)),
                "flow_morph_sim": sim_f,
                "std_mass": ms,
                "std_mass_rel_err": err_s,
                "std_entropy": spatial_entropy(tot_s),
                "std_speed": sp_s,
                "std_active_area": int(np.sum(tot_s > 0.05)),
                "std_morph_sim": sim_s,
            }
        )

        if step % 5 == 0 or step in (lesion_step - 1, lesion_step, lesion_step + 1, total_steps - 1):
            gif_frames.append(make_side_by_side_frame(flow_states[step], std_states[step], step, lesion_step))

    # Save figures & GIF
    ts_fig_path = fig_dir / f"flow_lenia_timeseries_{exp_id}.png"
    snap_fig_path = fig_dir / f"flow_lenia_snapshots_{exp_id}.png"
    gif_path = fig_dir / f"flow_lenia_animation_{exp_id}.gif"

    save_timeseries_figure(rows, lesion_step, exp_id, git_commit, ts_fig_path)
    save_snapshots_figure(snaps_flow, snaps_std, snap_steps, exp_id, snap_fig_path)
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=60,
        loop=0,
    )

    # Save CSV
    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    t_total = time.perf_counter() - t_total_start
    vram = get_jax_vram_mb()
    smi_used = query_nvidia_smi_used_mb()

    p1 = rows[:lesion_step]
    p2 = rows[lesion_step:]

    summary = {
        "exp_id": exp_id,
        "git_commit": git_commit,
        "seed": args.seed,
        "grid_size": args.grid_size,
        "maint_steps": args.maint_steps,
        "recover_steps": args.recover_steps,
        "dtype": "float32",
        "tf32_disabled": True,
        "jax_peak_vram_mb": round(vram["peak_bytes_in_use_mb"], 2),
        "jax_pool_vram_mb": round(vram["pool_bytes_mb"], 2),
        "nvidia_smi_used_mb": smi_used,
        "duration_warmup_sec": round(t_warmup, 3),
        "duration_sim_sec": round(t_sim, 3),
        "duration_total_sec": round(t_total, 3),
        "flow_lenia": {
            "initial_mass": round(m0, 4),
            "phase1_max_mass_rel_err": float(f"{max(r['flow_mass_rel_err'] for r in p1):.3e}"),
            "phase2_post_lesion_mass": round(m_flow_post0, 4),
            "phase2_mass_retained_pct": round(m_flow_post0 / m0 * 100.0, 2),
            "phase2_max_mass_rel_err": float(f"{max(r['flow_mass_rel_err'] for r in p2):.3e}"),
            "phase1_entropy_t199": round(rows[lesion_step - 1]["flow_entropy"], 4),
            "phase2_entropy_t499": round(rows[-1]["flow_entropy"], 4),
            "phase1_mean_speed_px": round(float(np.mean([r["flow_speed"] for r in p1[50:]])), 4),
            "phase2_mean_speed_px": round(float(np.mean([r["flow_speed"] for r in p2[50:]])), 4),
            "active_area_t199": rows[lesion_step - 1]["flow_active_area"],
            "active_area_t200": rows[lesion_step]["flow_active_area"],
            "active_area_t499": rows[-1]["flow_active_area"],
            "morph_sim_t200_imm": round(rows[lesion_step]["flow_morph_sim"], 4),
            "morph_sim_t260_mid": round(rows[lesion_step + 60]["flow_morph_sim"], 4),
            "morph_sim_t499_end": round(rows[-1]["flow_morph_sim"], 4),
            "morph_sim_peak_recovery": round(max(r["flow_morph_sim"] for r in p2[10:]), 4),
        },
        "standard_lenia": {
            "phase1_mass_t199": round(rows[lesion_step - 1]["std_mass"], 4),
            "phase1_max_mass_rel_err": float(f"{max(r['std_mass_rel_err'] for r in p1):.3e}"),
            "phase2_mass_t499": round(rows[-1]["std_mass"], 4),
            "phase2_max_mass_rel_err": float(f"{max(r['std_mass_rel_err'] for r in p2):.3e}"),
            "phase1_entropy_t199": round(rows[lesion_step - 1]["std_entropy"], 4),
            "phase2_entropy_t499": round(rows[-1]["std_entropy"], 4),
            "phase1_mean_speed_px": round(float(np.mean([r["std_speed"] for r in p1[50:]])), 4),
            "phase2_mean_speed_px": round(float(np.mean([r["std_speed"] for r in p2[50:]])), 4),
            "active_area_t199": rows[lesion_step - 1]["std_active_area"],
            "active_area_t200": rows[lesion_step]["std_active_area"],
            "active_area_t499": rows[-1]["std_active_area"],
            "morph_sim_t200_imm": round(rows[lesion_step]["std_morph_sim"], 4),
            "morph_sim_t499_end": round(rows[-1]["std_morph_sim"], 4),
        },
        "artifacts": {
            "timeseries_png": str(ts_fig_path),
            "snapshots_png": str(snap_fig_path),
            "animation_gif": str(gif_path),
            "metrics_csv": str(run_dir / "metrics.csv"),
        },
    }

    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    registry_path = repo_root / "runs" / "registry.csv"
    ts = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    rel_ts_fig = ts_fig_path.relative_to(repo_root)
    rel_gif = gif_path.relative_to(repo_root)
    notes = (
        f"flow_merr_p1={summary['flow_lenia']['phase1_max_mass_rel_err']:.2e};"
        f"flow_merr_p2={summary['flow_lenia']['phase2_max_mass_rel_err']:.2e};"
        f"flow_sim_end={summary['flow_lenia']['morph_sim_t499_end']:.4f};"
        f"std_mass_end={summary['standard_lenia']['phase2_mass_t499']:.1f};"
        f"fig={rel_ts_fig};gif={rel_gif}"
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
                str(args.seed),
                "float32",
                "true",
                f"{vram['peak_bytes_in_use_mb']:.2f}",
                f"{t_total:.2f}",
                notes,
            ]
        )

    print("\n=== EXPERIMENT 2 SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
