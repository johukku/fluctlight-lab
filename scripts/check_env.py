#!/usr/bin/env python3
"""Verify GPU, strict FP32 (TF32 disabled), BF16, and VRAM behavior."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


def check_torch() -> None:
    import numpy as np
    import torch

    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA runtime version: {torch.version.cuda}")
    assert torch.cuda.is_available(), "CUDA is not available in PyTorch!"

    device_name = torch.cuda.get_device_name(0)
    print(f"GPU[0]: {device_name}")
    assert "3060 Ti" in device_name, f"Unexpected GPU: {device_name}"

    # Disable TF32 explicitly (PyTorch 2.9+ new API with fallback)
    matmul_backend = torch.backends.cuda.matmul
    cudnn_conv = getattr(torch.backends.cudnn, "conv", None)
    if hasattr(matmul_backend, "fp32_precision"):
        matmul_backend.fp32_precision = "ieee"
        if cudnn_conv is not None and hasattr(cudnn_conv, "fp32_precision"):
            cudnn_conv.fp32_precision = "ieee"
        tf32_api = 'fp32_precision="ieee"'
    else:
        matmul_backend.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        tf32_api = "allow_tf32=False"
    print(f"TF32 disabled via: {tf32_api}")

    torch.cuda.reset_peak_memory_stats(0)
    rng = np.random.default_rng(42)
    a_np = rng.standard_normal((1024, 1024), dtype=np.float32)
    b_np = rng.standard_normal((1024, 1024), dtype=np.float32)
    ref = a_np @ b_np

    a_gpu = torch.from_numpy(a_np).cuda()
    b_gpu = torch.from_numpy(b_np).cuda()
    with torch.inference_mode():
        c_fp32 = (a_gpu @ b_gpu).cpu().numpy()
        fp32_max_err = float(np.max(np.abs(c_fp32 - ref)))
        print(f"Strict FP32 1024x1024 matmul max_err vs NumPy: {fp32_max_err:.3e}")
        assert fp32_max_err < 1e-3, f"FP32 error too large: {fp32_max_err}"

        c_bf16 = a_gpu.to(torch.bfloat16) @ b_gpu.to(torch.bfloat16)
        torch.cuda.synchronize()
        assert torch.isfinite(c_bf16).all(), "BF16 output has non-finite values!"
        print(f"BF16 1024x1024 matmul ok: dtype={c_bf16.dtype}, shape={tuple(c_bf16.shape)}")

    peak_alloc_mb = torch.cuda.max_memory_allocated(0) / (1024**2)
    peak_res_mb = torch.cuda.max_memory_reserved(0) / (1024**2)
    print(f"Peak VRAM allocated: {peak_alloc_mb:.2f} MB, reserved: {peak_res_mb:.2f} MB")


def query_nvidia_smi_used_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def check_jax() -> None:
    prealloc = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "<unset>")
    print(f"XLA_PYTHON_CLIENT_PREALLOCATE={prealloc}")

    import jax
    import jax.numpy as jnp
    import numpy as np

    jax.config.update("jax_default_matmul_precision", "highest")
    print(f"JAX version: {jax.__version__}")
    print(f"Default backend: {jax.default_backend()}")
    devices = jax.devices()
    print(f"Devices: {devices}")
    assert jax.default_backend() == "gpu", f"Expected GPU backend, got {jax.default_backend()}"
    assert any("3060 Ti" in d.device_kind for d in devices), f"Unexpected devices: {devices}"

    rng = np.random.default_rng(42)
    a_np = rng.standard_normal((1024, 1024), dtype=np.float32)
    b_np = rng.standard_normal((1024, 1024), dtype=np.float32)
    ref = a_np @ b_np

    a_gpu = jnp.asarray(a_np)
    b_gpu = jnp.asarray(b_np)
    c_fp32 = np.asarray(jnp.matmul(a_gpu, b_gpu).block_until_ready())
    fp32_max_err = float(np.max(np.abs(c_fp32 - ref)))
    print(f"Strict FP32 (highest) 1024x1024 matmul max_err vs NumPy: {fp32_max_err:.3e}")
    assert fp32_max_err < 1e-3, f"FP32 error too large: {fp32_max_err}"

    c_bf16 = jnp.matmul(a_gpu.astype(jnp.bfloat16), b_gpu.astype(jnp.bfloat16)).block_until_ready()
    assert bool(jnp.all(jnp.isfinite(c_bf16))), "BF16 output has non-finite values!"
    print(f"BF16 1024x1024 matmul ok: dtype={c_bf16.dtype}, shape={c_bf16.shape}")

    mem_stats = devices[0].memory_stats() or {}
    bytes_in_use_mb = mem_stats.get("bytes_in_use", 0) / (1024**2)
    peak_bytes_mb = mem_stats.get("peak_bytes_in_use", 0) / (1024**2)
    pool_bytes_mb = mem_stats.get("pool_bytes", 0) / (1024**2)
    print(
        f"JAX memory_stats (MB): bytes_in_use={bytes_in_use_mb:.2f}, "
        f"peak_bytes_in_use={peak_bytes_mb:.2f}, pool_bytes={pool_bytes_mb:.2f}"
    )
    smi_used = query_nvidia_smi_used_mb()
    if smi_used is not None:
        print(f"nvidia-smi memory.used: {smi_used:.0f} MB")
    assert peak_bytes_mb < 2048.0, f"Unexpectedly high JAX peak VRAM: {peak_bytes_mb:.2f} MB"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Fluctlight Lab GPU environment.")
    parser.add_argument("--backend", choices=["torch", "jax"], required=True)
    args = parser.parse_args()
    if args.backend == "torch":
        check_torch()
    else:
        check_jax()
    print(f"[PASS] {args.backend} environment check succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
