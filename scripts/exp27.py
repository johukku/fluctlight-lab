"""Exp 27 preparatory entry point. Only a two-step engineering check is available."""
import argparse

import jax
import numpy as np

from fluctlight import return_stats
from fluctlight.models import forager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True,
                        help="Use a two-step forced tape only. No seed, stage or registry access.")
    parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", False)
    # god_experiment: true. A repeated action probes an eligible update at t=2.
    food = np.zeros((16, 16), np.float32)
    noise = np.zeros((2, 5), np.float32)
    noise[:, 1] = 100.
    split = np.array([True, False])
    result = jax.device_get(jax.jit(forager.return_arms)(food, noise, split))
    return_stats.check_tape(result, split)
    np.testing.assert_array_equal(result["action"], 1)
    if not result["progress"][1, 1] > 0:
        raise ValueError("The second step did not exercise positive progress")
    device = jax.devices()[0]
    stats = device.memory_stats() or {}
    peak = stats.get("peak_bytes_in_use")
    mib = 0 if device.platform == "cpu" else ("unavailable" if peak is None else peak / 2**20)
    print("god_experiment: true; two slots", device.platform, "actions", result["action"].shape,
          "components", result["components"].shape, "peak VRAM MiB", mib)


if __name__ == "__main__":
    main()
