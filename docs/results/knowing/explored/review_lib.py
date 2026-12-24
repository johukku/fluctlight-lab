"""Reviewer's own runner: the project's draws and its float64 NumPy reference, on seeds 701000001+i only."""
import os
import sys
os.environ["JAX_PLATFORMS"] = "cpu"
import time
import numpy as np
import exp24 as e
from fluctlight import knowing_reference as ref
from fluctlight.models import knowing as m

BASE = 701_000_001
DRY = "--dry-run" in sys.argv


def size(n, block):
    """units and units per block; --dry-run: 8 and 4 (CPU only, no VRAM)"""
    if DRY:
        print("dry run: 8 units, CPU only, VRAM 0")
    return (8, 4) if DRY else (n, block)


def draws(n, start=0):
    seeds = BASE+start+np.arange(n)
    assert seeds.min() >= 701_000_001 and seeds.max() < 702_000_000
    return e.draw(seeds)


def lives(z, way, force=None):
    n = len(z["place"])
    how = {k: np.full(n, way[k], int if k in m.WHOLE else float) for k in m.WAY}
    return ref.lives(z, how, force)


def mean(x):
    x = np.asarray(x, float)
    return f"{x.mean():+.5f} +- {1.96*x.std(ddof=1)/len(x)**.5:.5f}"


def window(q, a, b):
    """mean chance [unit, 4] over choices a+1..b"""
    return q["p"][:, a:b].mean(1)
