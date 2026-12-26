"""Exploration, nothing judged: why does charging at once (I) protect so little when a point reaches far back (experiment 25G, trace .95)?

Two candidates. Incentive: with a long trace the loss at the erasing and the gains of learning again cancel, so little is left to learn from; this much is in
the averages (docs/results/forgetting/explored/averages_patience.txt). Noise: every point is also credited to some twenty earlier answers that did
not earn it, so habits wander. Learning four times more slowly through a life four times as long leaves the average path as it is and makes the wandering
smaller. Lives of 25G at the usual pace and slowed down; other seeds than any part. --slower: once more at a sixteenth of the pace, for I alone,
with the float64 reference on the CPU, because over 24,576 slots the ledger of points is rounded more than its check allows in float32.
Run on Linux via scripts/run_jax.sh.
"""
import argparse

import jax
import numpy as np

import exp25 as e
from exp20 import stack

m, N, SLOW = e.m, 1024, 4


def ways(slow, who):
    return {f"{n} {left}": m.way(task=m.FREE, reset=1, left=left, pace=m.reach(.8)/m.reach(left)/slow, points=e.PAY.get(n, m.GAIN), beta=0. if n == "off" else .5) for left in (.8, .95) for n in who}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="16 units, slots as in the run; prints peak VRAM")
    parser.add_argument("--slower", action="store_true")
    o = parser.parse_args()
    dry, who, speeds = o.dry_run, ("I",) if o.slower else ("G", "D", "I", "off"), (16,) if o.slower else (1, SLOW)
    jax.config.update("jax_default_matmul_precision", "highest")
    n, bar = 16 if dry else N, lambda x: f"{x.mean():.3f}+-{1.96*x.std(ddof=1)/len(x)**.5:.3f}"
    kept = {}
    for slow in speeds:
        slots, lives, got = 1536*slow, ways(slow, who), []
        size = 256 if o.slower else 64
        for i in range(0, n, size):
            z = stack([e.tape(925_100_000+u, slots, 1) for u in range(i, min(i+size, n))])
            if o.slower:
                q, shape = e.follow(z, list(lives.values()), size), (len(z["rule"]), len(lives))
                assert q["alive"].all()
                r = {k: v.reshape(*shape, *v.shape[1:]) for k, v in dict(e_late=q["e"][:, slots//2:].mean(1), late=q["chance"][:, slots//2:].mean(1), end=q["chance"][:, -1]).items()}
            else:
                r = e.go(z, m.stack(list(lives.values())))[0]
                e.inspect(r, list(lives.values()), list(lives))
            got.append({k: r[k] for k in ("e_late", "late", "end")})
        kept[slow] = {k: np.concatenate([g[k] for g in got]).astype(float) for k in got[0]}
        for j, name in enumerate(lives):
            r = kept[slow]
            print(f"pace 1/{slow}, {slots} slots, {name:8s} error {bar(r['e_late'][:, j, 0])}; chance of a lesson {bar(r['late'][:, j, 0, 0])} erasing {bar(r['late'][:, j, 0, 1])}; "
                  f"units with a chance above 0.9 of one answer at the end {(r['end'][:, j, 0].max(-1) > .9).mean():.3f}", flush=True)
    for name in [w for w in who if w != "off"]:
        a, b = (list(ways(1, who)).index(f"{name} {v}") for v in (.95, .8))
        print(f"{name}: error, trace .95 - .8: " + "; ".join(f"pace 1/{s} {bar(kept[s]['e_late'][:, a, 0]-kept[s]['e_late'][:, b, 0])}" for s in kept))
    print(f"{n} units, seeds 925100000+i, "+("float64 on the CPU" if o.slower else f"peak MiB {jax.devices()[0].memory_stats()['peak_bytes_in_use']/2**20:.0f}"))
