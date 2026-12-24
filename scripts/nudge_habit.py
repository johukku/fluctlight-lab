"""How far do averages of experiment 23B move when rounding sends single lives another way? Made after the confirmation; nothing is judged by it.

The first units of the confirmation live again as they were, and once more with the sharpness of every choice changed by one
part in a million. A test in which no life changes says nothing, so the share of changed lives is part of the answer.
"""
import argparse
import csv
import datetime as dt
import json
import time

import jax
import numpy as np

import exp23 as e

WAYS = ("R90|UU", "R90|UN", "R90|NN", "R90|NU", "R90 stop|UN", "R90 stop|NU", "R90 hungry|NN", "R90 hungry|UN", "R90 reads|NU")
SIZE = 1e-6


def lives(n, size):
    ways = [w | dict(gain=w["gain"]*(1+size)) for w in map(e.WAYS["switch"](None).get, WAYS)]
    out = []
    for i in range(0, n, e.BATCH):
        r = e.live(e.BASE["switch"][2]*10**6+np.arange(i, i+e.BATCH), ways, ())[3]
        out.append((r["food"].astype(float).sum(-1)/8-r["fee"].astype(float).sum(-1), r["alive"].sum(-1), e.chance_of_paying(r["pay"])[..., -1]))
    return [np.concatenate(v) for v in zip(*out)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", type=int, default=512)
    parser.add_argument("--dry-run", action="store_true", help="one block; prints and saves nothing")
    o = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    e.require(o.dry_run or not e.git("status", "--porcelain", "--", ".", ":(exclude)runs"), "commit before run")
    n, now, begun = e.BATCH if o.dry_run else o.units, dt.datetime.now().astimezone(), time.perf_counter()
    (net, last, q), (net2, last2, q2) = lives(n, 0.), lives(n, SIZE)
    if not o.dry_run:                                        # the undisturbed lives must be the archived ones
        with np.load(e.ARCHIVE/"switch/confirm/units.npz") as f:
            at = [list(f["names"]).index(k) for k in WAYS]
            e.require(np.array_equal(f["food"][:n][:, :, at]/8-f["fee"][:n][:, :, at]/16, net) and np.array_equal(f["last"][:n][:, :, at], last), "not the archived lives")
    rows = {}
    for j, k in enumerate(WAYS):
        d, c = (net2-net)[:, :, j].mean(1), (q2-q)[:, :, j].mean(1)
        rows[k] = dict(changed=float((net2 != net)[:, :, j].mean()), other_last_day=float((last2 != last)[:, :, j].mean()), net=float(net[:, :, j].mean()),
                       net_moves=float(d.mean()), net_moves_se=float(d.std(ddof=1)/n**.5), chance_moves=float(c.mean()), chance_moves_se=float(c.std(ddof=1)/n**.5))
        print(f"{k:14s} changed {rows[k]['changed']:.3f}  net {rows[k]['net']:.2f} moves {rows[k]['net_moves']:+.3f} (se {rows[k]['net_moves_se']:.3f})  chance moves {rows[k]['chance_moves']:+.1e}")
    vram, seconds = round(jax.devices()[0].memory_stats()["peak_bytes_in_use"]/2**20, 2), round(time.perf_counter()-begun, 2)
    print("lives", net.shape, "seconds", seconds, "peak MiB", vram)
    if o.dry_run:
        return
    eid, sha, path = now.strftime("exp23nudge_check_%Y%m%d_%H%M%S"), e.git("rev-parse", "HEAD"), "docs/results/checking-habit/confirm/nudge.json"
    (e.ROOT/path).write_text(json.dumps(dict(exp_id=eid, git_commit=sha, timestamp=now.isoformat(timespec="seconds"), units=n, size=SIZE, changed_value="gain (sharpness of every choice)",
                                             dtype="float32", tf32_disabled=True, peak_vram_mib=vram, duration_sec=seconds, rows=rows), indent=1)+"\n")
    with (e.ROOT/"runs/registry.csv").open("a", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerow([eid, now.isoformat(timespec="seconds"), sha[:7], "exp23nudge_jax", "ok", f"unit={e.BASE['switch'][2]*10**6}+i (N={n})",
                                                          "float32", True, vram, seconds, f"check_after_confirmation;summary={path}"])


if __name__ == "__main__":
    main()
