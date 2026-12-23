"""Experiment 19 without sampling: every decision-relevant history, weighted by its probability.

With equal food the body and the physical reward never vary, so the gate weights depend only on
which of A and B is blank, the order of the visits and the noise products seen. That is
2 x 2 x 2 x 3^8 = 52,488 histories. Written after the review of experiment 19; NumPy only.
"""
import argparse
import itertools
import json

import numpy as np

from fluctlight.depth_reference import Lives, soft
from fluctlight.depth_stats import first_order

U, A, B = 0, 1, 2


def histories():
    """Gate path, noise product per room and probability. The noisy gate is A or B."""
    path, product, chance = [], [], []
    for noisy, first in itertools.product((A, B), (A, B)):
        for steps in itertools.product(((3-noisy, 0), (noisy, 1), (noisy, -1)), repeat=8):
            for s in (1, -1):
                a, b = (first, s if first == noisy else 0), (3-first, s if 3-first == noisy else 0)
                rooms = [(U, 1), a, b, *steps, (U, 1)]
                path.append([g for g, _ in rooms])
                product.append([y for _, y in rooms])
                chance.append(1/8*np.prod([.5 if g != noisy else .25 for g, _ in steps]))
    return np.array(path), np.array(product), np.array(chance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    dry = parser.parse_args().dry_run
    path, product, w = histories()
    print("histories", len(w), "total probability", w.sum(), "VRAM=0 MiB (CPU)")
    if dry:
        return
    n, i = len(w), np.arange(len(w))
    me, visits = Lives(n), np.zeros((n, 3))
    for t in range(12):
        g = path[:, t]
        noise = np.zeros((n, 4))
        noise[i, g], noise[:, 3] = 1e6, -1e6                    # assigned gate; the side never matters
        labels = np.zeros((n, 3))
        labels[i, g] = product[:, t]
        gain, point, active = me.room(np.ones(n), labels, noise, np.full((n, 3), 1.125), g, np.zeros(n, int))
        visits = .64*visits+np.eye(3)[g]
        if t < 11:
            me.learn(active, gain+.5*point)
    assert np.allclose(point, 7/48)
    off, on = me.copy(), me.copy()
    off.learn(active, gain)
    on.learn(active, gain+.5*point)
    p, d = soft(off.w[:, :3]), on.w[:, :3]-off.w[:, :3]
    change = soft(on.w[:, :3])-p
    guess = first_order(p, d)

    def lead(v):
        return (v[:, A]-v[:, B])/2
    real = lead(change)
    usable = np.abs(real) >= .001
    rules = dict(predict=lead(guess), update=lead(d), visits=lead(visits))
    # The update adds up to zero over the gates, which splits the forecast into two parts.
    pa, pb, pu = p[:, A], p[:, B], p[:, U]
    first = (d[:, A]-d[:, B])/4*((pa+pb)-(pa-pb)**2)
    second = -.75*d[:, U]*pu*(pa-pb)
    assert np.abs(first+second-rules["predict"]).max() < 1e-12
    out = dict(histories=n, score={k: float((w*usable*np.sign(v)*np.sign(real)).sum()) for k, v in rules.items()},
               usable=float(w[usable].sum()), mean_abs_delta=float((w*np.abs(real)).sum()),
               gain=float((w*real*np.sign(rules["predict"])).sum()*.01))
    split = np.sign(rules["predict"]) != np.sign(rules["update"])
    out["split"] = dict(histories=int(split.sum()), probability=float(w[split].sum()),
                        largest_delta=float(np.abs(real[split]).max()), usable=int((split & usable).sum()))
    between = (d[:, U]-d[:, A])*(d[:, U]-d[:, B]) < 0
    out["u_between"] = float(w[between].sum())
    # Same updates, stronger assumed habits: is a weak habit really the reason?
    for habit in ((.1, .8, .1), (.1, .1, .8), (.8, .1, .1), (.6, .3, .1)):
        q = np.broadcast_to(habit, p.shape)
        moved = lead(soft(np.log(q)+d)-q)
        apart = np.sign(lead(d)) != np.sign(moved)
        out["split_with_habit_U%g_A%g_B%g" % habit] = float(w[apart & (np.abs(moved) >= .001)].sum())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
