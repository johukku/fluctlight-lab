"""Exploration for advice only, nothing judged: what if the point also counts what the world spoiled?

gain       the point of experiment 24: held-out loss before minus after this lesson. What was spoiled in between is not counted.
balance    held-out loss after the last lesson on this number minus after this one. What was spoiled is taken away.
size       the size of that difference, whatever its sign.
Two worlds, as in 24E and 24C: the right place turns round with chance 1/16 at every choice; or the left place, known beforehand, turns round once
after choice 128. The body and the habits are those of experiment 24, so the lines of `gain` should repeat its numbers within the noise.
NumPy, float64. Seeds outside every range of the lab's runs (924,000,000 + number).
"""
import argparse

import numpy as np

WAYS = ("gain", "balance", "size")
drive = lambda b: np.maximum(0, 1-b/10)**2


def tape(seed, n, turns):
    g = np.random.default_rng(seed)
    pm = lambda x: np.where(x, -1., 1.)
    return dict(rule=pm(g.random((n, 2, 4)) < .5), gumbel=g.gumbel(size=(n, turns, 4)), number=g.integers(0, 4, (n, turns, 3)), slip=pm(g.random((n, turns, 2, 2)) < .1),
                coin=pm(g.random((n, turns, 2)) < .5), early=pm(g.random((n, 4, 8)) < .1), test=pm(g.random((n, 4)) < .1), turn=g.random((n, turns)) < 1/16,
                early_coin=pm(g.random((n, 4, 8)) < .5), test_coin=pm(g.random((n, 4)) < .5))


def live(body, reserve, meal, cost):
    """What is missing below 1 comes from the reserve. Nobody comes near 10 or near death here."""
    b = body+meal-cost
    need = np.clip(1-b, 0, reserve)
    return b+need, reserve-need


def lives(z, way, world, beta, alpha):
    n, turns = z["turn"].shape
    unit, rule = np.arange(n), z["rule"].copy()
    w, trace, usual, body, reserve = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros(n), np.full(n, 6.), np.full(n, 2.)
    theta, last = np.zeros((n, 3, 4)), np.ones((n, 3, 4))          # last: held-out loss after the last lesson; 1 if there was none
    if world == "once":
        for i in range(8):
            theta[:, 0] += .25*(rule[:, 0]*z["early"][:, :, i]-theta[:, 0])
            theta[:, 2] += .25*(z["early_coin"][:, :, i]-theta[:, 2])
        last[:, 0], last[:, 2] = (rule[:, 0]*z["test"]-theta[:, 0])**2, (z["test_coin"]-theta[:, 2])**2
    p_, wrong = np.empty((n, turns, 4)), np.empty((n, turns, 2))
    for t in range(turns):
        if world == "turning":
            rule[:, 1] *= np.where(z["turn"][:, t], -1, 1)[:, None]
        elif t == 128:
            rule[:, 0] *= -1
        p = np.exp(w-w.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        chosen = np.argmax(w+z["gumbel"][:, t], 1)
        after, reserve = live(body, reserve, 0, .5625)
        signal = drive(body)-drive(after)-usual
        trace = .8*trace-p
        trace[unit, chosen] += 1
        w, usual = np.clip((1-alpha)*w+1.5*signal[:, None]*trace, -16, 16), usual+.1*signal
        paid, place = chosen < 3, np.minimum(chosen, 2)
        side, k = np.minimum(place, 1), z["number"][unit, t, place]
        v, x = (np.where(place < 2, rule[unit, side, k]*z["slip"][unit, t, side, i], z["coin"][:, t, i]) for i in (0, 1))
        old = theta[unit, place, k]
        new = old+.25*(x-old)
        point = (v-old)**2-(v-new)**2 if way == "gain" else last[unit, place, k]-(v-new)**2
        point = np.where(paid, (np.abs(point) if way == "size" else point)/3, 0)
        theta[unit, place, k], last[unit, place, k] = np.where(paid, new, old), np.where(paid, (v-new)**2, last[unit, place, k])
        fed, reserve = live(after, reserve, 1.125, .5625+paid/32)
        signal = drive(after)-drive(fed)+beta*point-usual
        body, trace = fed, .8*trace
        w, usual = np.clip((1-alpha)*w+1.5*signal[:, None]*trace, -16, 16), usual+.1*signal
        p_[:, t], wrong[:, t] = p, ((theta[:, :2]-.8*rule)**2).mean(2)
    return p_, wrong


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", type=int, default=4096)
    parser.add_argument("--dry-run", action="store_true", help="64 units")
    o = parser.parse_args()
    n = 64 if o.dry_run else o.units
    z, bar = tape(924_000_024, n, 192), lambda x: f"{x.mean():.3f}+-{1.96*x.std(ddof=1)/n**.5:.3f}"
    print(f"{n} units, seed 924000024")
    for beta, alpha in ((.5, 0.), (.5, .01), (2., 0.), (2., .01)):
        for way in WAYS:
            p, wrong = lives(z, way, "turning", beta, alpha)
            late = p[:, 96:].mean(1)
            q, miss = lives(z, way, "once", beta, alpha)
            print(f"beta {beta} alpha {alpha} {way:8s} turning place, 97-192: lasting {bar(late[:, 0])} turning {bar(late[:, 1])} coin {bar(late[:, 2])}; its error {bar(wrong[:, 96:, 1].mean(1))}"
                  f" | turned round once: known side 81-128 {bar(q[:, 80:128, 0].mean(1))} 145-192 {bar(q[:, 144:, 0].mean(1))}, its error after 192 {bar(miss[:, -1, 0])}", flush=True)
