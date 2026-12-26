"""Exploration, nothing judged: what makes `balance` (experiment 24, explore_worsening.py) stay away from a place whose rule has turned round?

balance = gain + what is added when the loss after the last lesson, on the old test example, takes the place of the loss before this lesson, on the new one.
That addition has two parts, told apart here with the true rule, which only the researcher knows:
world      the forecast became wrong because the rule changed since the last lesson
jitter     the rest: two test examples of the same rule differ; zero on average
The same worlds, body and habits as explore_worsening.py, whose ways `gain` and `balance` are run again; other seed. NumPy, float64.
"""
import argparse

import numpy as np

from explore_worsening import drive, live, tape

WAYS = ("gain", "balance", "world", "jitter")


def lives(z, way, world, beta, alpha):
    n, turns = z["turn"].shape
    unit, rule = np.arange(n), z["rule"].copy()
    w, trace, usual, body, reserve = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros(n), np.full(n, 6.), np.full(n, 2.)
    theta, last, then = np.zeros((n, 3, 4)), np.ones((n, 3, 4)), rule.copy()       # then: the rule at the last lesson
    if world == "once":
        for i in range(8):
            theta[:, 0] += .25*(rule[:, 0]*z["early"][:, :, i]-theta[:, 0])
            theta[:, 2] += .25*(z["early_coin"][:, :, i]-theta[:, 2])
        last[:, 0], last[:, 2] = (rule[:, 0]*z["test"]-theta[:, 0])**2, (z["test_coin"]-theta[:, 2])**2
    p_, wrong = np.empty((n, turns, 4)), np.empty((n, turns, 2))
    added = np.zeros(2)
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
        gain = (v-old)**2-(v-new)**2
        extra = last[unit, place, k]-(v-old)**2
        changed = np.where(place < 2, (old-.8*then[unit, side, k])**2-(old-.8*rule[unit, side, k])**2, 0)
        point = np.where(paid, (gain+dict(gain=0, balance=extra, world=changed, jitter=extra-changed)[way])/3, 0)
        added += np.array([(changed*paid).sum(), ((extra-changed)*paid).sum()])/3/n
        theta[unit, place, k], last[unit, place, k] = np.where(paid, new, old), np.where(paid, (v-new)**2, last[unit, place, k])
        lawful = paid & (place < 2)
        then[unit[lawful], side[lawful], k[lawful]] = rule[unit[lawful], side[lawful], k[lawful]]
        fed, reserve = live(after, reserve, 1.125, .5625+paid/32)
        signal = drive(after)-drive(fed)+beta*point-usual
        body, trace = fed, .8*trace
        w, usual = np.clip((1-alpha)*w+1.5*signal[:, None]*trace, -16, 16), usual+.1*signal
        p_[:, t], wrong[:, t] = p, ((theta[:, :2]-.8*rule)**2).mean(2)
    return p_, wrong, added


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="64 units")
    n = 64 if parser.parse_args().dry_run else 4096
    z, bar = tape(925_000_025, n, 192), lambda x: f"{x.mean():.3f}+-{1.96*x.std(ddof=1)/n**.5:.3f}"
    print(f"{n} units, seed 925000025; sums over life of what the world and the jitter would add")
    for beta, alpha in ((.5, 0.), (2., 0.), (.5, .01)):
        for way in WAYS:
            p, wrong, _ = lives(z, way, "turning", beta, alpha)
            late = p[:, 96:].mean(1)
            q, miss, added = lives(z, way, "once", beta, alpha)
            print(f"beta {beta} alpha {alpha} {way:8s} turning place, 97-192: lasting {bar(late[:, 0])} turning {bar(late[:, 1])} coin {bar(late[:, 2])}; its error {bar(wrong[:, 96:, 1].mean(1))}"
                  f" | turned round once: known side 81-128 {bar(q[:, 80:128, 0].mean(1))} 145-192 {bar(q[:, 144:, 0].mean(1))}, its error after 192 {bar(miss[:, -1, 0])}; added {added[0]:+.3f} {added[1]:+.3f}", flush=True)
