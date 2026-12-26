"""Points raised by Astra's review of experiment 24, counted again from the saved records. NumPy only, no new lives.

Everything here was looked at AFTER the confirmation: windows, comparisons and intervals (95%, not corrected) describe, they do not judge.
The verdicts of experiment 24 stay as they were. The last two parts are sums over all outcomes of two examples, not data.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"docs/results/knowing"
GRAIN, FINE = 2**14, 65535


def load(part, file="units"):
    with np.load(ROOT/part/"confirm"/f"{file}.npz") as f:
        return {k: f[k] for k in f.files}


def show(name, x):
    n, m, sd = len(x), x.mean(), x.std(ddof=1)
    half = 1.96*sd/n**.5
    print(f"  {name}: {m:+.6f} +- {sd:.5f} [{m-half:+.5f}, {m+half:+.5f}]; units above/at/below zero {(x > 0).sum()}/{(x == 0).sum()}/{(x < 0).sum()} of {n}")


def windows():
    """How well known was the side that was unknown at birth, and how often was it chosen?"""
    print("H5, H7 and 24C: the side unknown at birth. Error after 80 / 96 / 128 choices | chance in 1-48, 81-128 (as planned), 97-128 (added after the review)")
    for part, lives in (("plain", ("own",)), ("fade", ("0.5 fades", "2 fades", "2 lasts"))):
        c = load(part, "curves")
        at = {str(k): i for i, k in enumerate(c["names"])}
        for n in lives:
            a, b = at[n+"|L"], at[n+"|R"]
            p, e = (c["p"][a, :, 1]+c["p"][b, :, 0])/2, (c["wrong"][a, :, 0, 1]+c["wrong"][b, :, 0, 0])/2
            print(f"  {part} {n}: {' '.join(f'{e[t-1]:.4f}' for t in (80, 96, 128))} | {' '.join(f'{100*p[i:j].mean():.2f}%' for i, j in ((0, 48), (80, 128), (96, 128)))}")


def schedules():
    """H8 as planned (two pairs who share a schedule), and the same four errors put in the other order (two pairs who share the examples)."""
    print("H8: whose schedule, whose examples")
    p = load("plain")
    x = p["wrong"][:, :, :, [str(v) for v in p["spans"]].index("1-128")].astype(float).mean(-1)/GRAIN
    row = {str(n): i for i, n in enumerate(p["names_wrong"])}
    who = [str(v) for v in p["learners"]]
    e = lambda life, learner: (x[:, row[life+"|L"], who.index(learner)]+x[:, row[life+"|R"], who.index(learner)])/2
    aa, b_on_a, bb, a_on_b = e("own", "self"), e("own", "borrowed"), e("own, b", "self"), e("own, b", "borrowed")       # examples _on_ schedule
    planned, swapped = ((b_on_a-aa)+(a_on_b-bb))/2, ((a_on_b-aa)+(b_on_a-bb))/2
    assert np.array_equal(planned, swapped)
    show("same examples, the schedule of the other - one's own (equal to H8 in every unit)", swapped)
    c = load("plain", "curves")
    at = {str(k): i for i, k in enumerate(c["names"])}
    d = sum(c["wrong"][at[f"{n}|{s}"], :, 1]-c["wrong"][at[f"{n}|{s}"], :, 0] for n in ("own", "own, b") for s in "LR").mean(-1)/4            # borrowed - self, [choice]
    print(f"  mean difference in error after 8 / 48 / 128 / 192 choices: {' '.join(f'{d[t-1]:+.5f}' for t in (8, 48, 128, 192))}")
    print(f"  so the sum of E[pD] over choices 9-192 was {(d[7]-d[191])*64/7:+.4f}: seen here, not derived")


def lessons():
    print("24B: as many lessons on both sides, one of them by coin")
    k = load("known")
    row = {str(n): i for i, n in enumerate(k["names_p"])}
    p = k["p"][:, :, 0].astype(float)/FINE                                          # choices 1-48
    gap = lambda n: sum(p[:, row[f"{n}|{s}"], 1-i]-p[:, row[f"{n}|{s}"], i] for i, s in enumerate("LR"))/2
    show("unknown - known, with - without points", gap("coin")-gap("coin off"))


def same_moments():
    print("24D: the same moments of paying, a place at random - own choice of place (error of L and R, choices 1-192)")
    s = load("strength")
    who = {str(v): i for i, v in enumerate(s["learners"])}
    row = {str(n): i for i, n in enumerate(s["names_wrong"])}
    e = lambda n: s["wrong"][:, row[n], :, 0, 0].astype(float)/GRAIN
    for b in ("0", "0.5", "2", "8"):
        x = e(f"changing 0.0 {b}")
        show(f"beta {b}", x[:, who["anywhere"]]-x[:, who["self"]])
    share = {}
    for n in row:
        if n.startswith("changing") and len(n.split(" ")) == 3:
            m = e(n).mean(0)
            share[n] = (m[who["anywhere"]]-m[who["self"]])/(m[who["anywhere"]]-m[who["best"]])
    top = max(share, key=share.get)
    print(f"  largest share of what someone who sees the true error of that moment gets: {share[top]:.4f} at {top}, of {len(share)} settings. That is no upper limit for a whole life")
    print("24E: a rule that turns round with chance 1/16, choices 97-192, both places")
    t = load("turning")
    row, who = {str(n): i for i, n in enumerate(t["names_wrong"])}, {str(v): i for i, v in enumerate(t["learners"])}
    e = lambda n, l: t["wrong"][:, row[n], who[l], 0].astype(float)/GRAIN
    on, off = "0.5 lasts 1/16", "0 lasts 1/16"
    print("  error at the lasting / the turning place: own choice", e(on, "self").mean(0).round(4), "random place, same moments", e(on, "anywhere").mean(0).round(4), "without points", e(off, "self").mean(0).round(4))
    show("random place, same moments - own", (e(on, "anywhere")-e(on, "self")).mean(-1))
    show("without points - with (E6)", (e(off, "self")-e(on, "self")).mean(-1))


def outcomes(m):
    """Both examples and their chance."""
    return [(v, z, (1+v*m)*(1+z*m)/4) for v, z in itertools.product((1, -1), repeat=2)]


def better(v, old, new):
    return ((v-old)**2-(v-new)**2)/3


def sign_of_h8():
    """Does it follow that whoever earned the points knows more? One visit, then the response to the point."""
    print("Section 30 of the theory notes: is E[pD] > 0 a consequence? (sums over all outcomes)")
    for theta, m, answer, name in ((0., .8, lambda c: c, "response proportional to the point"), (.8, .8, lambda c: c, "response proportional to the point"),
                                   (.8, .8, lambda c: float(c > .1), "response only to points above 0.1")):
        rows = [(p, better(v, theta, theta+(z-theta)/4), (theta+(z-theta)/4-m)**2) for v, z, p in outcomes(m)]
        mean = sum(p*e for p, _, e in rows)
        print(f"  forecast {theta}, true {m}, {name}: E[response x (error of the other - own error)] = {sum(p*answer(c)*(mean-e) for p, c, e in rows):+.5f}")
    print("  the same point, another error: forecast 0, true 0.8, both examples +1:", round(better(1, 0, .25), 5), round((.25-.8)**2, 5), "| both -1:", round(better(-1, 0, -.25), 5), round((-.25-.8)**2, 5))
    print("  with a proportional response it is Var(error after the lesson)/3 >= 0; with other responses either sign can come out")


def one_lesson():
    print("One lesson after keeping or erasing a forecast of 0.8 (sums over all outcomes): point of experiment 24 (G), and counted from before the erasing (D)")
    for m in (.8, -.8):
        row = {}
        for name, b in (("keep", .8), ("erase", 0.)):
            u = lambda z, b=b: (3*b+z)/4
            row[name] = [round(sum(p*better(v, old, u(z)) for v, z, p in outcomes(m)), 5) for old in (b, .8)]
        print(f"  true mean {m:+}: G, D when kept {row['keep']}, when erased {row['erase']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="only the sums over outcomes, no record is opened")
    o = parser.parse_args()
    for part in (sign_of_h8, one_lesson) if o.dry_run else (windows, schedules, lessons, same_moments, sign_of_h8, one_lesson):
        part()
