"""Scores for experiments 24 and 24B to 24E. float64 NumPy; imports no model code."""
import numpy as np

from fluctlight.durable_stats import describe, z_value

WINDOWS = ("1-48", "9-48", "81-128", "129-176", "97-192", "1-192")
SPANS = ("1-48", "1-128", "1-192", "97-192")
LEARNERS = ("self", "borrowed", "mirror", "anywhere", "not noise", "best")
MARKS = (8, 48, 80, 96, 112, 128, 192)
POINT = .01                                                 # one percentage point of a chance
FINE = 65535                                                # chances are kept as whole parts of this
GRAIN = 2**14                                               # squared errors are kept as whole parts of this


class Kept:
    """Arrays of a run or of its record, by name. Each array comes with its own list of lives, because a record keeps less than a run.

    p, looks: [unit, life, window, (L, R, N)]; last: [unit, life, (L, R, N)]; wrong: [unit, life, learner, span, (L, R) or their mean];
    at: [unit, life, learner, mark, (L, R) or their mean]; taught: [unit, life, (L, R)]."""
    def __init__(self, z):
        self.z = {k: np.asarray(z[k]) for k in z}
        self.row = {k: {str(n): i for i, n in enumerate(z["names_"+k])} for k in ("p", "looks", "last", "wrong", "at", "taught") if k in z}
        self.label = {k: [str(v) for v in z[k]] for k in ("windows", "learners", "at_learners", "spans", "marks") if k in z}

    def of(self, what, name):
        return self.z[what][:, self.row[what][name]]

    def place(self, name, window, side, what="p"):
        x = self.of(what, name)[:, self.label["windows"].index(window), side].astype(float)
        return x/FINE if what == "p" else x

    def two(self, name, window, left, right, what):
        return (self.place(name+"|L", window, left, what)+self.place(name+"|R", window, right, what))/2

    def unknown(self, name, window, what="p"):
        """Chance (or number of visits) of the side that was not known at birth, both ways round."""
        return self.two(name, window, 1, 0, what)

    def known(self, name, window, what="p"):
        return self.two(name, window, 0, 1, what)

    def noise(self, name, window, what="p"):
        return self.two(name, window, 2, 2, what)

    def gap(self, name, window, what="p"):
        return self.unknown(name, window, what)-self.known(name, window, what)

    def error(self, name, span, learner="self", side=None):
        """Mean over L and R (or one of them), and over both ways round if there are two."""
        names = [name] if name in self.row["wrong"] else [name+"|L", name+"|R"]
        x = np.stack([self.of("wrong", n)[:, self.label["learners"].index(learner), self.label["spans"].index(span)] for n in names]).astype(float)/GRAIN
        return (x.mean(-1) if side is None else x[..., side]).mean(0)

    def after(self, name, mark, learner="self"):
        return self.of("at", name)[:, self.label["at_learners"].index(learner), self.label["marks"].index(str(mark))].astype(float)/GRAIN

    def unknown_error(self, name, mark, learner="self"):
        """Of the unknown side, after so many choices."""
        return (self.after(name+"|L", mark, learner)[:, 1]+self.after(name+"|R", mark, learner)[:, 0])/2

    def known_error(self, name, mark, learner="self"):
        return (self.after(name+"|L", mark, learner)[:, 0]+self.after(name+"|R", mark, learner)[:, 1])/2

    def final_error(self, name, mark=192):
        return self.after(name, mark).mean(-1)

    def after_lessons(self, name):
        return (self.of("taught", name+"|L")[:, 1].astype(float)+self.of("taught", name+"|R")[:, 0])/2/GRAIN

    def stuck(self, name, share=.6, place=False):
        """One of the four choices has more than this chance at the end; place: one of the three places, not counting `do not look`."""
        p = self.of("last", name).astype(float)/FINE
        return ((p.max(-1) if place else np.maximum(p.max(-1), 1-p.sum(-1))) > share).astype(float)


# ---- the inequalities; every column is one number per unit ----

def seven(k, on, off):
    """H1 to H7 for one way of being paid with points and the same life without."""
    return np.stack([
        k.gap(on, "1-48")-k.gap(off, "1-48"), k.unknown(on, "1-48")-k.noise(on, "1-48"), k.unknown(on, "1-48")-k.unknown(off, "1-48"),
        k.unknown(on+" other", "9-48")-k.unknown(on+" now", "9-48")-k.unknown(off+" other", "9-48")+k.unknown(off+" now", "9-48"),
        k.unknown(on, "1-48")-k.unknown(on, "81-128"),
        k.known(on+" new", "129-176")-k.known(on, "129-176")-k.known(off+" new", "129-176")+k.known(off, "129-176"),
        k.known(on+" new", "129-176")-k.unknown(on+" new", "129-176")], 1)


def borrowed(k, a="own", b="own, b", span="1-128"):
    """H8: the learner who shares choices and points minus the one who earned them, both ways."""
    return (k.error(a, span, "borrowed")-k.error(a, span)+k.error(b, span, "borrowed")-k.error(b, span))/2


def plain(k):
    main = np.concatenate([seven(k, "own", "off"), borrowed(k)[:, None]], 1)
    return dict(main=main, swap=(seven(k, "swap", "off")-main[:, :7])[:, [0, 3, 5]])


def known(k):
    return dict(known=np.stack([
        k.gap("coin", "1-48")-k.gap("coin off", "1-48"), k.gap("reversed", "1-48")-k.gap("coin", "1-48"),
        k.known("coin flip", "129-176")-k.known("coin", "129-176")-k.known("coin off flip", "129-176")+k.known("coin off", "129-176"),
        -k.gap("coin flip", "129-176"), k.error("coin", "1-128", "mirror")-k.error("coin", "1-128"),
        k.known_error("coin table flip", 192)-k.known_error("coin flip", 192), k.known_error("coin flip", 192, "anywhere")-k.known_error("coin flip", 192)], 1))


def fade(k):
    leave = lambda n: k.unknown(n, "1-48")-k.unknown(n, "81-128")
    more = lambda n: k.unknown(n+" renew", "81-128")-k.unknown(n, "81-128")
    back = lambda n: -k.gap(n+" new", "129-176")
    weak, strong, firm, slow = "0.5 fades", "2 fades", "2 lasts", "0.5 lasts"
    return dict(fade=np.stack([leave(weak), leave(strong), leave(strong)-leave(firm), more(weak), more(strong), back(weak), back(strong), back(strong)-back(firm),
                               k.error(weak, "1-128")-k.error(slow, "1-128"), k.known_error(firm+" flip", 192)-k.known_error(strong+" flip", 192),
                               k.known_error(strong+" table flip", 192)-k.known_error(strong+" flip", 192)], 1))


def strength(k):
    e = lambda n, learner="self": k.error(n, "1-192", learner)
    c = "changing 0.0 "
    return dict(strength=np.stack([
        e(c+"0.5", "anywhere")-e(c+"0.5"), e(c+"0")-e(c+"0.5"), e(c+"8")-e(c+"0"), e(c+"2")-e("changing 0.01 2"),
        k.final_error("lasting 0.0 2")-k.final_error("lasting 0.0 0"), k.stuck(c+"2 random sign")-k.stuck(c+"2"), e(c+"0.5")-e(c+"0.5", "not noise"),
        e(c+"0.5 eager")-e(c+"0.5"), k.stuck(c+"2 random sign", place=True)-k.stuck(c+"2", place=True)], 1))


def turning(k):
    pull = lambda n: k.place(n, "97-192", 1)-k.place(n, "97-192", 0)
    e = lambda n, side: k.error(n, "97-192", side=side)
    on, off = "0.5 lasts 1/16", "0 lasts 1/16"
    return dict(turning=np.stack([pull(on)-pull(off), e(on, 1), e(on, 0)-e(off, 0), k.place(on, "97-192", 0)-k.place(on, "97-192", 2),
                                  pull("0.5 fades 1/16")-pull("0 fades 1/16"), k.error(off, "97-192")-k.error(on, "97-192")], 1))


COLUMNS = dict(plain=plain, known=known, fade=fade, strength=strength, turning=turning)
P, E = POINT, .005
ROWS = dict(                                                # name, limit (a number to exceed, or a pair to stay inside of), wanted half width
    main=[("H1 unknown - known, with - without points, 1-48", P, .003), ("H2 unknown - noise, 1-48", P, .003), ("H3 unknown, with - without points, 1-48", P, .003),
          ("H4 taught elsewhere - taught here, with - without points, 9-48", P, .003), ("H5 unknown side, 1-48 minus 81-128", P, .003),
          ("H6 known side renewed - not, with - without points, 129-176", P, .003), ("H7 renewed: known - unknown, 129-176", P, .003),
          ("H8 borrowed schedule - own, error 1-128", E, .002)],
    swap=[(f"{h}, examples exchanged - as they were", (-P, P), .004) for h in ("H1", "H4", "H6")],
    known=[("B1 same marks, same number: unknown - known, with - without points, 1-48", P, .005), ("B2 reversed rule - coin: unknown - known, 1-48", P, .005),
           ("B3 known rule turned round - not: known side, with - without points, 129-176", P, .005), ("B4 rule turned round: known - unknown, 129-176", P, .005),
           ("B5 left and right exchanged - own, error 1-128", E, .002),
           ("B6 rule turned round: its error after 192, paid by the count table - by own progress", 10*E, .02),
           ("B7 the same, same moments: anywhere - own", 10*E, .02)],
    fade=[("C1 .5, fading: unknown side, 1-48 minus 81-128", P, .005), ("C2 2, fading: the same", P, .005), ("C3 2: the same, fading - lasting", P, .005),
          ("C4 .5, fading: never runs out - runs out, 81-128", P, .005), ("C5 2, fading: the same", P, .005), ("C6 .5, fading, renewed: known - unknown, 129-176", P, .005),
          ("C7 2, fading, renewed: the same", P, .005), ("C8 2, renewed: the same, fading - lasting", P, .005), ("C9 .5: error 1-128, fading - lasting", (-E, E), .002),
          ("C10 2, known rule turned round: its error after 192, lasting - fading", 10*E, .02), ("C11 2, fading, the same: count table - own", 10*E, .02)],
    strength=[("D1 changing, .5: same moments, anywhere - own", E, .002), ("D2 changing: none - .5", E, .002), ("D3 changing: 8 - none", E, .002),
              ("D4 changing, 2: lasting - fading", E, .002), ("D5 lasting world, after 192: 2 - none", E, .002),
              ("D6 changing, 2: one of four choices above 60% at the end, sign at random - own", -.05, .015), ("D7 changing, .5: own - knows which is noise", E, .002),
              ("D8 changing, .5: paid by a count that takes every place for a lawful one - own", (-E, E), .002),
              ("D9 D6 again, one of three places", -.05, .015)],
    turning=[("E1 turning - lasting place, with - without points, 97-192", 10*P, .01), ("E2 error at the turning place, 97-192", .59, .002),
             ("E3 error at the lasting place, with - without points, 97-192", E, .002), ("E4 lasting place - noise, 97-192", P, .01),
             ("E5 fading: E1 again", 5*P, .01), ("E6 error of both places, without - with points, 97-192", E, .002)])
CAP = dict(plain=65536, known=16384, fade=16384, strength=16384, turning=16384)


def judge(low, high, limit):
    if np.ndim(limit):
        a, b = limit
        return "support" if a < low and high < b else "reject" if low > b or high < a else "hold"
    return "support" if low > limit else "reject" if high < limit else "hold"


def redraw(x, reps=20_000, seed=24, block=200):
    """Means of units drawn again with replacement, all columns together."""
    rng, n, out = np.random.default_rng(seed), len(x), []
    for i in range(0, reps, block):
        k = min(block, reps-i)
        hits = np.bincount((rng.integers(0, n, (k, n))+n*np.arange(k)[:, None]).ravel(), minlength=k*n).reshape(k, n)
        out.append(hits@x/n)
    return np.concatenate(out)


def table(name, x, again):
    """One family. Support or reject only if the usual interval and the one from drawing units again agree; no spread at all: hold."""
    rows, tests = ROWS[name], len(ROWS[name])
    z, tail, out = z_value(tests), .05/(2*tests), []
    low, high = np.quantile(again, [tail, 1-tail], axis=0)
    for i, (label, limit, half) in enumerate(rows):
        r = dict(describe(x[:, i], z), name=label, limit=limit, resampled=[float(low[i]), float(high[i])], half_width=None, wanted=half)
        r["half_width"] = (r["upper"]-r["lower"])/2
        both = judge(r["lower"], r["upper"], limit), judge(low[i], high[i], limit)
        r["verdict"] = both[0] if both[0] == both[1] and r["sd"] > 0 else "hold"
        above = min(r["lower"], low[i]) > 0
        below = max(r["upper"], high[i]) < 0
        r["sign"] = "above zero" if above else "below zero" if below else "open"
        r["need"] = float((z*r["sd"]/half)**2)
        out.append(r)
    return out


def tables(part, k, reps=20_000):
    x = COLUMNS[part](k)
    wide = np.concatenate(list(x.values()), 1)
    again, out, at = redraw(wide, reps), {}, 0
    for name, v in x.items():
        out[name] = table(name, v, again[:, at:at+v.shape[1]])
        at += v.shape[1]
    return x, out


def units(part, out, block=1024, low=8192):
    need = {r["name"]: r["need"] for t in out.values() for r in t}
    most = max(need.values())
    return dict(need=need, units=int(np.clip(np.ceil(most/block)*block, low, CAP[part])), capped=bool(most > CAP[part]))


def short(x):
    x = np.asarray(x, float)
    half = 1.96*x.std(ddof=1)/np.sqrt(len(x)) if len(x) > 1 else 0.
    return dict(mean=float(x.mean()), low=float(x.mean()-half), high=float(x.mean()+half), sd=float(x.std(ddof=1)) if len(x) > 1 else 0.,
                positive=int((x > 0).sum()), zero=int((x == 0).sum()), negative=int((x < 0).sum()))
