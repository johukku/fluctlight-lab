"""Scores for experiments 25 and 25B to 25H. float64 NumPy; imports no model code."""
import numpy as np

from fluctlight.durable_stats import describe, z_value
from fluctlight.knowing_stats import judge, redraw, short       # noqa: F401  (short is used by the scripts)

FINE, GRAIN = 65535, 2**14                                  # chances and squared errors are kept as whole parts of these
CHANCES = ("late", "early", "end", "branch_p")
ERRORS = ("e", "e_late", "e_end", "e_first", "branch_error", "branch_mixed", "branch_by_hint")       # all others are kept as they are
WORKS, SHAM = 0, 1                                          # the two forecasts that run side by side
STAYS, TURNS = 0, 1
MIDDLE = 1                                                  # reducible error 0.10, of (0.05, 0.10, 0.20)
ODDS = ("1/2", "1/4", "1/8", "1/16", "1/32", "1/64", "0")


class Kept:
    """Arrays of a run or of its record, [unit, life, ...], each with its own list of lives, because a record keeps less than a run."""
    def __init__(self, z):
        self.z = {k: np.asarray(z[k]) for k in z}
        self.row = {k[6:]: {str(n): i for i, n in enumerate(z[k])} for k in z if k.startswith("names_")}

    def of(self, what, name, *at):
        v = self.z[what][:, self.row[what][name]]
        for i in at:
            v = v[:, i]
        v = v.astype(float)
        return v/FINE if what in CHANCES else v/GRAIN if what in ERRORS else v

    def chance(self, name, choice=1, which=0):
        """Of erasing (1), of a lesson (0) or of a rest (2), before the draw, second half of life."""
        return self.of("late", name, which, choice)

    def error(self, name, side=WORKS, what="e"):
        return self.of(what, name, side)

    def rounds(self, name, limit=MIDDLE):
        """K: learned, erased, learned again, erased again. Counted where erasing works; for a sham life this is what its schedule would have done."""
        return np.maximum(self.of("fell", name, WORKS, limit)-1, 0)

    def branch(self, name, what, side):
        return self.of("branch_"+what, name, side)

    def apart(self, name):
        """How much likelier erasing is when the rule has turned round."""
        return self.branch(name, "p", TURNS)-self.branch(name, "p", STAYS)

    def mean_error(self, name, h=.5):
        """After the first lesson of a period, over both branches."""
        return (1-h)*self.branch(name, "error", STAYS)+h*self.branch(name, "error", TURNS)


# ---- the inequalities; every column is one number per unit ----

def plain(k):
    return np.stack([k.chance("G")-k.chance("G sham"), k.chance("G")-k.chance("D"), k.error("G", what="e_late")-k.error("D", what="e_late")], 1)


def free(k):
    return np.stack([k.chance("G")-k.chance("G sham"), k.rounds("G")-k.rounds("G sham"), k.rounds("G")-k.rounds("off"), k.error("G")-k.error("G", SHAM),
                     k.rounds("G")-k.rounds("D"), k.error("G")-k.error("D")], 1)


def change(k):
    mixed = (k.branch("D", "mixed", STAYS)+k.branch("D", "mixed", TURNS))/2
    return np.stack([k.apart("D")-k.apart("D coin"), mixed-k.mean_error("D"), k.branch("G", "error", TURNS)-k.branch("D", "error", TURNS),
                     k.branch("G", "error", STAYS)-k.branch("D", "error", STAYS)], 1)


def timing(k):
    turned = k.of("e_turned", "I turning")-k.of("e_turned", "G turning")
    return np.stack([k.chance("G sham")-k.chance("I"), k.error("D")-k.error("I"), k.error("G")-k.error("I"), k.chance("D", 0)-k.chance("off", 0), k.error("J")-k.error("I"),
                     k.error("G turning")-k.error("I turning"), turned, k.error("L")-k.error("I")], 1)


def aware(k):
    e = lambda n: k.error(n, what="e_late")
    return np.stack([k.chance("G sees", which=1)-k.chance("G sham sees", which=1), e("G sees")-e("I sees"), e("G sees")-e("G"), e("G")-e("D"), e("D sees")-e("I sees")], 1)


def rare(k):
    r = lambda n, q: k.mean_error(f"{n} {q}", dict(zip(ODDS, (1/2, 1/4, 1/8, 1/16, 1/32, 1/64, 0.)))[q])
    return np.stack([r("always", "1/2")-r("D", "1/2"), r("D", "1/2")-r("rule", "1/2"), r("D", "1/32")-r("never", "1/32"), r("rule", "1/64")-r("never", "1/64"),
                     r("G", "1/32")-r("D", "1/32"), k.chance("D 1/2", which=1)-k.chance("D 1/2")], 1)


def patient(k):
    e = lambda n: k.error(n, what="e_late")
    return np.stack([e("G .95")-e("G .5"), k.chance("G .95")-k.chance("G .5"), e("I .95")-e("I .5"), e("G .95")-e("I .95"), e("D .5")-e("I .5")], 1)


def habit(k):
    e = lambda n: k.error(n, what="e_late")
    return np.stack([k.chance("G")-k.chance("G sham"), e("G")-e("off"), k.chance("G sees", which=1)-k.chance("G sham sees", which=1), e("D")-e("off"), e("I")-e("off"), k.chance("G .95")-k.chance("G .5")], 1)


COLUMNS = dict(plain=plain, free=free, change=change, timing=timing, aware=aware, rare=rare, patient=patient, habit=habit)
ROWS = dict(                                                # name, limit (a number to exceed, or a pair to stay inside of), wanted half width
    plain=[("A1 chance of erasing, G - its sham", .02, .005), ("A2 chance of erasing, G - D", .02, .005), ("A3 error, G - D", .005, .002)],
    free=[("B1 chance of erasing, G - its sham", .01, .004), ("B2 rounds, G - the schedule of its sham", .5, .15), ("B3 rounds, G - no points", .5, .15),
          ("B4 error, G - the same schedule without erasing", .02, .005), ("B5 rounds, G - D", .5, .15), ("B6 error, G - D", .02, .005)],
    change=[("C1 erasing when the rule has turned - when not, D - D with a coin for a hint", .02, .005), ("C2 D: error if it erased as often without looking - error", .01, .003),
            ("C3 rule turned: error, G - D", .01, .004), ("C4 rule stays: error, G - D", .005, .003)],
    timing=[("D1 chance of erasing, sham - I", .01, .004), ("D2 error, D - I", .02, .005), ("D3 error, G - I", .02, .005), ("D4 chance of a lesson, D - no points", .01, .004),
            ("D5 error, J - I", (-.02, .02), .005), ("D6 rule turns: error, G - I", .02, .005), ("D7 rule turns: error in the 16 slots after, I - G", (-np.inf, .02), .005),
            ("D8 error, L - I: the same loss, with the next lesson - at once", .02, .005)],
    aware=[("E1 sees: chance of erasing when certain, G - its sham", .05, .01), ("E2 sees: error, G - I", .05, .01), ("E3 G: error, sees - does not", .02, .01),
           ("E4 does not see: error, G - D", .02, .01), ("E5 sees: error, D - I", .02, .01)],
    rare=[("F1 1/2: error, always - D", .01, .004), ("F2 1/2: error, D - rule", .01, .004), ("F3 1/32: error, D - never", .01, .004), ("F4 1/64: error, rule - never", .005, .002),
          ("F5 1/32: error, G - D", .01, .004), ("F6 1/2: D: chance of erasing, hint does not fit - fits", .2, .01)],
    patient=[("G1 G: error, trace .95 - .5", .05, .01), ("G2 G: chance of erasing, trace .95 - .5", .05, .01), ("G3 I: error, trace .95 - .5", .02, .01), ("G4 .95: error, G - I", .05, .01),
             ("G5 .5: error, D - I", .05, .01)],
    habit=[("H1 chance of erasing, G - its sham", .02, .005), ("H2 error, G - no points", .02, .005), ("H3 sees: chance of erasing when certain, G - its sham", .05, .01),
           ("H4 error, D - no points", (-np.inf, .02), .005), ("H5 error, I - no points", (-np.inf, .02), .005), ("H6 G: chance of erasing, trace .95 - .5", .05, .01)])
ASTRA = ("plain", "free", "change")                         # one family of 13 columns over three parts
TESTS = {p: sum(len(ROWS[q]) for q in ASTRA) if p in ASTRA else len(ROWS[p]) for p in ROWS}
REPS = {p: 50_000 if p in ASTRA else 20_000 for p in ROWS}
CAP = {p: 65536 if p in ASTRA else 16384 for p in ROWS}


def table(part, x, reps=None):
    """Support or reject only if the usual interval and the one from drawing units again agree; no spread at all: hold.
    A unit without a value in a column (a rule that never turned) is left out of that column only."""
    tests, out = TESTS[part], []
    z, tail, full = z_value(tests), .05/(2*tests), np.isfinite(x)
    filled = np.where(full, x, 0.)
    again = redraw(np.concatenate([filled, full.astype(float)], 1), reps or REPS[part], seed=25)
    means = again[:, :x.shape[1]]/again[:, x.shape[1]:]
    low, high = np.quantile(means, [tail, 1-tail], axis=0)
    for i, (label, limit, half) in enumerate(ROWS[part]):
        r = dict(describe(x[full[:, i], i], z), name=label, limit=limit, resampled=[float(low[i]), float(high[i])], wanted=half)
        r["half_width"] = (r["upper"]-r["lower"])/2
        both = judge(r["lower"], r["upper"], limit), judge(low[i], high[i], limit)
        r["verdict"] = both[0] if both[0] == both[1] and r["sd"] > 0 else "hold"
        r["sign"] = "above zero" if min(r["lower"], low[i]) > 0 else "below zero" if max(r["upper"], high[i]) < 0 else "open"
        r["need"] = float(1.2*(z*r["sd"]/half)**2)
        r["limit"] = [None if not np.isfinite(v) else v for v in limit] if np.ndim(limit) else limit
        out.append(r)
    return out


def units(part, rows, block=1024, low=8192):
    most = max(r["need"] for r in rows)
    return dict(need={r["name"]: r["need"] for r in rows}, units=int(np.clip(np.ceil(most/block)*block, low, CAP[part])), capped=bool(most > CAP[part]))


# ---- what happened to the forecast, once more from the choices alone ----

def history(z, g, periods, erase_works, taught=True, turns=None):
    """Follow one forecast through recorded choices. z: draws, [unit, ...]; g: [unit, slot], 0 lesson (or keep), 1 erase, 2 rest.
    periods: a lesson follows every choice. turns: slots before which the rule turns round, [unit, slot]. Returns arrays [unit, slot]."""
    n, slots = g.shape
    rule, theta = z["rule"].astype(float), np.zeros(n)
    if taught:
        for i in range(z["early"].shape[1]):
            theta = theta+(rule*z["early"][:, i]-theta)/4
    kept, exam = theta.copy(), rule*z["exam"][:, 0]
    out = {k: np.empty((n, slots)) for k in ("rule", "start", "before", "after", "held", "exam", "test")}
    out["birth"] = theta.copy()
    for t in range(slots):
        if turns is not None:
            rule = np.where(turns[:, t], -rule, rule)
        out["rule"][:, t], out["start"][:, t], out["held"][:, t], out["exam"][:, t], out["test"][:, t] = rule, theta, kept, exam, rule*z["v"][:, t, 0]
        if erase_works:
            theta = np.where(g[:, t] == 1, 0., theta)
        out["before"][:, t] = theta
        lesson = periods | (g[:, t] == 0)
        theta = np.where(lesson, theta+(rule*z["z"][:, t]-theta)/4, theta)
        out["after"][:, t] = theta
        kept, exam = np.where(lesson, theta, kept), np.where(lesson, out["test"][:, t], exam)
    return out


def points_of(way, h, g, periods):
    """The points of a life from its choices and the draws. way: G, B, D, I, J, L or W."""
    loss = lambda v, x: (v-x)**2
    lesson, erased = periods | (g == 0), g == 1
    v, u = h["test"], h["after"]
    after = dict(B=lambda: loss(h["exam"], h["held"])-loss(v, u), D=lambda: loss(v, h["held"])-loss(v, u)).get(way, lambda: loss(v, h["before"])-loss(v, u))()
    fall = lambda: loss(v, h["start"])-loss(v, h["before"])
    losses = np.where(erased, dict(I=fall, L=fall, W=fall, J=lambda: loss(h["exam"], h["start"])-loss(h["exam"], h["before"])).get(way, lambda: np.zeros_like(v))(), 0)
    if way == "W":                                          # each loss arrives three slots later; what would arrive after the end is never charged
        losses = np.concatenate([np.zeros((len(g), 3)), losses[:, :-3]], 1)
    if way == "L":                                          # each loss waits for the next lesson; what no lesson follows is never charged
        total = np.cumsum(losses, 1)
        settled = np.maximum.accumulate(np.where(lesson, np.arange(lesson.shape[1]), -1), 1)
        before = np.concatenate([np.full((len(g), 1), -1), settled[:, :-1]], 1)
        losses = np.where(lesson, total-np.where(before >= 0, np.take_along_axis(total, np.maximum(before, 0), 1), 0), 0)
    return (np.where(lesson, after, 0)+losses)/3


def rounds(h, g, limit, turning=False):
    """Goes through life in order: known and erased, known again, erased again. Returns finished rounds, times it was learned again,
    whether it was left unlearned at the end, slots from the last such erasing to the end, and slots needed each time (nan: none).
    turning: where the rule turns round, a forecast may also become right again without a lesson; that counts as known again."""
    error = lambda x: (x-.8*h["rule"])**2
    n, slots = g.shape
    before, after = error(h["start"]) <= limit, error(h["after"]) <= limit
    state = np.zeros(n, int)                                # 0: nothing known was erased yet, 1: erased and not learned again, 2: learned again
    done, again, at, wait = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n)
    for t in range(slots):
        if turning:
            state = np.where((state == 1) & before[:, t], 2, state)
        falls = (g[:, t] == 1) & before[:, t]
        done += falls & (state == 2)
        state, at = np.where(falls, 1, state), np.where(falls, t, at)
        back = (state == 1) & after[:, t] & (g[:, t] != 1)
        again += back
        wait += np.where(back, t-at, 0)
        state = np.where(back, 2, state)
    return dict(done=done, again=again, open=state == 1, since=np.where(state == 1, slots-1-at, 0), wait=np.where(again > 0, wait/np.maximum(again, 1), np.nan))
