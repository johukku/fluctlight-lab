"""Experiments 25 to 25F once more, written from docs/experiments/phase1-forgetting-execution.md (section 3) alone.

One life at a time, in float64, for comparison with the experiment's own code, which was not read for this file. Nothing
is imported from the package. `python -m fluctlight.forgetting_second` runs the checks at the end of the file.

What the accountings of points pay for (L is the loss on test examples, a the forecast when the last lesson ended, b the
one just before this lesson, u the one after it; e is the squared error to the true mean; everything is divided by 3):

- G  L(v,b)-L(v,u): only the lesson. Whoever erases first is paid once more for the same way up, e(0)-e(a) in all.
- D  L(v,a)-L(v,u): the lesson and all that happened since the last one. The NEXT lesson pays for what erasing cost.
- B  L(v before,a)-L(v,u): as D, but each end is judged by its own example, so the sum is that of the two outer ends.
- I  G, and in the slot of the erasing L(v,forecast)-L(v,0): the same loss as in D, taken from the erasing itself.
- J  as I, but the erasing is judged by the example of the last lesson, which the learner has already met.
"""
import math

import numpy as np

LESSON, ERASE, REST = 0, 1, 2        # in the period task "keep and learn", "erase and learn"
WORKS, IDLE = 0, 1                   # two forecasts live side by side: erasing empties the first, and never the second
PERIOD = 8
LIMITS = np.array([.05, .10, .20])
NAMES = dict(
    task=("periods", "free"),
    points=("G", "B", "D", "I", "J", "pays keeping", "pays erasing"),
    erase=("real", "sham", "none"),
    cue=("none", "match", "coin", "sure"),
    mind=("learned", "never", "always", "rule"),
    world=("still", "by period", "by slot"),
)


def _lack(body):
    return max(0., 1. - body / 10.) ** 2


def _loss(seen, x):
    """L(v, x), as a mean where one lesson is judged by several test examples."""
    return sum((v - x) ** 2 for v in seen) / len(seen)


def _open(task, erase, mind, opening, kit):
    """The answers that a mind using weight set `kit` can give. Where only one is left there is nothing to choose."""
    if task == "free":
        answers = (LESSON, ERASE, REST)
    elif not opening or mind == "never":
        answers = (LESSON,)
    elif mind == "learned":
        answers = (LESSON, ERASE)
    else:                            # "always", and "rule", for which set 1 means that the hint disagrees
        answers = (ERASE,) if mind == "always" or kit == 1 else (LESSON,)
    return [i for i in answers if erase != "none" or i != ERASE]


def _softmax(weights, answers):
    top = max(weights[i] for i in answers)
    power = [math.exp(weights[i] - top) if i in answers else 0. for i in range(3)]
    return [x / sum(power) for x in power]


def live(draws, *, task, points="G", beta=.5, alpha=0., erase="real", cue="none", mind="learned", world="still", h=0.,
         taught=True, first=None, tests=1, reset=False):
    """One life on the draws of one unit (section 3.4; markers are +1 lawful, -1 exception, noise is per answer).

    Returned per slot: `g` the answer, `chance` [slots, 2, 3] of both weight sets before the draw (0 for an answer that
    is not open; 1 for the only one that is, so in slots 1 to 7 of a period and for the fixed minds), `point` before it
    is multiplied by beta, `e` [slots, 2] after the slot, for the forecast that erasing empties and the one it does not.
    At the end: `w`, `base`, `body`, `reserve`, `alive`; `fell` [2, 3] and `lost` [2] count over all erasings chosen,
    sham ones too, with the error just before under the rule in force. Also `forecast` [slots + 1, 2] (row 0 is at
    birth), `rule` in force and weight set `kit` (-1: nothing to choose) per slot, and the food account. If the body
    gives out, the life stops there and later rows stay empty (g = -1, e = nan). The mind "rule" goes by the hint,
    whatever `cue` is.
    """
    for name, value in dict(task=task, points=points, erase=erase, cue=cue, mind=mind, world=world).items():
        if value not in NAMES[name]:
            raise ValueError(f"{name}={value!r} is not one of {NAMES[name]}")
    if task == "free" and (mind != "learned" or cue in ("match", "coin") or points.startswith("pays")):
        raise ValueError("hints, fixed minds and the paid control are defined for the opening of a period only")
    if erase == "none" and mind in ("always", "rule"):
        raise ValueError(f"mind={mind!r} needs an erasing to choose")
    if first is not None and first not in _open(task, erase, mind, True, 0):
        raise ValueError(f"first={first!r} is not open in slot 0")
    if min(np.shape(draws["v"])[1], len(draws["exam"])) < tests:
        raise ValueError(f"fewer than {tests} test examples in the draws")

    slots = len(draws["z"])
    out = dict(g=np.full(slots, -1), chance=np.zeros((slots, 2, 3)), point=np.zeros(slots),
               e=np.full((slots, 2), np.nan), forecast=np.full((slots + 1, 2), np.nan), rule=np.zeros(slots, int),
               kit=np.full(slots, -1), fell=np.zeros((2, 3), int), lost=np.zeros(2),
               eaten=0., spent=0., given=0., lowest=6.)

    # Birth: childhood and the example that stands for "the last lesson" belong to the rule before any turn.
    rule = int(draws["rule"])
    x = 0.
    if taught:
        for marker in draws["early"]:
            x = (3. * x + rule * float(marker)) / 4.
    now = [x, x]
    own = IDLE if erase == "sham" else WORKS                     # the one the learner uses, is judged by and looks at
    last, last_seen = x, [rule * float(k) for k in draws["exam"][:tests]]    # a and v before; only a lesson renews them
    out["forecast"][0] = now
    body, reserve, base = 6., 2., 0.
    w, trace = np.zeros((2, 3)), np.zeros((2, 3))

    def act(meal, cost):
        """Eat (a body holds 10), pay, fill a body below 1 up to 1 from the reserve. Returns the relief of the lack.

        The two limits are read from section 3.1; the step behind `checking.eat` was not. No life of the design gets
        near them (6.6 at most, 2.07 at least), so another order or way of filling up would change nothing.
        """
        nonlocal body, reserve
        lack, eaten = _lack(body), min(meal, 10. - body)
        body += eaten - cost
        out["eaten"] += eaten
        out["spent"] += cost
        if body < 1.:
            moved = min(reserve, 1. - body)
            body, reserve = body + moved, reserve - moved
        out["lowest"] = min(out["lowest"], body)
        return lack - _lack(body)

    def learn(signal):
        nonlocal w, base
        surprise = signal - base                                 # against the baseline before this action
        w = np.clip((1. - alpha) * w + 1.5 * surprise * trace, -16., 16.)
        base += .1 * surprise

    for t in range(slots):
        k, opening = t // PERIOD, t % PERIOD == 0
        if reset:                                                # a gift from outside: nobody feels it as a relief
            out["given"] += 8. - body - reserve
            body, reserve = 6., 2.

        # 1  The world may turn round, in slot 0 as well.
        if (world == "by slot" or (world == "by period" and opening)) and draws["turn"][t] < h:
            rule = -rule
        mean = .8 * rule

        # 2  The weight set, from what the learner can see: its own forecast and the hint of the rule now in force.
        asked = task == "free" or opening
        kit = 0
        if asked and (cue == "match" or mind == "rule"):
            guess = now[own] if now[own] != 0. else (1. if draws["coin"][k][0] == 1 else -1.)
            kit = int((guess > 0.) != (rule * draws["hint"][k] > 0.))
        elif asked and cue == "coin":
            kit = int(draws["coin"][k][1])
        elif asked and cue == "sure":
            kit = int(abs(now[own]) >= .5)

        # 3  The choice.
        chance = [_softmax(w[q], _open(task, erase, mind, opening, q)) for q in (0, 1)]
        answer = max(_open(task, erase, mind, opening, kit), key=lambda i: w[kit][i] + draws["noise"][t][i])
        if t == 0 and first is not None:
            answer = int(first)                                  # goes into the trace as if drawn with its chance
        out["g"][t], out["chance"][t], out["rule"][t], out["kit"][t] = answer, chance, rule, kit if asked else -1

        # 4  First action: nothing to eat. (Where only one answer is open, 1 - 1 = 0 is added to the trace.)
        trace *= .8
        trace[kit] += np.eye(3)[answer] - chance[kit]
        learn(act(0., .5625))
        if body <= 0.:
            break

        # 5  What the answer does to the two forecasts, and its points.
        erased, lesson = answer == ERASE, task == "periods" or answer == LESSON
        seen = [rule * float(v) for v in draws["v"][t][:tests]]
        point, before = 0., list(now)
        if erased:
            for f in (WORKS, IDLE):
                error = (before[f] - mean) ** 2
                out["fell"][f] += error <= LIMITS
                out["lost"][f] += (0. - mean) ** 2 - error
            now[WORKS] = 0.
            if points in ("I", "J"):                             # nothing, if sham or already empty
                judge = seen if points == "I" else last_seen
                point += (_loss(judge, before[own]) - _loss(judge, now[own])) / 3.
        if lesson:
            start = _loss(seen, now[own])                        # G, I, J and the seven other slots of the paid control
            if points == "D":
                start = _loss(seen, last)
            elif points == "B":
                start = _loss(last_seen, last)
            now = [(3. * x + rule * float(draws["z"][t])) / 4. for x in now]
            point += (start - _loss(seen, now[own])) / 3.
            last, last_seen = now[own], seen
        if opening and points.startswith("pays"):
            point = .05 if answer == (LESSON if points == "pays keeping" else ERASE) else 0.

        # 6  Second action: the meal, the fees and the points.
        trace *= .8
        learn(act(1.125, .5625 + (erased + lesson) / 64.) + beta * point)
        if body <= 0.:
            break
        out["point"][t], out["forecast"][t + 1] = point, now
        out["e"][t] = [(x - mean) ** 2 for x in now]

    return out | dict(w=w, base=base, body=body, reserve=reserve, alive=body > 0.)


# ---- checks ----------------------------------------------------------------------------------------------------------


def _draws(seed, slots=192, tests=4):
    """Draws of one unit for the checks: the purposes are those of section 3.4, the way of drawing is its own."""
    def of(purpose):
        return np.random.default_rng([seed, purpose])

    def marks(purpose, *shape):
        return np.where(of(purpose).random(shape) < .1, -1, 1)

    return dict(rule=1 - 2 * of(0).integers(2), early=marks(1, 8), z=marks(3, slots), hint=marks(6, slots // PERIOD),
                v=np.column_stack([marks(2, slots), marks(9, slots, tests - 1)]), exam=marks(8, tests),
                noise=of(4).gumbel(size=(slots, 3)), turn=of(5).random(slots),
                coin=of(7).integers(2, size=(slots // PERIOD, 2)))


def _owed(draws, life, points, task, erase, tests):
    """Three times the sum of points, from the path alone: section 2.3 of the plan and a part for turns of the world."""
    x, m = life["forecast"][:, IDLE if erase == "sham" else WORKS], .8 * life["rule"]
    v = life["rule"] * draws["v"][:, :tests].mean(1)
    exam = draws["rule"] * draws["exam"][:tests].mean()
    old, wiped = x[:-1], life["g"] == ERASE
    on = np.flatnonzero((life["g"] == LESSON) | (task == "periods"))
    u = x[1:][on]
    a = np.concatenate([x[:1], u[:-1]])
    b = np.where(wiped & (erase == "real"), 0., old)[on]
    mj, vj = m[on], v[on]
    turned = ((a[1:] - mj[1:]) ** 2 - (a[1:] - mj[:-1]) ** 2).sum()
    ends = (a[0] - mj[0]) ** 2 - (u[-1] - mj[-1]) ** 2 + turned
    if points == "D":
        return ends + 2 * ((vj - mj) * (u - a)).sum()
    if points == "B":
        return (a[0] ** 2 - 2 * exam * a[0]) - (u[-1] ** 2 - 2 * vj[-1] * u[-1])
    total = ends + ((b - mj) ** 2 - (a - mj) ** 2).sum() + 2 * ((vj - mj) * (u - b)).sum()
    if points in ("I", "J") and erase == "real":
        met = np.concatenate([[exam], vj])[np.searchsorted(on, np.arange(len(v)))]     # the last lesson before a slot
        judge = v if points == "I" else met
        total += (wiped * (old ** 2 - 2 * judge * old)).sum()
    return total


def _check(seeds=range(700_995_000, 700_995_004)):
    """Food, sums of points, and lives that must not part (section 13)."""
    def same(one, two, *names):
        return all(np.array_equal(one[n], two[n]) for n in names or ("g", "chance", "w", "body", "base"))

    worlds = (("periods", "still", 0.), ("periods", "by period", .5),
              ("free", "still", 0.), ("free", "by slot", 1 / 32))
    kinds = (dict(), dict(erase="sham"), dict(erase="none"), dict(taught=False), dict(reset=True),
             dict(beta=2., alpha=.01), dict(cue="sure"), dict(first=1))
    lives = 0
    for seed in seeds:
        d = _draws(seed)
        mirror = d | dict(rule=-d["rule"])
        for task, world, h in worlds:
            for points in "GBDIJ":
                for tests in (1, 4):
                    for more in kinds + ((dict(cue="match"), dict(cue="coin")) if task == "periods" else ()):
                        kind = dict(task=task, world=world, h=h, points=points, tests=tests) | more
                        life = live(d, **kind)
                        assert life["alive"] and life["reserve"] == 2. and life["lowest"] >= 1.
                        assert 8. + life["given"] + life["eaten"] == life["body"] + life["reserve"] + life["spent"]
                        assert np.allclose(life["chance"].sum(-1), 1., atol=1e-12)
                        owed = _owed(d, life, points, task, more.get("erase", "real"), tests)
                        assert abs(3 * life["point"].sum() - owed) < 1e-9, (kind, 3 * life["point"].sum(), owed)
                        assert same(life, live(mirror, **kind)), kind    # no forecast is 0 where its sign is asked
                        lives += 2
            kind = dict(task=task, world=world, h=h)
            real, sham = (live(d, beta=0., erase=x, **kind) for x in ("real", "sham"))
            assert same(real, sham, "g", "chance", "w", "body", "base", "e", "fell", "lost")
            shams = [live(d, points=p, erase="sham", **kind) for p in "GDIJ"]
            assert all(same(shams[0], x) for x in shams[1:])
            none = [live(d, points=p, erase="none", **kind) for p in "GD"]
            assert same(*none) and np.array_equal(*none[0]["e"].T) and not none[0]["lost"].any()
            lives += 8
        i, dd = (live(d, task="periods", points=p, world="by period", h=.5, cue="match") for p in "ID")
        assert np.array_equal(i["g"], dd["g"]) and np.allclose(i["point"], dd["point"], atol=1e-12)
        lives += 2
    return lives


if __name__ == "__main__":
    print(_check(), "lives checked")
