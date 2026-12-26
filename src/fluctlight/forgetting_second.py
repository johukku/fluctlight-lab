"""Experiments 25 to 25H once more, written from docs/experiments/phase1-forgetting-execution.md alone: section 3, and
for what was added later 14.4 (the length of the trace), 14.7 (the points L) and 14.11 (the points W, the habit).

One life at a time, in float64, for comparison with the experiment's own code, which was not read for this file. Nothing
is imported from the package. `python -m fluctlight.forgetting_second` runs the checks at the end of the file.

What the accountings of points pay for (L is the loss on test examples, a the forecast when the last lesson ended, b the
one just before this lesson, u the one after it; e is the squared error to the true mean; everything is divided by 3):

- G  L(v,b)-L(v,u): only the lesson. Whoever erases first is paid once more for the same way up, e(0)-e(a) in all.
- D  L(v,a)-L(v,u): the lesson and all that happened since the last one. The NEXT lesson pays for what erasing cost.
- B  L(v before,a)-L(v,u): as D, but each end is judged by its own example, so the sum is that of the two outer ends.
- I  G, and in the slot of the erasing L(v,forecast)-L(v,0): the same loss as in D, taken from the erasing itself.
- J  as I, but the erasing is judged by the example of the last lesson, which the learner has already met.
- L  the amounts of I at the time of D: what an erasing costs is held back and comes with the next lesson.
- W  the amounts of I three slots late, whatever is done in that slot.
"""
import math

import numpy as np

LESSON, ERASE, REST = 0, 1, 2        # in the period task "keep and learn", "erase and learn"
WORKS, IDLE = 0, 1                   # two forecasts live side by side: erasing empties the first, and never the second
PERIOD = 8
DELAY = 3                            # W: slots from an erasing to what it costs
HABIT = 2., -2., 0.                  # weights at birth of one that practises much and hardly ever erases (25H)
LIMITS = np.array([.05, .10, .20])
NAMES = dict(
    task=("periods", "free"),
    points=("G", "B", "D", "I", "J", "L", "W", "pays keeping", "pays erasing"),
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


def pace_for(left):
    """The multiplier of section 14.4: in the long run a point then moves its own slot's answer as far as with .8.

    It comes with the second move, when `left` of that answer's trace is still there. It also lifts the usual value by a
    tenth of itself; the k-th move after it takes that back, .1 x .9^(k-1) of the point on left^(k+1) of the trace.
    """
    if not 0. < left < 1.:
        raise ValueError(f"no pace makes up for left={left!r}")

    def reach(share):
        return share * (1. - .1 * share / (1. - .9 * share))

    return reach(.8) / reach(left)                               # exactly 1 for .8


def live(draws, *, task, points="G", beta=.5, alpha=0., erase="real", cue="none", mind="learned", world="still", h=0.,
         taught=True, first=None, tests=1, reset=False, left=.8, pace=1., habit=False):
    """One life on the draws of one unit (section 3.4; markers are +1 lawful, -1 exception, noise is per answer).

    `left` is the share of the trace that is left after one move, `pace` multiplies the learning rate of the weights and
    not that of the usual value (section 14.4; `pace_for` gives the one that belongs to `left`). With `habit` both
    weight sets start at HABIT, and nothing else is different at birth (section 14.11).

    Returned per slot: `g` the answer, `chance` [slots, 2, 3] of both weight sets before the draw (0 for an answer that
    is not open; 1 for the only one that is, so in slots 1 to 7 of a period and for the fixed minds), `point` before it
    is multiplied by beta, `e` [slots, 2] after the slot, for the forecast that erasing empties and the one it does not.
    At the end: `w`, `base`, `body`, `reserve`, `alive`; `fell` [2, 3] and `lost` [2] count over all erasings chosen,
    sham ones too, with the error just before under the rule in force. Also `forecast` [slots + 1, 2] (row 0 is at
    birth), `rule` in force and weight set `kit` (-1: nothing to choose) per slot, and the food account. If the body
    gives out, the life stops there and later rows stay empty (g = -1, e = nan). The mind "rule" goes by the hint,
    whatever `cue` is. `held` is what erasings have cost under L or W and the end came before (0 for all others).
    """
    for name, value in dict(task=task, points=points, erase=erase, cue=cue, mind=mind, world=world).items():
        if value not in NAMES[name]:
            raise ValueError(f"{name}={value!r} is not one of {NAMES[name]}")
    if task == "free" and (mind != "learned" or cue in ("match", "coin") or points.startswith("pays")):
        raise ValueError("hints, fixed minds and the paid control are defined for the opening of a period only")
    if habit and task != "free":
        raise ValueError("the habit at birth is defined for the free task only")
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
    held = 0.                                                    # for L, over any number of slots without a lesson
    late = np.zeros(slots + DELAY)                               # for W, by the slot in which it falls due
    out["forecast"][0] = now
    body, reserve, base = 6., 2., 0.
    w, trace = np.zeros((2, 3)), np.zeros((2, 3))
    if habit:
        w = np.tile(HABIT, (2, 1))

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
        w = np.clip((1. - alpha) * w + 1.5 * pace * surprise * trace, -16., 16.)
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
        trace *= left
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
            if points in ("I", "J", "L", "W"):                   # nothing, if sham or already empty
                judge = last_seen if points == "J" else seen
                point += (_loss(judge, before[own]) - _loss(judge, now[own])) / 3.
            if points == "L":
                point, held = 0., held + point
            elif points == "W":
                point, late[t + DELAY] = 0., point
        if lesson:
            start = _loss(seen, now[own])                        # G, I, J, L, W and the other slots of the paid control
            if points == "D":
                start = _loss(seen, last)
            elif points == "B":
                start = _loss(last_seen, last)
            now = [(3. * x + rule * float(draws["z"][t])) / 4. for x in now]
            point += (start - _loss(seen, now[own])) / 3.
            if points == "L":                                    # as measured then, even if the world has turned since
                point, held = point + held, 0.
            last, last_seen = now[own], seen
        if opening and points.startswith("pays"):
            point = .05 if answer == (LESSON if points == "pays keeping" else ERASE) else 0.
        if points == "W":                                        # on top of what this slot earns, and be it a rest
            point, late[t] = point + late[t], 0.

        # 6  Second action: the meal, the fees and the points.
        trace *= left
        learn(act(1.125, .5625 + (erased + lesson) / 64.) + beta * point)
        if body <= 0.:
            break
        out["point"][t], out["forecast"][t + 1] = point, now
        out["e"][t] = [(x - mean) ** 2 for x in now]

    return out | dict(w=w, base=base, body=body, reserve=reserve, alive=body > 0.,
                      held=held + float(late.sum()))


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
    """Three times the sum of points, from the path alone: section 2.3 of the plan and a part for turns of the world.

    For L and W it is that of I, so with what is still held back at the end.
    """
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
    if points in ("I", "J", "L", "W") and erase == "real":
        met = np.concatenate([[exam], vj])[np.searchsorted(on, np.arange(len(v)))]     # the last lesson before a slot
        judge = met if points == "J" else v
        total += (wiped * (old ** 2 - 2 * judge * old)).sum()
    return total


def _check_late(draws, life, task, erase, tests):
    """L on its own path: with every lesson it has paid all that I would have paid by then, and between lessons nothing.

    Returns how often a debt was paid under another rule than the one it was measured under.
    """
    x, rule = life["forecast"][:, IDLE if erase == "sham" else WORKS], life["rule"]
    v = rule * draws["v"][:, :tests].mean(1)
    at_once = (x[:-1] ** 2 - 2 * v * x[:-1] - x[1:] ** 2 + 2 * v * x[1:]) / 3    # I: the fall of the loss in the slot
    lesson = (life["g"] == LESSON) | (task == "periods")
    behind = np.cumsum(at_once - life["point"])
    assert np.abs(behind[lesson]).max() < 1e-9 and not life["point"][~lesson].any()
    assert abs(behind[-1] - life["held"]) < 1e-9
    on = np.flatnonzero(lesson)
    owing = [t for t in np.flatnonzero(~lesson & (at_once != 0.)) if t < on[-1]]
    return sum(rule[on[np.searchsorted(on, t)]] != rule[t] for t in owing)


def _check_delayed(draws, life, task, erase, tests):
    """W on its own path, slot by slot: what the lesson itself earns, and what the erasing three slots before has cost.

    Returns the answers of the slots in which a cost fell due.
    """
    x, g = life["forecast"][:, IDLE if erase == "sham" else WORKS], life["g"]
    v = life["rule"] * draws["v"][:, :tests].mean(1)
    wiped, lesson = (g == ERASE) & (erase == "real"), (g == LESSON) | (task == "periods")
    old, new = np.where(wiped, 0., x[:-1]), x[1:]                # before and after the lesson
    cost = wiped * (x[:-1] ** 2 - 2 * v * x[:-1]) / 3
    due = np.concatenate([np.zeros(3), cost])
    earned = lesson * (old ** 2 - 2 * v * old - new ** 2 + 2 * v * new) / 3
    assert np.abs(life["point"] - earned - due[:len(g)]).max() < 1e-12
    assert abs(life["held"] - due[len(g):].sum()) < 1e-12
    return set(g[due[:len(g)] != 0.].tolist())


def _check_habit(seed=700_995_000):
    """The first chances of section 14.11, and one slot by hand: nothing but the weights is different at birth."""
    draws = _draws(seed, slots=1)
    life = live(draws, task="free", habit=True, first=LESSON)
    assert np.abs(life["chance"][0] - [.8668, .0159, .1173]).max() < 5e-5
    chosen = np.array([1., 0., 0.]) - np.exp(HABIT) / np.exp(HABIT).sum()
    hunger, meal = .4 ** 2 - .45625 ** 2, .45625 ** 2 - (.4 + 1 / 640) ** 2 + .5 * life["point"][0]
    by_hand = np.array(HABIT) + 1.5 * (hunger + .8 * (meal - .1 * hunger)) * chosen
    assert np.abs(life["w"] - [by_hand, HABIT]).max() < 1e-14


def _check_pace(seed=700_995_000):
    """`left` and `pace` against the learning rule itself: one point, followed until trace and usual value forget it."""
    period = _draws(seed, slots=PERIOD)
    for left in (.3, .5, .8, .95, .99):
        trace, usual, push, so_far = 1., 0., 0., []
        for move in range(1, 4000):                              # move 0 was the choice
            trace *= left
            surprise = (move == 1) - usual
            push += surprise * trace
            usual += .1 * surprise
            so_far.append(push)
        assert abs(pace_for(left) * push - 4 / 7) < 1e-12        # .8 (1 - .08 / .28)
        # The same in a life of one period: a choice made with chance 1/2, its point .05 or 0, and 14 moves after that.
        kind = dict(task="periods", erase="sham", first=LESSON, left=left, pace=pace_for(left))
        paid, unpaid = (live(period, points=p, **kind)["w"][0, LESSON] for p in ("pays keeping", "pays erasing"))
        assert abs(paid - unpaid - 1.5 * pace_for(left) * (.5 * .05) * .5 * so_far[14]) < 1e-12
    assert pace_for(.8) == 1. and [round(pace_for(x), 3) for x in (.5, .95)] == [1.257, 1.744]
    # With one choice only, no weight acts on anything: twice the pace is twice the weights, unless it is on alpha too.
    once, twice = (live(period, task="periods", first=LESSON, alpha=.01, pace=x)["w"] for x in (1., 2.))
    assert np.array_equal(2. * once, twice)


BEFORE = (      # w[0, 1] and base at the end, seed 700,995,000, from the version without `left`, `pace` and L (70cb493)
    (dict(task="free"), 0.03806033577359077, 0.002016517657516902),
    (dict(task="free", points="J", cue="sure", world="by slot", h=1 / 32, reset=True),
     -0.4756518445166511, -0.01453807766809164),
    (dict(task="free", points="B", beta=2., alpha=.01, tests=4), 0.00999090591588756, 0.008480043746185502),
    (dict(task="periods", points="D", cue="match", world="by period", h=.5),
     -0.16196831977791104, 0.005309954633034483),
)


def _check(seeds=range(700_995_000, 700_995_004)):
    """Food, sums of points, lives that must not part (section 13), and what 14.4, 14.7 and 14.11 have added."""
    def same(one, two, *names):
        return all(np.array_equal(one[n], two[n]) for n in names or ("g", "chance", "w", "body", "base"))

    worlds = (("periods", "still", 0.), ("periods", "by period", .5),
              ("free", "still", 0.), ("free", "by slot", 1 / 32))
    kinds = (dict(), dict(erase="sham"), dict(erase="none"), dict(taught=False), dict(reset=True),
             dict(beta=2., alpha=.01), dict(cue="sure"), dict(first=1), dict(left=.95, pace=pace_for(.95)))
    for kind, weight, usual in BEFORE:
        life = live(_draws(700_995_000), **kind)
        assert abs(life["w"][0, 1] - weight) < 1e-12 and abs(life["base"] - usual) < 1e-12, kind
    _check_pace()
    _check_habit()
    lives = len(BEFORE)
    turned, met = 0, set()
    for seed in seeds:
        d = _draws(seed)
        mirror = d | dict(rule=-d["rule"])
        for task, world, h in worlds:
            for points in "GBDIJLW":
                for tests in (1, 4):
                    for more in kinds + ((dict(cue="match"), dict(cue="coin")) if task == "periods" else
                                         (dict(habit=True, reset=True),)):
                        kind = dict(task=task, world=world, h=h, points=points, tests=tests) | more
                        life = live(d, **kind)
                        assert life["alive"] and life["reserve"] == 2. and life["lowest"] >= 1.
                        assert 8. + life["given"] + life["eaten"] == life["body"] + life["reserve"] + life["spent"]
                        assert np.allclose(life["chance"].sum(-1), 1., atol=1e-12)
                        way = task, more.get("erase", "real"), tests
                        assert abs(3 * (life["point"].sum() + life["held"]) - _owed(d, life, points, *way)) < 1e-9, kind
                        assert life["held"] == 0. or points in "LW" and way[:2] == ("free", "real"), kind
                        if points == "L":
                            turned += _check_late(d, life, *way)
                        elif points == "W":
                            met |= _check_delayed(d, life, *way)
                        assert same(life, live(mirror, **kind)), kind    # no forecast is 0 where its sign is asked
                        lives += 2
            kind = dict(task=task, world=world, h=h)
            real, sham = (live(d, beta=0., erase=x, **kind) for x in ("real", "sham"))
            assert same(real, sham, "g", "chance", "w", "body", "base", "e", "fell", "lost")
            shams = [live(d, points=p, erase="sham", **kind) for p in "GDIJLW"]
            assert all(same(shams[0], x) for x in shams[1:])
            none = [live(d, points=p, erase="none", **kind) for p in "GD"]
            assert same(*none) and np.array_equal(*none[0]["e"].T) and not none[0]["lost"].any()
            lives += 10
        i, late, dd = (live(d, task="periods", points=p, world="by period", h=.5, cue="match") for p in "ILD")
        assert same(i, late, "g", "chance", "point", "w", "body", "base")
        assert np.array_equal(i["g"], dd["g"]) and np.allclose(i["point"], dd["point"], atol=1e-12)
        lives += 3
    assert turned > 0 and met == {LESSON, ERASE, REST}           # or a case of 14.7 or 14.11 was not met at all
    return lives


if __name__ == "__main__":
    print(_check(), "lives checked")
