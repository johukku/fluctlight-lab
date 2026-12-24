"""Second, independent implementation of one life for experiments 24 and 24B-24E.

Written only from the two planning documents of the project:
  the proposal       docs/experiments/phase1-knowing.md
  the specification  docs/experiments/phase1-knowing-execution.md   (section 4: one choice, step by step)
No other code of the project was read. NumPy on the CPU, float64, one unit and one life at a time.
"READING" marks the places where the documents leave a choice open.
(Written by a subagent of the same AI, so not a third-party review. Changed afterwards in one line, marked TIE: when both sides
are equally wrong up to rounding, the ideal learner takes L.)
"""
import sys
import time

import numpy as np

CHOICES = 192
L, R, N, SKIP = 0, 1, 2, 3                                         # kinds; SKIP = "do not look"
OWN, BORROWED, MIRROR, ANYWHERE, EITHER, IDEAL = 0, 1, 2, 3, 4, 5  # learners
SIDES = np.array([L, R])
MEAN = 0.8                       # E[xy] at a place with a rule whose sign is +1 (it holds 9 times out of 10)
FOOD, BASIC_COST = 1.125, 0.5625

DEFAULTS = dict(beta=0.5, alpha=0.0, fee=1 / 32, system=0, known="left", past="other", points="own", swap=False,
                extra=None, world="plain", q=1 / 16, reset=False, still=False, force=None)
NAMES = dict(known=("none", "both", "left", "right"),
             past=("other", "coin", "reversed"),
             points=("own", "table", "plain", "surprise", "constant", "single", "random"),
             extra=(None, "now", "other"),
             world=("plain", "new", "renew", "flip", "changing", "turning"))


def settings(how):
    strange = set(how) - set(DEFAULTS)
    if strange:
        raise ValueError(f"unknown keys: {sorted(strange)}")
    how = {**DEFAULTS, **how}
    for key, names in NAMES.items():
        if how[key] not in names:
            raise ValueError(f"{key} = {how[key]!r} is not one of {names}")
    return how


def metabolism(body, reserve, food, cost):
    """One physical move of the body. Returns body, reserve, alive."""
    eaten = min(food, 10.0 - body)                     # the body is filled first, the rest is stored
    body, reserve = body + eaten, reserve + (food - eaten)
    if body + reserve <= cost:
        return 0.0, 0.0, False
    body -= cost
    if body < 1.0:
        moved = min(1.0 - body, reserve)
        body, reserve = body + moved, reserve - moved
    return body, reserve, True


def lack(body):
    """D(b) of the specification."""
    return max(0.0, 1.0 - body / 10.0) ** 2


def table(square, n):
    """Expected point of the next visit after n trainings (proposal 4.2); square = m^2."""
    return (8 * square - 1) * (9 / 16) ** n / 48


def life(tape, how):
    """One life. `tape` holds everything random, `how` describes the condition."""
    how = settings(how)
    tape = {key: np.asarray(value) for key, value in tape.items()}
    rule, number, xy = tape["rule"], tape["number"], tape["xy"]
    beta, alpha, points, world = how["beta"], how["alpha"], how["points"], how["world"]

    # READING: where a world or the extra training needs a known side, "none" and "both" count as "left".
    K = R if how["known"] == "right" else L
    U = 1 - K
    samples = [how["system"]] * 6                      # which system of examples each learner sees
    samples[BORROWED] = 1 - how["system"]
    check, training = (1, 0) if how["swap"] else (0, 1)

    # ---- what is learned -------------------------------------------------------------------------------
    theta = np.zeros((6, 3, 9, 4))                     # learner, kind, topic, number
    count = np.zeros((3, 9, 4), dtype=int)             # trainings of the individual
    stored = {}                                        # points "single": (learner, kind, topic, number) -> example
    topic = np.array([0, 0])                           # shown now at L and R; N always shows its topic 0
    turned = np.array([1, 1])                          # -1 while the rule of L / R is turned round

    def errors():
        """Researcher only: mean of (theta - m)^2 over the four numbers shown now, [learner, side]."""
        m = MEAN * turned[:, None] * rule[SIDES, topic]
        return ((theta[:, SIDES, topic] - m) ** 2).mean(axis=2)

    def lesson(kind, shown, examples):
        """Eight trainings of each number of one topic by the researcher. examples[system, number, repetition]."""
        for learner in range(6):
            for z in examples[samples[learner]].T:     # repetition by repetition, four separate numbers at once
                theta[learner, kind, shown] += (z - theta[learner, kind, shown]) / 4
        count[kind, shown] += 8

    def signs(side, shown):
        return rule[side, shown][None, :, None]        # to turn "follows the rule" into x*y

    early = tape["early"]
    if how["known"] != "none":                         # READING: without pre-training N gets none either
        lesson(N, 0, early[:, N, 0])
        for side in (L, R):
            if side == K or how["known"] == "both":
                lesson(side, 0, signs(side, 0) * early[:, side, 0])
            elif how["past"] == "other":
                lesson(side, 1, signs(side, 1) * early[:, side, 1])
            elif how["past"] == "coin":
                lesson(side, 0, tape["coin"][:, side])
            else:                                      # "reversed"
                lesson(side, 0, -signs(side, 0) * early[:, side, 0])

    def point(v, z, old, new, kind, n, t):
        """What the paid visit is worth to the individual, before beta. n = trainings before this one."""
        if points == "constant":
            return 0.05
        if points == "table":
            return table(0.0 if kind == N else MEAN ** 2, n)
        if points == "plain":
            # READING: the prior mean over the three places. The documents give no formula, but only this one fits
            # the +2.1 points of section 3 (the formula of a rule place, used everywhere, would give +3.7).
            return table(2 * MEAN ** 2 / 3, n)
        if points == "surprise":
            v = z
        gained = ((v - old) ** 2 - (v - new) ** 2) / 3
        return gained * tape["sign"][t] if points == "random" else gained

    def look(t, kind):
        """Step 4: a paid visit. Every learner is trained at its own place; returns the individual's point."""
        error = errors()[IDEAL]                        # its predictor has not changed since before the choice
        places = {OWN: kind, BORROWED: kind, MIRROR: (R, L, N)[kind], ANYWHERE: int(tape["three"][t]),
                  EITHER: int(tape["two"][t]), IDEAL: R if error[R] > error[L]+1e-5 else L}          # TIE
        worth = 0.0
        for learner, there in places.items():
            j = int(number[t, there])
            if there == N:
                shown, sign = 0, 1
            else:
                shown = int(topic[there])
                sign = turned[there] * rule[there, shown, j]
            v = float(sign * xy[samples[learner], t, there, check])
            z = float(sign * xy[samples[learner], t, there, training])
            if points == "single":                     # READING: every learner lives with one example at a time
                mark = (learner, there, shown, j)
                if mark not in stored:
                    stored[mark] = z
                    continue
                v = stored.pop(mark)
            old = theta[learner, there, shown, j]
            new = old + (z - old) / 4
            theta[learner, there, shown, j] = new
            if learner == OWN:
                worth = point(v, z, old, new, there, count[there, shown, j], t)
                count[there, shown, j] += 1
        return worth

    # ---- body and behaviour (weights, trace and noise belong to positions, not to kinds) ------------------
    position_of = np.array([*tape["place"], 3])        # by kind
    kind_at = np.argsort(position_of)                  # by position
    w, trace, base = np.zeros(4), np.zeros(4), 0.0
    body, reserve, alive = 6.0, 2.0, True

    def move(food, cost, bonus):
        """One physical move: the body, then the three-factor update with the trace as it stands."""
        nonlocal body, reserve, alive, w, base
        before = body
        body, reserve, alive = metabolism(body, reserve, food, cost)
        if not alive:                                  # READING: the move of death changes no weight any more
            return
        relief = 0.0 if how["still"] else lack(before) - lack(body)
        signal = relief + bonus - base
        w = np.clip((1 - alpha) * w + 1.5 * signal * trace, -16.0, 16.0)
        base += 0.1 * signal

    p = np.full((CHOICES, 4), np.nan)                  # READING: no probabilities after death
    chosen = np.full(CHOICES, -1)
    C = np.zeros(CHOICES)
    e = np.zeros((6, CHOICES, 2))
    after_extra = None

    for t in range(CHOICES):                           # t = 0 is the first choice, t = 128 the 129th
        # 1. changes of the world that begin with this choice
        if world == "new" and t == 128:
            topic[K] = 2
        elif world == "flip" and t == 128:
            turned[K] = -1
        elif world == "renew" and t in (48, 80, 112, 144, 176):
            topic[U] = 4 + (t - 48) // 32
        elif world == "changing" and t in (48, 96, 144):
            topic[tape["moves"][t // 48 - 1]] = t // 48
        elif world == "turning" and tape["turn"][t] < how["q"]:
            turned[R] = -turned[R]

        if alive:
            if how["reset"]:
                body, reserve = 6.0, 2.0
            # 2. choice
            share = np.exp(w - w.max())
            share /= share.sum()
            p[t] = share[position_of]
            if how["force"] is None:
                position = int(np.argmax(w + tape["noise"][t]))
            else:
                position = int(position_of[how["force"][t]])
            kind = int(kind_at[position])
            chosen[t] = kind
            paid = kind != SKIP
            # 3. first move: nothing to eat
            trace = 0.8 * trace - share
            trace[position] += 1.0
            move(0.0, BASIC_COST, 0.0)
        if alive and paid:
            # 4. two examples
            C[t] = look(t, kind)
        if alive:
            # 5. second move: food, the fee, and the point
            trace = 0.8 * trace
            move(FOOD, BASIC_COST + (how["fee"] if paid else 0.0), beta * C[t])

        e[:, t] = errors()
        # READING: the extra training of H4 comes after the measurement that belongs to choice 8.
        if t == 7 and how["extra"] and alive:
            which, shown = (0, 0) if how["extra"] == "now" else (1, 3)
            lesson(U, shown, signs(U, shown) * tape["extra"][:, U, which])
            after_extra = errors()

    return dict(p=p, chosen=chosen, C=C, e=e, w=w[position_of], base=base, body=body, reserve=reserve,
                alive=alive, count=count, after_extra=after_extra)


# ---- self checks ---------------------------------------------------------------------------------------------
def draw(rng):
    """A random tape for one unit."""
    def coin(*shape):
        return rng.choice((-1, 1), size=shape)

    def follow(*shape):
        return np.where(rng.random(shape) < 0.9, 1, -1)

    xy, early = follow(2, CHOICES, 3, 2), follow(2, 3, 2, 4, 8)
    xy[:, :, N], early[:, N] = coin(2, CHOICES, 2), coin(2, 2, 4, 8)
    return dict(place=rng.permutation(3), rule=coin(2, 9, 4), noise=rng.gumbel(size=(CHOICES, 4)),
                number=rng.integers(0, 4, (CHOICES, 3)), xy=xy, early=early, coin=coin(2, 2, 4, 8),
                extra=follow(2, 2, 2, 4, 8), moves=rng.integers(0, 2, 3), turn=rng.random(CHOICES),
                sign=coin(CHOICES), three=rng.integers(0, 3, CHOICES), two=rng.integers(0, 2, CHOICES))


def same(a, b, until=CHOICES):
    return np.array_equal(a["p"][:until], b["p"][:until]) and np.array_equal(a["chosen"][:until], b["chosen"][:until])


def self_check(units=12, seed=20261225):
    rng = np.random.default_rng(seed)
    conditions = [dict(beta=beta, points=points, past=past)
                  for beta in (0.0, 0.5, 2.0) for points in NAMES["points"] for past in NAMES["past"]]
    conditions += [dict(beta=beta, world=world, past=past, points=points)
                   for beta in (0.0, 0.5) for world in NAMES["world"][1:]
                   for past, points in (("other", "own"), ("coin", "table"), ("coin", "plain"))]
    conditions += [dict(extra="now"), dict(extra="other"), dict(alpha=0.01), dict(swap=True), dict(system=1),
                   dict(still=True), dict(fee=0.0), dict(beta=0.0, extra="now")]
    lives = pairs = parted = silent = equal = 0
    worst_sum = worst_energy = 0.0
    for _ in range(units):
        tape = draw(rng)
        for how in conditions:
            full = settings(how)
            twins = [life(tape, {**how, "known": side}) for side in ("left", "right")]
            for one in twins:
                lives += 1
                worst_sum = max(worst_sum, np.abs(one["p"].sum(axis=1) - 1).max())
                left = 8 + (FOOD - 2 * BASIC_COST) * CHOICES - full["fee"] * (one["chosen"] != SKIP).sum()
                assert one["alive"]
                worst_energy = max(worst_energy, abs(left - one["body"] - one["reserve"]))
            pairs += 1
            visits = np.flatnonzero(twins[0]["chosen"] < N)
            until = visits[0] + 1 if visits.size else CHOICES
            assert same(*twins, until), f"twins differ before anything was learned at L or R: {how}"
            if full["beta"] == 0:
                assert same(*twins), f"twins differ although the point is switched off: {how}"
                silent += 1
            elif full["points"] in ("table", "plain") and full["past"] != "other" and full["world"] in ("plain", "flip"):
                assert same(*twins), f"the count table tells the twins apart: {how}"
                equal += 1
            else:
                parted += not same(*twins)
    assert worst_sum < 1e-12 and worst_energy < 1e-9
    print(f"{units} tapes, {len(conditions)} conditions, {lives} lives, {pairs} pairs of twins")
    print(f"probabilities: largest |sum - 1| = {worst_sum:.1e};  energy: largest gap = {worst_energy:.1e}")
    print(f"twins equal up to the first visit to L or R: {pairs}/{pairs} pairs")
    print(f"beta = 0: equal for all {CHOICES} choices: {silent}/{silent} pairs")
    print(f"count tables, same counts on both sides: equal for all {CHOICES} choices: {equal}/{equal} pairs")
    print(f"not an empty test: of the other {pairs - silent - equal} pairs, {parted} part after the first visit")


if __name__ == "__main__":
    start = time.time()
    if "--dry-run" in sys.argv:
        for name, value in life(draw(np.random.default_rng(0)), {}).items():
            print(name, getattr(value, "shape", value))
        print("peak VRAM: 0 MB (NumPy on the CPU only)")
    else:
        self_check()
    print(f"{time.time() - start:.1f} s")
