"""The lives of experiment 25 once more, in float64 NumPy, from the written rules. Imports no model code and never takes over a recorded state."""
import numpy as np


def hunger(body):
    return np.maximum(0., 1-body/10)**2


def lives(z, how, force=None):
    """z: draws of each life, [life, ...]; how: settings of each life, {name: [life]}. Answers: 0 lesson (or keep), 1 erase, 2 rest.

    force: answers to follow, [life, slot]. Returns every answer with its lead over the next best one, both forecasts' errors, and the books."""
    n, slots = z["v"].shape[:2]
    each, has = np.arange(n), lambda name, *values: np.isin(how[name], values)
    free_task, works, sees = has("task", 1), has("erase", 0), how["cue"]
    allowed = np.stack([np.ones(n, bool), ~has("erase", 2), free_task], 1)
    options = allowed.sum(1)
    rule = z["rule"].astype(float)
    theta = np.zeros((n, 2))                                # erasing works; erasing does nothing
    for i in range(z["early"].shape[1]):
        y = z["early"][:, i]*rule
        theta = np.where(has("taught", 1)[:, None], (3*theta+y[:, None])/4, theta)
    quota = np.arange(z["v"].shape[2]) < how["tests"][:, None]

    def loss(examples, x):
        return (quota*(examples-x[:, None])**2).sum(1)/how["tests"]
    held, exam = theta[:, 0].copy(), z["exam"]*rule[:, None]
    body, reserve, alive = np.full(n, 6.), np.full(n, 2.), np.ones(n, bool)
    w, trace, usual = np.where(has("habit", 1)[:, None, None], np.array([2., -2., 0.]), np.zeros((n, 2, 3))), np.zeros((n, 2, 3)), np.zeros(n)
    awaits, owed = np.zeros(n, bool), np.zeros(n)           # erased since the last lesson; and what that will cost at the next one, where it is not charged at once
    bill = np.zeros((n, slots+3))                           # what an erasing costs three slots later, in the slot where it is charged
    out = dict(g=np.zeros((n, slots), int), lead=np.full((n, slots), np.inf), chance=np.zeros((n, slots, 2, 3)), e=np.zeros((n, slots, 2)), point=np.zeros((n, slots)), theta=np.zeros((n, slots, 2)),
               which=np.zeros((n, slots), int), fell=np.zeros((n, 2, 3)), lost=np.zeros((n, 2)), push=np.zeros((n, 3, 3)), points=np.zeros((n, 3)))

    def move(meal, cost):
        nonlocal body, reserve, alive
        was, live = body, alive
        total = body+np.where(live, meal, 0.)
        b, r = np.minimum(total, 10.), reserve+np.maximum(total-10., 0.)
        dead = live & (b+r <= cost)
        b = b-np.where(live, cost, 0.)
        need = np.clip(1-b, 0, r)
        body = np.where(live, np.where(dead, 0., b+need), body)
        reserve = np.where(live, np.where(dead, 0., r-need), reserve)
        alive = live & ~dead
        return hunger(was)-hunger(body), live

    def learn(signal, live):
        nonlocal w, usual
        surprise = signal-usual
        w = np.where(live[:, None, None], np.clip((1-how["alpha"])[:, None, None]*w+(1.5*how["pace"]*surprise)[:, None, None]*trace, -16, 16), w)
        usual = np.where(live, usual+.1*surprise, usual)

    for t in range(slots):
        period, opening = divmod(t, 8)
        opening = opening == 0
        fed = has("reset", 1)
        body, reserve = np.where(fed, 6., body), np.where(fed, 2., reserve)
        # the world may turn round
        open_to_change = has("world", 2) | (has("world", 1) & opening)
        rule = np.where(open_to_change & (z["turn"][:, t] < how["h"]), -rule, rule)
        mean = .8*rule
        # what the individual can tell: does the hint agree with my own forecast, how strong is my forecast
        mine = np.where(works, theta[:, 0], theta[:, 1])
        guess = np.where(mine > 0, 1, np.where(mine < 0, -1, np.where(z["coin"][:, period, 0] == 1, 1, -1)))
        misses = z["hint"][:, period]*rule != guess
        which = np.where(sees == 1, misses, np.where(sees == 2, z["coin"][:, period, 1] == 1, np.where(sees == 3, np.abs(mine) >= .5, False))).astype(int)
        # the answer
        q = np.where(allowed[:, None], np.exp(w-w.max(2, keepdims=True)), 0.)
        p = q/q.sum(2, keepdims=True)
        chooses = has("mind", 0) & (free_task | opening) & (options > 1)
        level = np.where(allowed, w[each, which]+z["noise"][:, t].astype(float), -np.inf)
        ordered = np.sort(level, 1)
        told = np.where(opening, np.where(has("mind", 2), 1, np.where(has("mind", 3), misses, 0)), 0)
        g = np.where(chooses, level.argmax(1), told).astype(int)
        if t == 0:
            g = np.where(how["first"] >= 0, how["first"], g)
        if force is not None:
            g = force[:, t]
        with np.errstate(invalid="ignore"):
            out["lead"][:, t] = np.where(chooses & ~((t == 0) & (how["first"] >= 0)), ordered[:, 2]-ordered[:, 1], np.inf)
        out["g"][:, t], out["chance"][:, t], out["which"][:, t] = g, p, which
        # first move: nothing to eat, but the trace of the answer is laid
        felt, live = move(0., .5625)
        trace = np.where(live[:, None, None], how["left"][:, None, None]*trace, trace)
        laid = np.where((chooses & live)[:, None], (np.arange(3) == g[:, None])-p[each, which], 0.)
        trace[each, which] += laid
        learn(felt, live)
        # erasing and the lesson
        erases, lesson = alive & (g == 1), alive & (~free_task | (g == 0))
        e = lambda x: (x-mean[:, None])**2
        for i, limit in enumerate((.05, .10, .20)):
            out["fell"][:, :, i] += erases[:, None] & (e(theta) <= limit)
        out["lost"] += np.where(erases[:, None], .64-e(theta), 0.)
        theta = np.stack([np.where(erases, 0., theta[:, 0]), theta[:, 1]], 1)
        before = np.where(works, theta[:, 0], theta[:, 1])
        v, y = z["v"][:, t]*rule[:, None], z["z"][:, t]*rule
        theta = np.where(lesson[:, None], (3*theta+y[:, None])/4, theta)
        after = np.where(works, theta[:, 0], theta[:, 1])
        # the points
        gain = loss(v, before)-loss(v, after)
        kind = how["points"]
        owed = np.where((kind == 6) & erases, owed+loss(v, mine)-loss(v, before), owed)
        at_lesson = np.where(kind == 1, loss(exam, held)-loss(v, after), np.where(kind == 2, loss(v, held)-loss(v, after), gain+owed))
        at_lesson = np.where((kind == 5) & opening, .15*(g == how["favoured"]), at_lesson)
        at_once = np.where(kind == 3, loss(v, mine)-loss(v, before), np.where(kind == 4, loss(exam, mine)-loss(exam, before), 0.))
        bill[:, t+3] = np.where((kind == 7) & erases, loss(v, mine)-loss(v, before), 0.)
        point = np.where(lesson, at_lesson, 0.)/3+np.where(erases, at_once, 0.)/3+np.where(alive, bill[:, t], 0.)/3
        # second move: the meal
        felt, live = move(1.125, .5625+(lesson*1.+erases)/64)
        trace = np.where(live[:, None, None], how["left"][:, None, None]*trace, trace)
        learn(felt+how["beta"]*point, live)
        # the books
        row = np.where(~lesson, 2, np.where(awaits | erases, 0, 1))
        out["push"][each, row] += (1.5*how["pace"]*how["beta"]*point)[:, None]*trace.sum(1)
        out["points"][each, row] += point
        awaits, owed = np.where(lesson, False, awaits | erases), np.where(lesson, 0., owed)
        held, exam = np.where(lesson, after, held), np.where(lesson[:, None], v, exam)
        out["e"][:, t], out["point"][:, t], out["theta"][:, t] = e(theta), point, theta
    return dict(out, w=w, base=usual, body=body, reserve=reserve, alive=alive)
