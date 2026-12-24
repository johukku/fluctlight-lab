"""The lives of experiment 24 once more, in float64 NumPy, from the written rules. Imports no model code and never takes over a recorded state."""
import numpy as np

T = 192


def hunger(body):
    return np.maximum(0., 1-body/10)**2


def lives(z, how, force=None, twist=None, rng=None):
    """z: draws of each life, [life, ...]; how: settings of each life, {name: [life]}. Everything in the order L, R, N, do not look.

    force: choices to follow, [life, T]. Returns every choice and the smallest lead of the chosen place over the next one."""
    n = len(z["place"])
    each = np.arange(n)
    kind = lambda name, *values: np.isin(how[name], values)
    known, unknown = how["known"], 1-how["known"]                               # -1 or -2: there is no unknown side
    sided = how["known"] < 2
    # forecasts: six learners who pay at the same moments
    system = np.stack([how["system"]]+[1-how["system"]]+[how["system"]]*4)      # [learner, life]
    theta = np.zeros((6, n, 3, 9, 4))
    count = np.zeros((n, 3, 9, 4), int)

    def drill(kind_, topic, examples, who):
        """examples: [learner, life, number, repetition]"""
        for i in range(examples.shape[-1]):
            old = theta[:, who, kind_[who], topic[who]]
            theta[:, who, kind_[who], topic[who]] = old+(examples[..., i][:, who]-old)/4
        count[who, kind_[who], topic[who]] += examples.shape[-1]
    zero, everyone = np.zeros(n, int), np.arange(n)
    for side in (0, 1):
        s = np.full(n, side)
        lawful = lambda topic, z=z, side=side: z["early"][everyone, system, side, topic]*z["rule"][:, side, topic][None, :, :, None]
        drill(s, zero, lawful(0), np.flatnonzero((known == side) | kind("known", 3)))
        lost = sided & (unknown == side)
        drill(s, zero+1, lawful(1), np.flatnonzero(lost & kind("past", 0)))
        drill(s, zero, z["coin"][everyone, system, side].astype(float), np.flatnonzero(lost & kind("past", 1)))
        drill(s, zero, -lawful(0), np.flatnonzero(lost & kind("past", 2)))
    drill(zero+2, zero, z["early"][everyone, system, 2, 0].astype(float), np.flatnonzero(~kind("known", 2)))
    # the body and the habits
    body, reserve, alive = np.full(n, 6.), np.full(n, 2.), np.ones(n, bool)
    w, trace, usual = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros(n)
    stored = np.zeros((n, 3, 9, 4))
    topic, way_round = np.zeros((n, 2), int), np.ones((n, 2))
    out = dict(p=np.zeros((n, T, 4)), g=np.zeros((n, T), int), point=np.zeros((n, T)), wrong=np.zeros((n, T, 6, 2)), taught=np.zeros((n, 2)), lead=np.zeros((n, T)), seat=np.zeros((n, T, 6), int))

    def reducible():
        """[life, learner, side]"""
        e = np.zeros((n, 6, 2))
        for side in (0, 1):
            true = .8*z["rule"][each, side, topic[:, side]]*way_round[:, side][:, None]
            e[:, :, side] = ((theta[:, each, side, topic[:, side]]-true[None])**2).mean(-1).T
        return e

    def move(meal, cost):
        nonlocal body, reserve, alive
        was, live = body, alive
        eaten = np.where(live, meal, 0.)
        b = np.minimum(body+eaten, 10.)
        r = reserve+(body+eaten-b)
        dead = live & (b+r <= cost)
        b = b-np.where(live, cost, 0.)
        need = np.clip(1-b, 0, r)
        b, r = np.where(live, np.where(dead, 0., b+need), body), np.where(live, np.where(dead, 0., r-need), reserve)
        body, reserve, alive = b, r, live & ~dead
        return np.where(how["still"] > 0, 0., hunger(was)-hunger(body)), live

    def learn(signal, live):
        nonlocal w, usual
        m = signal-usual
        w = np.where(live[:, None], np.clip((1-how["alpha"])[:, None]*w+1.5*m[:, None]*trace, -16, 16), w)
        usual = np.where(live, usual+.1*m, usual)

    for t in range(T):
        choice = t+1
        # the world
        for i, at in enumerate((49, 97, 145)):
            if choice == at:
                hit = np.flatnonzero(kind("world", 4))
                topic[hit, z["moves"][hit, i]] = i+1
        for i, at in enumerate((49, 81, 113, 145, 177)):
            if choice == at:
                hit = np.flatnonzero(kind("world", 2) & sided)
                topic[hit, unknown[hit]] = 4+i
        if choice == 129:
            hit = np.flatnonzero(kind("world", 1) & sided)
            topic[hit, known[hit]] = 2
            hit = np.flatnonzero(kind("world", 3) & sided)
            way_round[hit, known[hit]] *= -1
        round_ = kind("world", 5) & (z["turn"][:, t] < how["q"])
        way_round[round_, 1] *= -1
        if choice == 9:
            for which, code in enumerate((1, 2)):
                who = np.flatnonzero(kind("extra", code) & sided)
                page = np.full(n, (0, 3)[which])
                side = np.where(sided, unknown, 0)
                drill(side, page, z["extra"][everyone, system, side, which]*z["rule"][each, side, page][None, :, :, None], who)
            out["taught"] = reducible()[:, 0]
        # the choice
        q = np.exp(w-w.max(1, keepdims=True))
        p = q/q.sum(1, keepdims=True)
        draws = np.concatenate([np.take_along_axis(z["noise"][:, t, :3], z["place"], 1), z["noise"][:, t, 3:]], 1).astype(float)
        level = w+draws
        g = level.argmax(1) if force is None else force[:, t]
        ordered = np.sort(level, 1)
        out["lead"][:, t] = ordered[:, -1]-ordered[:, -2]
        out["p"][:, t], out["g"][:, t] = p, g
        # first move
        fed = how["reset"] > 0
        body, reserve = np.where(fed, 6., body), np.where(fed, 2., reserve)
        felt, live = move(0., .5625)
        trace = np.where(live[:, None], .8*trace+(np.arange(4) == g[:, None])-p, trace)
        learn(felt, live)
        # looking
        paid = (g < 3) & alive
        e = reducible()[:, 5]
        seat = np.stack([g, g, np.array([1, 0, 2, 3])[g], z["three"][:, t], z["two"][:, t], np.where(e[:, 1] > e[:, 0]+1e-5, 1, 0)])
        out["seat"][:, t] = np.where(paid, seat, 3).T
        point = np.zeros(n)
        for l in range(6):
            who = np.flatnonzero(paid)
            k = seat[l, who]
            j = z["number"][who, t, k]
            lawful = k < 2
            side = np.where(lawful, k, 0)
            page = np.where(lawful, topic[who, side], 0)
            truth = np.where(lawful, z["rule"][who, side, page, j]*way_round[who, side], 1)
            facing, follows = (z[key][who, system[l, who], t, k].astype(float) for key in ("facing", "follows"))
            pattern = facing*truth[:, None]*follows                                                    # what the individual sees: a direction and a pattern
            v, x = (facing*pattern).T
            v, x = np.where(how["swap"][who] > 0, x, v), np.where(how["swap"][who] > 0, v, x)
            old = theta[l, who, k, page, j]
            new = old+(x-old)/4
            if l:
                theta[l, who, k, page, j] = new
                continue
            gain = lambda v: ((v-old)**2-(v-new)**2)/3
            single, held = how["points"][who] == 5, stored[who, k, page, j]
            times = count[who, k, page, j]
            own = gain(v)
            value = np.choose(how["points"][who], [own, np.where(lawful, 4.12, -1.)/48*(9/16)**times, 7.24/144*(9/16)**times, gain(x), np.full(len(who), .05),
                                                   np.where(held != 0, gain(held), 0.), own*z["sign"][who, t], 4.12/48*(9/16)**times])
            if twist == "shuffled":                                              # reviewer: the point of another payer at the same choice
                value = value[rng.permutation(len(who))]
            elif twist == "expected":                                            # reviewer: the mean of the own point, without its sampling noise
                mean_ = np.where(lawful, .8, 0.)*truth
                value = (7*(old-mean_)**2-(1-mean_**2))/48
            elif twist == "many kept":                                           # reviewer: the own improvement, tested on endlessly many kept examples
                mean_ = np.where(lawful, .8, 0.)*truth
                value = ((old-mean_)**2-(new-mean_)**2)/3
            elif twist == "shuffled in place":                                   # reviewer: another payer at the same kind of place and choice
                value = value.copy()
                for k_ in range(3):
                    s_ = np.flatnonzero(k == k_)
                    value[s_] = value[s_[rng.permutation(len(s_))]]
            use = ~single | (held != 0)
            theta[l, who, k, page, j] = np.where(use, new, old)
            count[who, k, page, j] += use
            stored[who, k, page, j] = np.where(single & (held == 0), x, 0.)
            point[who] = value
        out["point"][:, t] = point
        # second move
        felt, live = move(1.125, .5625+how["fee"]*paid)
        trace = np.where(live[:, None], .8*trace, trace)
        learn(felt+how["beta"]*point, live)
        out["wrong"][:, t] = reducible()
    return dict(out, w=w, base=usual, body=body, reserve=reserve, alive=alive, theta=theta[0], count=count)
