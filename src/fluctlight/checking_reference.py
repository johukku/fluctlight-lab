"""Second calculation of experiments 22 and 22B in float64 NumPy. Imports no model code and not the rule layer.

Recorded choices are followed; each one must agree with this calculation or lie within `near` of a tie.
Weights: 0-2 entrances, 3-5 sides, 6-8 memory (neither, one, two), 9 today's sign, 10 the bought cue, 11-13 paying.
"""
import numpy as np

from fluctlight.anomaly_reference import label, next_plus, worlds   # noqa: F401 (used by exp22.py)
from fluctlight.depth_reference import COST, Lives, lack, soft

FIELDS = ("base", "usual", "then", "joy")


class Payers(Lives):
    def __init__(self, n, way):
        super().__init__(n)
        self.way = {k: np.asarray(v, float) for k, v in way.items()}
        self.s = 2+self.way["stock"].copy()
        self.w, self.e, self.score = (np.zeros((n, 14)) for _ in range(3))
        self.usual, self.then, self.joy = (np.zeros(n) for _ in range(3))
        self.says, self.kept, self.heard = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3), int)
        self.past, self.goal = np.zeros((n, 4), int), np.zeros(n, int)

    def act(self, meal, extra=0.):
        was, live, cost = lack(self.b), self.alive, COST+extra
        into = np.minimum(meal, 10-self.b)
        b, s = self.b+into, self.s+meal-into
        stays = live & (b+s > cost)
        lift = np.minimum(s, np.maximum(0., 1-(b-cost)))
        self.b, self.s, self.alive = np.where(stays, b-cost+lift, 0.), np.where(stays, s-lift, 0.), stays
        return was-lack(self.b)

    def tie(self, ok, gap, near):
        assert (ok | (gap < near)).all(), float(gap[~ok].max())
        self.near += int((~ok).sum())

    def wish(self, kind, lean):
        w, i, out = self.way, self.i, np.empty(self.n)
        value = self.w[:, :3]+(self.w[i, 6+kind]*w["gain"]*self.past[:, 3])[:, None]*lean
        sure = soft(value).max(1)
        for j in range(self.n):
            mode = int(w["mode"][j])
            if mode == 0:
                out[j] = w["gain"][j]*self.w[j, 11+kind[j]]
            elif mode == 1:
                c = w["table"][j, kind[j]]
                out[j] = -1e9 if c <= 0 else 1e9 if c >= 1 else np.log(c/(1-c))
            else:
                out[j] = 1e9 if (self.b[j] if mode == 2 else sure[j]) < w["limit"][j] else -1e9
        return out

    def day(self, x, y, z, pay, coin, lean, sign, gate, side, paid, rooms, lock, near, upto=None, sync=None):
        """x, gate, side: [life, room]; paid, pay, coin, sign: [life]. sync(t) is called after each room."""
        n, i, w = self.n, self.i, self.way
        kind, newest = np.array([label(r) for r in self.past]), self.past[:, 3]
        today, cue = np.zeros(n, int), np.zeros(n, int)
        food, own = np.zeros((n, upto or rooms)), w["own_cue"] > 0
        for t in range(upto or rooms):
            live = self.alive.copy()
            assert np.array_equal(gate[:, t] >= 0, live)
            # which inputs speak
            told = today if t > lock else np.zeros(n, int)
            ring = np.where((w["late"] > 0) & (t <= 1), 0, cue)
            told = np.where(~own & (told == 0), ring, told)
            level = np.zeros((n, 5))
            level[i, kind] = np.where(told == 0, newest*w["gain"], 0)
            level[:, 3] = told
            level[:, 4] = np.where(own & (told == 0), ring*w["gain"], 0)
            feat = level[:, :, None]*lean[:, None]*(t > 0)
            value = self.w[:, :3]+(self.w[:, 6:11, None]*feat).sum(1)
            p, g = soft(value), np.where(live, gate[:, t], 0)
            grade = np.zeros((n, 14))
            if 2 <= t <= lock:
                assert (~live | (g == self.goal)).all()
            else:
                v = value+z[:, t, :3]
                self.tie(~live | (v.argmax(1) == g), v.max(1)-v[i, g], near)
                grade[:, :3] = np.eye(3)[g]-p
                grade[:, 6:11] = feat[i, :, g]-(feat*p[:, None]).sum(2)
            slow = (w["night_gate"] > 0) & (t == 1)
            self.e = np.where(live[:, None], .8*self.e+grade*~slow[:, None], self.e)
            self.score = (0 if t == 0 else self.score)+grade*slow[:, None]
            if t == 1:
                self.goal = np.where(live, g, self.goal)
            self.learn(live, self.act(np.zeros(n)))
            active = self.alive.copy()
            assert np.array_equal(side[:, t] >= 0, active)
            q, s = self.w[i, 3+g]*x[:, t], np.where(active, side[:, t], 0)
            self.tie(~active | ((q+z[:, t, 3] > 0) == s), np.abs(q+z[:, t, 3]), near)
            add, extra = np.zeros((n, 14)), np.zeros(n)
            add[i, 3+g] = (s-1/(1+np.exp(-q)))*x[:, t]
            if t == 0:
                self.then = np.where(live, lack(self.b), self.then)
                hope = self.wish(kind, lean)
                self.tie(~active | ((hope+pay > 0) == paid), np.abs(hope+pay), near)
                extra, vote = w["price"]*(paid & active), np.zeros((n, 14))
                vote[i, 11+kind] = w["gain"]*(paid-1/(1+np.exp(-np.clip(hope, -50, 50))))*(w["mode"] == 0)
                late = (w["night_pay"] > 0)[:, None]
                add, self.score = add+vote*~late, self.score+vote*late
            self.e = np.where(active[:, None], .8*self.e+add, self.e)
            now = 1 if t == 0 else sign
            meal = np.where(active, 1.125+.125*now*lean[i, g], 0.)
            gain = np.where(active, self.act(meal, extra), 0.)
            food[:, t] = meal
            # the forecast at the entrance
            xy, old, held = x[:, t]*y[i, t, g], self.th[i, g], self.v[i, g]
            train = self.k[i, g] % 2 == 1
            new = np.where(train, old+.25*(xy-old), old)
            point = np.where(train & active, ((held-old)**2-(held-new)**2)/np.maximum(1, (self.k > 0).sum(1)), 0.)
            self.th[i[active], g[active]], hold = new[active], active & ~train
            self.v[i[hold], g[hold]] = xy[hold]
            self.k[i[active], g[active]] += 1
            # the forecast of the cue
            joy = np.zeros(n)
            if t == 0:
                got, said = paid & self.alive, np.where(w["useful"] > 0, sign, coin)
                same = np.where(newest == 0, 1, newest)*said
                old, held, train = self.says[i, kind], self.kept[i, kind], self.heard[i, kind] % 2 == 1
                new = np.where(train, old+.25*(same-old), old)
                better = np.where(train, ((held-old)**2-(held-new)**2)/np.maximum(1, (self.heard > 0).sum(1)), 0.)
                joy = np.where(got, w["surprise"]*(same-old)**2+w["progress"]*better, 0.)
                self.says[i[got], kind[got]] = new[got]
                hold = got & ~train
                self.kept[i[hold], kind[hold]] = same[hold]
                self.heard[i[got], kind[got]] += 1
                cue = np.where(got, said, 0)
                at_once = np.where(w["night_pay"] > 0, 0., joy)
                self.joy, joy = np.where(live, joy-at_once, self.joy), at_once
            else:
                taste = np.where(active, np.sign(meal-1.125)*lean[i, g], 0).astype(int)
                today = np.where(taste != 0, taste, today)
            self.learn(active, gain+w["beta"]*point+joy)
            if t == rooms-1:
                who = self.alive & ((w["night_gate"] > 0) | (w["night_pay"] > 0))
                step = np.where(who, self.then-lack(self.b)+self.joy-self.usual, 0.)
                self.w = np.clip(self.w+1.5*step[:, None]*self.score, -16, 16)
                self.usual = self.usual+.1*step
                seen = np.where((today == 0) & ~own, cue, today)
                self.past = np.where(live[:, None], np.concatenate([self.past[:, 1:], seen[:, None]], 1), self.past)
            if sync:
                sync(t)
        return food

    def state(self):
        return np.concatenate([self.w, self.e, self.score, np.stack([self.r, self.usual, self.then, self.joy], 1)], 1)

    def load(self, rows):
        rows = rows.astype(float)
        self.w, self.e, self.score = rows[:, :14].copy(), rows[:, 14:28].copy(), rows[:, 28:42].copy()
        self.r, self.usual, self.then, self.joy = rows[:, 42:].T.copy()


def lifetimes(z, signs, way, seen, rooms, lock, near=1e-3, every=16):
    """Follow recorded lives, all arrays [life, ...]; restarted from the record every 16 rooms."""
    n, days = signs.shape
    me, food, ends, worst = Payers(n, way), np.zeros((n, days)), np.zeros((n, days), bool), [0.]
    for d in range(days):
        a = d*rooms

        def sync(t):
            if (a+t+1) % every == 0:
                had = seen["state"][:, (a+t)//every]
                worst[0] = max(worst[0], float(np.abs(me.state()-had)[me.alive].max(initial=0.)))
                me.load(had)
        at = slice(a, a+rooms)
        food[:, d] = me.day(z["marks"][:, at], z["labels"][:, at], z["noise"][:, at].astype(float), z["pay"][:, d].astype(float), z["coins"][:, d],
                            z["leans"][:, d], signs[:, d], seen["gate"][:, at], seen["side"][:, at], seen["paid"][:, a], rooms, lock, near, sync=sync).sum(1)
        ends[:, d] = me.alive
    return dict(food=food, alive=ends, worst=worst[0], near=me.near, me=me)


def copies(kept, past, z, way, seen, rooms, lock, upto, near=1e-3):
    """Follow recorded copies in the common body for `upto` rooms, without restarting."""
    me = Payers(len(past), way)
    me.w, me.th, me.v, me.k = (kept[k].astype(t) for k, t in (("w", float), ("theta", float), ("held", float), ("visits", int)))
    me.says, me.kept, me.heard, me.usual = (kept[k].astype(t) for k, t in (("says", float), ("kept", float), ("heard", int), ("usual", float)))
    me.past = past.astype(int)
    food = me.day(z["marks"], z["labels"], z["noise"].astype(float), z["pay"].astype(float), z["coins"], z["leans"], z["sign"],
                  seen["gate"], seen["side"], seen["paid"], rooms, lock, near, upto)
    return dict(locked=food[:, 1:lock+1].sum(1), w=me.w, near=me.near, left=me.b+me.s)


def table(world, kind):
    """P(the next sign is the older one again) by adding up every hidden path, written without matrices."""
    signs = [1, 1, -1] if kind == 1 else [1, 1, -1, -1]
    if world == 2:                                              # a state is (sign, age); mean length as in the other worlds
        change = .02*(.81+.01)+.98*.18
        tail = 1/((1/change-1.6)/.2-2)
        size = [1., 1., .2/tail]
        paths = {(s, a): size[a]/sum(size)/2 for s in (1, -1) for a in range(3)}
        stop = lambda a: (0., .8, tail)[a]
        move = lambda k: (((-k[0], 0), stop(k[1])), ((k[0], min(k[1]+1, 2)), 1-stop(k[1])))
        show = lambda k, s: float(k[0] == s)
    else:
        turn, miss = ((.02, .1), (.02*(.81+.01)+.98*.18, 0.))[world]
        paths = {1: .5, -1: .5}
        move = lambda k: ((-k, turn), (k, 1-turn))
        show = lambda k, s: 1-miss if k == s else miss
    for s in signs:
        shown, paths = {k: p*show(k, s) for k, p in paths.items()}, {}
        for k, p in shown.items():
            for j, q in move(k):
                paths[j] = paths.get(j, 0.)+p*q
    return sum(p*show(k, 1) for k, p in paths.items())/sum(paths.values())
