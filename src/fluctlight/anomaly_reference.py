"""Second calculation of experiments 21, 21B and 21C in float64 NumPy. Imports no model code and not the rule layer."""
import numpy as np

from fluctlight.depth_reference import Lives, lack, soft   # noqa: F401
from fluctlight.durable_reference import follow, history as retrace, pick   # noqa: F401 (used by exp21.py)

A, E = .02, .1
C = A*(.81+.01)+.98*.18


def worlds(u, v):
    """Signs of A, B, C written as three plain stories, one unit at a time axis. u, v: [unit, period]."""
    n, periods = u.shape
    out = np.empty((n, 3, periods), np.int8)
    tail = 1/((1/C-1.6)/.2-2)
    size = np.array([1., 1., .2/tail])
    size = np.cumsum(size/size.sum()/2)
    for t in range(periods):
        a, b = u[:, t], v[:, t]
        if t == 0:
            base, sign = np.where(a < .5, 1, -1), np.where(a < .5, 1, -1)
            side = np.where(a < .5, 1, -1)
            age = np.minimum((np.where(a < .5, a, a-.5)[:, None] >= size[None]).sum(1), 2)
        else:                                               # the shared draw walks the states in one fixed order
            base = np.where(base > 0, np.where(a < 1-A, 1, -1), np.where(a < A, 1, -1))
            sign = np.where(sign > 0, np.where(a < 1-C, 1, -1), np.where(a < C, 1, -1))
            end = np.array([0., .8, tail])[age]
            left = np.where(side > 0, a >= 1-end, a < end)
            side, age = np.where(left, -side, side), np.where(left, 0, np.minimum(age+1, 2))
        out[:, 0, t] = np.where(b < np.where(base > 0, 1-E, E), 1, -1)
        out[:, 1, t], out[:, 2, t] = sign, side
    return out


def next_plus(signs, world):
    """P(next is +) by carrying the joint weight of every hidden path end. signs: [n, period], 0 = not seen."""
    n = len(signs)
    if world < 2:
        a, e = ((A, E), (C, 0.))[world]
        up, down = np.full(n, .5), np.full(n, .5)
        for s in signs.T:
            up, down = up*np.where(s == 0, 1, np.where(s > 0, 1-e, e)), down*np.where(s == 0, 1, np.where(s > 0, e, 1-e))
            up, down = up*(1-a)+down*a, up*a+down*(1-a)
        return (up*(1-e)+down*e)/(up+down)
    tail = 1/((1/C-1.6)/.2-2)
    m = np.tile(np.array([1., 1., .2/tail]), (n, 2, 1))
    for s in signs.T:
        m[:, 0] *= (s >= 0)[:, None]
        m[:, 1] *= (s <= 0)[:, None]
        turn = .8*m[..., 1]+tail*m[..., 2]
        m = np.stack([turn[:, ::-1], m[..., 0], .2*m[..., 1]+(1-tail)*m[..., 2]], -1)
        m = m/m.sum((1, 2), keepdims=True)
    return m[:, 0].sum(1)


def votes(seen):
    """Two tokens of one record, counted period by period from a written list."""
    first = second = 0
    for t in range(3, len(seen)):
        now, x = seen[t], seen[:t]
        if 0 not in (now, *x[-3:]) and x[-3] == x[-2] != x[-1]:
            first += 1 if now == x[-2] else -1
        if t >= 4 and 0 not in (now, *x[-4:]) and x[-4] == x[-3] != x[-2] == x[-1]:
            second += 1 if now == x[-3] else -1
    return first, second


def read(late, first, second):
    """The guess from the last periods and two tokens."""
    x = [int(v) for v in late]
    known = [v for v in x if v]
    if not known:
        return 0
    if 0 not in x[-3:] and x[-3] == x[-2] != x[-1] and first:
        return x[-2] if first > 0 else x[-1]
    if 0 not in x[-4:] and x[-4] == x[-3] != x[-2] == x[-1] and second:
        return x[-3] if second > 0 else x[-1]
    return known[-1]


# ---- 21C ----

class Minds(Lives):
    """Lives with further entrance features. w and e hold three entrances, three sides, then one weight per source."""
    def __init__(self, n, sources):
        super().__init__(n)
        self.w, self.e = np.zeros((n, 6+sources)), np.zeros((n, 6+sources))

    def enter(self, x, y, z, meals, gate, side, extra, near, beta=.5):
        """One room up to the last update. near: how far from a tie a recorded choice may differ."""
        live, i, k = self.alive.copy(), self.i, self.w.shape[1]
        assert np.array_equal(gate >= 0, live)
        value = self.w[:, :3]+np.einsum("nj,njk->nk", self.w[:, 6:], extra)
        p, v, g = soft(value), value+z[:, :3], np.where(live, gate, 0)
        self.agree(~live | (v.argmax(1) == g), v.max(1)-v[i, g], near)
        score = np.zeros((self.n, k))
        score[:, :3] = np.eye(3)[g]-p
        score[:, 6:] = extra[i, :, g]-np.einsum("njk,nk->nj", extra, p)
        self.e = np.where(live[:, None], .8*self.e+score, self.e)
        self.learn(live, self.act(np.zeros(self.n)))
        active = self.alive.copy()
        assert np.array_equal(side >= 0, active)
        q, s = self.w[i, 3+g]*x, np.where(active, side, 0)
        self.agree(~active | ((q+z[:, 3] > 0) == s), np.abs(q+z[:, 3]), near)
        add = np.zeros((self.n, k))
        add[i, 3+g] = (s-1/(1+np.exp(-q)))*x
        self.e = np.where(active[:, None], .8*self.e+add, self.e)
        food = np.where(active, meals[i, g], 0.)
        gain = np.where(active, self.act(food), 0.)
        xy, old, held = x*y[i, g], self.th[i, g], self.v[i, g]
        train = self.k[i, g] % 2 == 1
        new = np.where(train, old+.25*(xy-old), old)
        point = np.where(train & active, ((held-old)**2-(held-new)**2)/np.maximum(1, (self.k > 0).sum(1)), 0.)
        self.th[i[active], g[active]] = new[active]
        hold = active & ~train
        self.v[i[hold], g[hold]] = xy[hold]
        self.k[i[active], g[active]] += 1
        self.learn(active, gain+beta*point)
        return food, g, active

    def agree(self, ok, gap, near):
        assert (ok | (gap < near)).all(), float(gap[~ok].max())
        self.near += int((~ok).sum())


ORDER = ("latest", "tally", "other", "one", "two", "sham_other", "sham_one", "sham_two", "tokens", "best", "odds", "taste",
         "today", "truth")


def lifetimes(z, signs, other, leans, world, use, wait, gate, side, state, near=1e-3, step=16, beta=.5):
    """Follow recorded lives of 21C. All arrays start with the life; state: weights, trace, base after every `step` rooms."""
    n, periods = signs.shape
    me = Minds(n, len(ORDER))
    seen, strange, i = np.zeros((n, 0), int), np.zeros((n, 0), int), np.arange(n)
    looks, worst = use[:, ORDER.index("today")] > 0, 0.
    food, ends = np.zeros((n, periods)), np.zeros((n, periods), bool)
    for q in range(periods):
        pad = np.concatenate([np.zeros((n, 4), int), seen], 1)
        shape = np.array([label(r[-4:]) for r in pad])
        odd = np.array([label(r[-4:]) for r in np.concatenate([np.zeros((n, 4), int), strange], 1)])
        last = pad[:, -1]
        guess = np.empty(n, int)
        for j in range(n):
            a, b = votes(list(seen[j]))
            x = pad[j, -4:]
            guess[j] = (x[-2]*np.sign(a) if shape[j] == 1 and a else x[-3]*np.sign(b) if shape[j] == 2 and b else x[-1])
        chance = np.empty(n)
        for w in range(3):
            who = world == w
            chance[who] = next_plus(seen[who], w) if q else .5
        level = np.zeros((n, len(ORDER)))
        level[:, 0], level[:, 1] = last, np.sign(seen.sum(1))
        for c in range(3):
            level[:, 2+c], level[:, 5+c] = last*(shape == c), last*(odd == c)
        level[:, 8], level[:, 9], level[:, 10] = guess, np.where(np.abs(chance-.5) < 1e-6, 0, np.sign(chance-.5)), 2*chance-1
        today, tasted, lean = np.zeros(n, int), np.zeros((n, 3)), leans[i, q].astype(float)
        for t in range(64):
            now = 1 if t == 0 else signs[:, q]
            told = np.where(looks & (t >= wait), today, 0)
            x = np.where((told == 0)[:, None], level, 0.)
            x[:, 12], x[:, 13] = told, now
            extra = x[:, :, None]*lean[:, None]
            extra[:, 11] = tasted
            extra = extra*use[:, :, None]*(t > 0)
            r = q*64+t
            ate, g, active = me.enter(z["marks"][:, r], z["labels"][:, r], z["noise"][:, r].astype(float),
                                      1.125+.125*(np.asarray(now)*np.ones(n))[:, None]*lean, gate[:, r], side[:, r], extra, near, beta)
            taste = np.where(active, np.sign(ate-1.125), 0)
            note = (taste*lean[i, g]*(t > 0)).astype(int)
            today = np.where(note != 0, note, today)
            tasted[i[active], g[active]] = taste[active]
            food[:, q] += ate
            if (r+1) % step == 0:
                k, had = me.w.shape[1], state[:, r//step]
                worst = max(worst, float(np.abs(np.concatenate([me.w, me.e, me.r[:, None]], 1)-had).max()))
                me.w, me.e, me.r = (had[:, a].astype(float) for a in (slice(0, k), slice(k, 2*k), 2*k))
        seen, strange = np.concatenate([seen, today[:, None]], 1), np.concatenate([strange, other[:, q:q+1]], 1)
        ends[:, q] = me.alive
    return dict(food=food, alive=ends, seen=seen, worst=worst, near=me.near)


def label(x):
    """0 neither, 1 one anomaly at the end, 2 two in a row."""
    a, b, c, d = (int(v) for v in x)
    if 0 not in (b, c, d) and b == c != d:
        return 1
    return 2 if 0 not in (a, b, c, d) and a == b != c == d else 0
