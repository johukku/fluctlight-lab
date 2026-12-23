"""Second calculation of 19B and 19C in float64 NumPy. Imports no model code.

Recorded choices are followed, and each one is checked against this calculation. A choice may
differ only within NEAR of a tie; such cases are counted. Small differences grow exponentially
over hundreds of rooms, so 19B is checked room by room: every room starts from the recorded state.
"""
import numpy as np

NEAR = 1e-5
COST = .5625


def soft(w):
    e = np.exp(w-w.max(1, keepdims=True))
    return e/e.sum(1, keepdims=True)


def lack(b):
    return np.maximum(0., 1-b/10)**2


class Lives:
    """Many independent bodies and learners, advanced one room at a time."""
    def __init__(self, n, baseline=.1, decay=.8):
        self.a, self.l, self.n = baseline, decay, n
        self.i = np.arange(n)
        self.w, self.e = np.zeros((n, 6)), np.zeros((n, 6))
        self.r, self.b, self.s = np.zeros(n), np.full(n, 6.), np.full(n, 2.)
        self.k, self.th, self.v = np.zeros((n, 3), int), np.zeros((n, 3)), np.zeros((n, 3))
        self.alive, self.share = np.ones(n, bool), np.zeros((n, 3))
        self.near = 0

    def copy(self):
        o = object.__new__(Lives)
        o.__dict__ = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in self.__dict__.items()}
        return o

    def learn(self, who, reward):
        step = np.where(who, reward-self.r, 0.)
        self.w = np.clip(self.w+1.5*step[:, None]*self.e, -16, 16)
        self.r = self.r+self.a*step

    def act(self, meal):
        """Eat, pay, refill from the reserve. Returns the drop in squared deficit."""
        was, live = lack(self.b), self.alive
        into = np.minimum(meal, 10-self.b)
        b, s = self.b+into, self.s+meal-into
        stays = live & (b+s > COST)
        b = b-COST
        lift = np.minimum(s, np.maximum(0., 1-b))
        self.b, self.s, self.alive = np.where(stays, b+lift, 0.), np.where(stays, s-lift, 0.), stays
        return was-lack(self.b)

    def follow(self, ok, gap, name):
        """ok: the recorded choice agrees. gap: distance from a tie."""
        assert (ok | (gap < NEAR)).all(), (name, float(gap[~ok].max()))
        self.near += int((~ok).sum())

    def room(self, x, y, z, meals, gate, side):
        """Up to, but not including, the last update. Returns (physical reward, point, who acts)."""
        entered, i = self.alive.copy(), self.i
        assert np.array_equal(gate >= 0, entered)
        p, v = soft(self.w[:, :3]), self.w[:, :3]+z[:, :3]
        g = np.where(entered, gate, 0)
        self.follow(~entered | (v.argmax(1) == g), v.max(1)-v[i, g], "gate")
        score = np.eye(3)[g]-p
        self.e = np.where(entered[:, None], self.l*self.e+np.pad(score, ((0, 0), (0, 3))), self.e)
        self.share = np.where(entered[:, None], self.l*(self.l*self.share+p), self.share)
        self.learn(entered, self.act(np.zeros(self.n)))
        active = self.alive.copy()
        assert np.array_equal(side >= 0, active)
        q = self.w[i, 3+g]*x
        s = np.where(active, side, 0)
        self.follow(~active | ((q+z[:, 3] > 0) == s), np.abs(q+z[:, 3]), "side")
        add = np.zeros((self.n, 6))
        add[i, 3+g] = (s-1/(1+np.exp(-q)))*x
        self.e = np.where(active[:, None], self.l*self.e+add, self.e)
        gain = self.act(np.where(active, meals[i, g], 0.))
        xy, old, held = x*y[i, g], self.th[i, g], self.v[i, g]
        train = self.k[i, g] % 2 == 1
        new = np.where(train, old+.25*(xy-old), old)
        point = np.where(train & active, ((held-old)**2-(held-new)**2)/np.maximum(1, (self.k > 0).sum(1)), 0.)
        self.th[i[active], g[active]] = new[active]
        hold = active & ~train
        self.v[i[hold], g[hold]] = xy[hold]
        self.k[i[active], g[active]] += 1
        return np.where(active, gain, 0.), point, active


def owner(z, seen, ages, window=32, opening=.01, stale=32):
    """Check 19B lives given flat inputs [life, ...] and rebuild what is read at each age."""
    n, rooms = z["marks"].shape
    me, before, worst = Lives(n), [], 0.
    got = {a: dict(ready=np.zeros(n, bool), at=np.zeros(n, int), off=np.zeros((n, 3)), d=np.zeros((n, 3)),
                   point=np.zeros(n), share=np.zeros((n, 3)), stale=np.zeros((n, 3))) for a in ages}
    for t in range(rooms):
        before.append(soft(me.w[:, :3]))
        gain, point, active = me.room(z["marks"][:, t], z["labels"][:, t], z["noise"][:, t].astype(float),
                                      z["meals"], seen["gate"][:, t], seen["side"][:, t])
        off = np.clip(me.w+1.5*np.where(active, gain-me.r, 0.)[:, None]*me.e, -16, 16)[:, :3]
        me.learn(active, gain+.5*point)
        for a, r in got.items():
            if a-1 <= t < a-1+window:
                new = ~r["ready"] & active & (np.abs(point) >= opening)
                for k, v in dict(at=np.full(n, t), off=off, d=me.w[:, :3]-off, point=point, share=me.share,
                                 stale=before[max(t-stale, 0)]).items():
                    r[k][new] = v[new]
                r["ready"] |= new
        for k, mine in dict(weights=me.w, trace=me.e, base=me.r).items():
            worst = max(worst, float(np.abs(mine-seen[k][:, t]).max()))
        me.w, me.e, me.r = (seen[k][:, t].astype(float) for k in ("weights", "trace", "base"))
    return got, me.near, worst


def lasting(z, seen, at, runs, rich=.125):
    """Replay 19C states and their raw futures [state, future, room]. Returns effects per future."""
    n, rooms = z["marks"].shape
    me, kept = Lives(n), None
    flat = np.full((n, 3), 1.125)
    m, h = z["next_marks"].shape[1:]
    for t in range(rooms):
        gain, point, active = me.room(z["marks"][:, t], z["labels"][:, t], z["noise"][:, t].astype(float),
                                      flat, seen["gate"][:, t], seen["side"][:, t])
        here = me.copy()
        here.gain, here.point = gain, point
        if kept is None:
            kept = here
        else:
            now = at == t
            for k, v in here.__dict__.items():
                if isinstance(v, np.ndarray) and k != "i":
                    getattr(kept, k)[now] = v[now]
        me.learn(active, gain+.5*point)

    def many(a):
        return np.repeat(a, m, 0)
    base = kept.copy()
    for k, v in kept.__dict__.items():
        if isinstance(v, np.ndarray):
            setattr(base, k, many(v))
    base.n, base.i = n*m, np.arange(n*m)
    lean = many(z["lean"])
    out, near = {}, me.near
    for world, arms in runs.items():
        for arm, rec in arms.items():
            who = base.copy()
            who.near = 0
            who.learn(who.alive, base.gain+(.5*base.point if arm != "off" else 0.))
            if arm == "deaf":
                who.r = base.r+who.a*(base.gain-base.r)
            weights, need = [], []
            for t in range(h):
                s = 0. if world == "flat" else -1. if world == "swap" and t else 1.
                weights.append(who.w[:, :3].copy())
                gain, point, active = who.room(z["next_marks"][:, :, t].ravel(), z["next_labels"][:, :, t].reshape(-1, 3),
                                               z["next_noise"][:, :, t].reshape(-1, 4).astype(float), 1.125+rich*s*lean,
                                               rec["gate"][:, :, t].ravel(), rec["side"][:, :, t].ravel())
                who.learn(active, gain+.5*point)
                need.append(lack(who.b))
            near += who.near
            out[world, arm] = np.stack(weights, 1).reshape(n, m, h, 3), np.stack(need, 1).reshape(n, m, h)
    return out, near
