"""Second calculation of experiment 20 and its extensions in float64 NumPy. Imports no model code."""
import numpy as np

from fluctlight.depth_reference import Lives, lack, soft

TIE, LOOSE, PLAIN, STEP = 1e-7, 1e-6, 1.125, .125


def seasons(u, hi, lo):
    """Signs of S, I, E, L written as a plain walk over the 63 boundaries."""
    shape = u.shape[:-1]
    out, now = np.ones((*shape, 4, 64), np.int8), np.ones((*shape, 4), np.int8)
    for b in range(63):
        often = u[..., 0] if b == 0 else hi[..., b] if b < 16 else None
        early = often < .1 if b < 16 else lo[..., b-16] < .001
        late = u[..., 0] < .1 if b == 0 else lo[..., b-1] < .001 if b < 48 else hi[..., b-47] < .1
        turn = u[..., b] < .1
        now[..., 0] = np.where(turn, -now[..., 0], now[..., 0])
        for w, gone in ((1, turn), (2, early), (3, late)):
            now[..., w] = np.where(gone, -1, now[..., w])
        out[..., b+1] = now
    return out


def blocks(a):
    out = np.full((*np.shape(a), 2, 12), -1, np.int8)
    for v in (3, 4, 5):
        out[np.asarray(a) == v] = [[1]*v+[-1]*(12-v), [1]+[-1]*6+[1]*(v-1)+[-1]*(6-v)]
    return out


def fading(alpha, lam, n):
    """Share left, summed update by update instead of in closed form."""
    left, gap, trace, out = 1., alpha, 1., []
    for h in range(n):
        out.append(left)
        for _ in range(2):
            trace *= lam
            left -= gap*trace
            gap *= 1-alpha
    return np.array(out)


def history(z, seen, meals, first=32, sync=True):
    """Follow recorded lives. sync: restart every room from the record. Returns the state at each opening."""
    n, rooms = z["marks"].shape
    me, kept, ready, at = Lives(n), None, np.zeros(n, bool), np.full(n, rooms-1)
    extra, worst = {k: np.zeros(n) for k in ("gain", "point")}, 0.
    active_at, gate_at, note = np.zeros(n, bool), np.zeros(n, int), np.zeros((n, rooms), np.int8)
    for t in range(rooms):
        food = meals(t)
        gain, point, active = me.room(z["marks"][:, t], z["labels"][:, t], z["noise"][:, t].astype(float),
                                      food, seen["gate"][:, t], seen["side"][:, t])
        note[:, t] = np.where(active, np.sign(food[np.arange(n), seen["gate"][:, t]]-PLAIN), 0)
        if t >= rooms-32:
            new = ~ready & active & (np.abs(point) >= .01)
            take = new | (~ready & (t == rooms-1))
            if kept is None:
                kept = me.copy()
            for k, v in me.__dict__.items():
                if isinstance(v, np.ndarray) and k != "i":
                    getattr(kept, k)[take] = v[take]
            extra["gain"][take], extra["point"][take] = gain[take], point[take]
            active_at[take], at[new], gate_at[take] = active[take], t, seen["gate"][take, t]
            ready |= new
        me.learn(active, gain+.5*point)
        for k, mine in dict(weights=me.w, trace=me.e, base=me.r).items():
            worst = max(worst, float(np.abs(mine-seen[k][:, t]).max()))
        if sync and (t+1) % sync == 0:                      # True: every room; 64: at the end of every period
            me.w, me.e, me.r = (seen[k][:, t].astype(float) for k in ("weights", "trace", "base"))
    kept.gain, kept.point, kept.active, kept.gate = extra["gain"], extra["point"], active_at, gate_at
    return dict(state=kept, ready=ready, at=at, near=me.near, worst=worst, note=note)


def pick(state, repeat, index=None):
    """Repeat each state for its futures."""
    who = state.copy()
    for k, v in state.__dict__.items():
        if isinstance(v, np.ndarray):
            v = v if index is None else v[index]
            setattr(who, k, np.repeat(v, repeat, 0))
    who.n = len(who.r)
    who.i, who.near = np.arange(who.n), 0
    return who


def follow(state, passed, rate, x, y, z, signs, lean, gate, side):
    """One branch for many futures, flat [life, room, ...]. Returns food and squared deficit per room."""
    who = state.copy()
    who.a, who.l = rate
    who.learn(who.active, who.gain+.5*who.point*passed)
    food, need = np.zeros(gate.shape), np.zeros(gate.shape)
    for t in range(gate.shape[1]):
        meals = PLAIN+STEP*signs[:, t, None]*lean
        gain, point, active = who.room(x[:, t], y[:, t], z[:, t].astype(float), meals, gate[:, t], side[:, t])
        food[:, t] = np.where(active, meals[who.i, np.maximum(gate[:, t], 0)], 0.)
        who.learn(active, gain+.5*point)
        need[:, t] = lack(who.b)
    return food, need, who


def sign(x):
    return np.where(np.abs(x) <= TIE, 0., np.sign(x))


def decide(own, lean, record, other, share, coin):
    """own: recorded weights, trace, base, phys, point as [n, ...]; record, other: [n, world, room]."""
    w, e = own["weights"][:, :3].astype(float), own["trace"][:, :3].astype(float)
    base, phys, point = (own[k].astype(float)[:, None] for k in ("base", "phys", "point"))
    off, on = np.clip(w+1.5*(phys-base)*e, -16, 16), np.clip(w+1.5*(phys+.5*point-base)*e, -16, 16)
    p, d = soft(off), on-off
    see = dict(delta=((soft(on)-p)*lean).sum(1), update=(d*lean).sum(1),
               first_order=(p*(d-(p*d).sum(1, keepdims=True))*lean).sum(1))
    long, count, last = record@share, record.sum(-1), record[..., -1]
    way, step = sign(see["delta"])[:, None], sign(see["update"])[:, None]
    full = np.ones_like(long)
    s = dict(short=way*full, reverse=-way*full, long=way*sign(long), point=sign(point)*full, update=step*full,
             end=way*sign(last), count=way*sign(count), update_long=step*sign(long),
             first_order_long=sign(see["first_order"])[:, None]*sign(long), swapped=way*sign(other@share),
             all_plus=way*full, cut=0*full, crossed=-way*sign(long), on=full, off=-full)
    c = coin[:, None]
    return {k: np.where(v > 0, 1, np.where(v < 0, 0, c)) for k, v in s.items()}, dict(see, long=long, count=count)
