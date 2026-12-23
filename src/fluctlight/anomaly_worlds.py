"""Experiment 21: three ways to change, and what can be guessed from a record of signs. NumPy only.

Neighbouring periods differ equally often in every world. What an anomaly means differs:
A  an exception now and then, and rarely a real change     once: hold     twice: change
B  every change stays                                      once: change   twice: change
C  a new state lasts two periods and then mostly ends      once: change   twice: hold
"""
import numpy as np

WORLDS = "ABC"
SLOW, NOISE = .02, .10                                       # world A of the original plan
CHANGE = SLOW*((1-NOISE)**2+NOISE**2)+(1-SLOW)*2*NOISE*(1-NOISE)                # .1928
BACK = .8                                                    # world C: how often a new state ends after its second period
RIGHT = np.array([[1, -1], [-1, -1], [-1, 1]])               # [world, (after one, after two)]: +1 hold, -1 change
ENDINGS = np.array([[1]*7+[-1], [-1]*7+[1], [1]*6+[-1]*2, [-1]*6+[1]*2], np.int8)   # one, one, two, two
FORGET = tuple(np.round(np.arange(0, 1.01, .05), 2))
RATES = tuple(np.round(np.arange(.05, .51, .05), 2))


def lasting():
    """World C: chance that a state ends after its first, second and any later period. Mean length 1/CHANGE."""
    return np.array([0., BACK, 1/((1/CHANGE-2*BACK)/(1-BACK)-2)])


def chain(world):
    """Hidden states, padded to six: where they go, how often each shows +, where a fresh start lands."""
    go, plus, start = np.zeros((6, 6)), np.zeros(6), np.zeros(6)
    if world == "C":                                        # three ages of a + state, then three of a - state
        end = lasting()
        left = np.cumprod(np.append(1., 1-end[:2]))/np.array([1., 1., end[2]])
        for age in range(3):
            for own, other in ((0, 3), (3, 0)):
                go[own+age, own+min(age+1, 2)] += 1-end[age]
                go[own+age, other] = end[age]
        plus[:3], start[:] = 1., np.tile(left/left.sum()/2, 2)
    else:
        a, e = dict(A=(SLOW, NOISE), B=(CHANGE, 0.))[world]
        go[:2, :2], plus[:2], start[:2] = [[1-a, a], [a, 1-a]], (1-e, e), .5
    return go, plus, start


CHAINS = tuple(np.stack(v) for v in zip(*(chain(w) for w in WORLDS)))


def history(u, v):
    """Signs [..., world, period] from shared draws u (hidden state) and v (what shows), both [..., period]."""
    go, plus, start = CHAINS
    n = len(WORLDS)
    state, out, w = None, [], np.arange(n)
    for t in range(u.shape[-1]):
        q = np.broadcast_to(start, (*u.shape[:-1], n, 6)) if t == 0 else go[w, state]
        top = np.cumsum(q, -1)
        top[..., 1:] = np.where(top[..., 1:] > 1-1e-12, 2., top[..., 1:])
        state = (u[..., t, None, None] >= top).sum(-1)
        out.append(np.where(v[..., t, None] < plus[w, state], 1, -1))
    return np.stack(out, -1).astype(np.int8)


def expect(belief, sign, go, plus, xp=np):
    """One step of the exact filter, one world. sign 0 = not seen. Belief about the next period."""
    b = belief*xp.where(sign == 0, 1., xp.where(sign > 0, plus, 1-plus))
    return (b/b.sum()) @ go


def chance(signs, world):
    """P(next is +) after a fresh start and these signs [..., n], and the likelihood of the signs. 0 = not seen."""
    go, plus, start = (c[world] for c in CHAINS)
    b, like = np.broadcast_to(start, (*signs.shape[:-1], 6)), np.ones(signs.shape[:-1])
    for t in range(signs.shape[-1]):
        s = signs[..., t, None]
        b = b*np.where(s == 0, 1., np.where(s > 0, plus, 1-plus))
        total = b.sum(-1, keepdims=True)
        like, b = like*total[..., 0], (b/np.maximum(total, 1e-300)) @ go
    return b @ plus, like


# ---- what an individual can count in its own record. seen: [..., period], 0 = not seen ----

def shapes(a, b, c, e):
    """Four neighbouring periods, newest last: one anomaly (s,s,-s) or two (s,s,-s,-s)."""
    return (b != 0) & (b == c) & (e == -c), (a != 0) & (a == b) & (c == -b) & (e == c)


def tokens(seen):
    """Votes after one and after two anomalies: +1 went back, -1 stayed. Returns sums and counts, [..., 2]."""
    s = np.concatenate([np.zeros((*seen.shape[:-1], 1), seen.dtype), seen], -1).astype(int)
    a, b, c, e, now = (s[..., i:s.shape[-1]-4+i] for i in range(5))
    one, two = shapes(a, b, c, e)
    votes = np.stack([np.where(one, now*c, 0), np.where(two, now*b, 0)], -1)
    return votes.sum(-2), (votes != 0).sum(-2)


def newest(seen):
    """The most recent sign that was seen (0 if none)."""
    at = seen.shape[-1]-1-np.argmax(seen[..., ::-1] != 0, -1)
    return np.take_along_axis(seen, at[..., None], -1)[..., 0].astype(int)


def after(seen, first, second):
    """Read the last four periods with a stance for one and for two anomalies: +1 hold, -1 change, 0 newest."""
    s = seen.astype(int)
    a, b, c, e = (s[..., i] for i in (-4, -3, -2, -1))
    one, two = shapes(a, b, c, e)
    last = newest(seen)
    return np.where(one & (np.asarray(first) != 0), c*np.sign(first), np.where(two & (np.asarray(second) != 0), b*np.sign(second), last))


def table(seen, late, k):
    """No idea of an anomaly: for every pattern of the last k periods, did the next one equal the newest?"""
    def code(x):                                            # which of the k-1 older signs equal the newest
        return sum(((x[..., i] == x[..., -1]).astype(int) << i) for i in range(k-1)), (x != 0).all(-1)
    n = seen.shape[-1]
    count = np.zeros((*seen.shape[:-1], 2**(k-1)), int)
    for t in range(k, n):
        c, ok = code(seen[..., t-k:t])
        vote = np.where(ok, seen[..., t].astype(int)*seen[..., t-1], 0)
        np.put_along_axis(count, c[..., None], np.take_along_axis(count, c[..., None], -1)+vote[..., None], -1)
    c, ok = code(late[..., -k:])
    vote = np.where(ok, np.take_along_axis(count, c[..., None], -1)[..., 0], 0)
    last = newest(late)
    return np.where(vote < 0, -last, last)


def guesses(life, late, room_sums):
    """Every rule's guess at the next sign: [n, world] in {-1, 0, 1}; 0 = coin.

    life: the 64 periods that make the memory; late: the 8 just before the decision; room_sums: 20C's tally per period.
    """
    last, whole = newest(late), np.concatenate([life, late], -1).astype(float)

    def lead(x):
        return np.where(np.abs(x) < 1e-9, last, np.sign(x)).astype(int)
    t, _ = tokens(life)
    pairs = (life[..., 1:] != 0) & (life[..., :-1] != 0)
    rate = (pairs & (life[..., 1:] != life[..., :-1])).sum(-1)/np.maximum(pairs.sum(-1), 1)
    out = dict(two_tokens=after(late, t[..., 0], t[..., 1]), one_token=after(late, t[..., 0], 0*t[..., 1]), newest=last,
               opposite=-last, rooms_tally=lead(room_sums.sum(-1)), votes=lead(whole.sum(-1)), votes_late=lead(late.sum(-1)),
               last3=lead(late[..., -3:].sum(-1)), last5=lead(late[..., -5:].sum(-1)))
    for r in FORGET:
        out[f"forget{r:.2f}"] = lead(whole @ r**np.arange(whole.shape[-1]-1, -1, -1.))
        out[f"forget{r:.2f}_late"] = lead(late.astype(float) @ r**np.arange(7, -1, -1.))
    for a, b in ((1, 1), (1, -1), (-1, 1)):
        out[f"fixed_{'hold' if a > 0 else 'change'}_{'hold' if b > 0 else 'change'}"] = after(late, a, b)
    for r in RATES:
        out[f"rate_over{r:.2f}_flip"] = np.where(rate > r, -last, last)
        out[f"rate_under{r:.2f}_flip"] = np.where(rate < r, -last, last)
        out[f"rate_over{r:.2f}_hold"] = np.where(rate > r, after(late, 1, -1), last)
        out[f"rate_under{r:.2f}_hold"] = np.where(rate < r, after(late, 1, -1), last)
    return out, t


def references(life, late, late_true):
    """Not available to the individual: the world's rule, and an exact reader of its own record that knows the three rules."""
    side = np.empty((*life.shape[:-1], len(WORLDS), 2))
    for w in range(len(WORLDS)):
        guess, like = chance(late, w)
        side[..., w, 0], side[..., w, 1] = np.log(np.maximum(chance(life, w)[1]*like, 1e-300)), guess
    weight = np.exp(side[..., 0]-side[..., 0].max(-1, keepdims=True))
    mixed = (weight*side[..., 1]).sum(-1)/weight.sum(-1)
    known = np.stack([chance(late_true[:, w], w)[0] for w in range(len(WORLDS))], 1)
    sign = lambda x: np.where(np.abs(x-.5) < 1e-9, 0, np.sign(x-.5)).astype(int)
    return dict(reader=sign(mixed), world_known=sign(known)), known
