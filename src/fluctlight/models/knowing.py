"""Where does one go to learn, and does a place lose its pull once it is known? (experiments 24 and 24B to 24E)

192 times: go to a place with rules (L or R), to a place of coin tosses (N), or do not look. Looking costs a little food
and shows two examples of one numbered mark. One is kept to test the forecast, the other changes it. How much better the
forecast then does on the kept example is the only thing the habits of choosing ever hear about learning.
"""
import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.models import checking, forager as f, foresight as fs
from fluctlight.models.paid_cue import drive

T, TOPICS, NUMBERS, DRILL = 192, 9, 4, 8
L, R, N, SKIP = range(4)
MEAL = 1.125
RATE, TRUE = .25, .8                                        # step of the forecast; true mean of a lawful mark (one in ten is an exception)
LESSON, COIN_LESSON = (8*TRUE**2-1)/48, -1/48               # expected first point where there is a rule, where there is none
ANY_LESSON = (2*LESSON+COIN_LESSON)/3                       # and for someone who cannot tell the three places apart
LEFT, RIGHT, NOTHING, BOTH = range(4)                       # known at birth
OTHER, COIN, REVERSED = range(3)                            # what the unknown side was shown instead
OWN, TABLE, PLAIN, SURPRISE, CONSTANT, SINGLE, RANDOM, EAGER = range(8)
UNTAUGHT, NOW, ELSEWHERE = range(3)                         # lessons put in after choice 8
STAYS, NEW, RENEW, FLIP, CHANGING, TURNING = range(6)       # worlds
TAUGHT_AT, NEW_AT, CHANGES, RENEWALS = 8, 128, (48, 96, 144), (48, 80, 112, 144, 176)
SELF, BORROWED, MIRROR, ANYWHERE, NOT_NOISE, BEST = range(6)   # learners who share the moments of paying; only the first is heard
LEARNERS, TIE = 6, 1e-5                                     # the best place is L when both errors are equal up to rounding
WAY = dict(beta=.5, alpha=0., fee=1/32, system=0, known=NOTHING, past=OTHER, points=OWN, swap=0, extra=UNTAUGHT, world=STAYS, q=0., reset=0, still=0)
WHOLE = ("system", "known", "past", "points", "swap", "extra", "world", "reset", "still")
WINDOWS = {"1-48": (0, 48), "9-48": (8, 48), "81-128": (80, 128), "129-176": (128, 176), "97-192": (96, 192), "1-192": (0, 192)}
SPANS = {"1-48": (0, 48), "1-128": (0, 128), "1-192": (0, 192), "97-192": (96, 192)}
MARKS = (8, 48, 80, 96, 112, 128, 192)


def way(**change):
    if set(change)-set(WAY):
        raise ValueError(f"unknown setting: {sorted(set(change)-set(WAY))}")
    return dict(WAY, **change)


def stack(ways):
    return {k: np.array([w[k] for w in ways], np.int32 if k in WHOLE else np.float32) for k in WAY}


def schedule(w_, z):
    """Topic of L and R, and which way round their rules are, at each choice: [T, side]. Settled before birth."""
    t, side = jnp.arange(T)[:, None], jnp.arange(2)
    known, unknown = side == w_["known"], side == 1-w_["known"]
    new = jnp.where(known & (t >= NEW_AT), 2, 0)
    renewed = jnp.where(unknown, sum((t >= at).astype(jnp.int32) for at in RENEWALS), 0)
    moved = jnp.stack([jnp.where((z["moves"][i] == side) & (t >= at), i+1, 0) for i, at in enumerate(CHANGES)]).max(0)
    topic = jnp.select([w_["world"] == NEW, w_["world"] == RENEW, w_["world"] == CHANGING],
                       [new, jnp.where(renewed > 0, 3+renewed, 0), moved], 0)
    flipped = jnp.where(known & (t >= NEW_AT), -1, 1)
    turning = jnp.where(side == R, jnp.cumprod(jnp.where(z["turn"] < w_["q"], -1, 1))[:, None], 1)
    return topic, jnp.select([w_["world"] == FLIP, w_["world"] == TURNING], [flipped, turning], 1)


SHARE = (RATE*(1-RATE)**np.arange(DRILL-1, -1, -1)).astype(np.float32)
KEPT = np.float32((1-RATE)**DRILL)


def childhood(w_, z, system):
    """Forecasts and counts after the lessons before birth: [kind, topic, number]."""
    side, rule, early = jnp.arange(2), z["rule"], z["early"][system]
    known, unknown = (side == w_["known"]) | (w_["known"] == BOTH), side == 1-w_["known"]
    lawful = early[:2]*rule[:, :2, :, None]                 # topics 0 and 1 of L and R
    instead = jnp.where(w_["past"] == COIN, z["coin"][system], -lawful[:, 0])
    first = jnp.where(known[:, None, None], lawful[:, 0], instead)
    seen0, seen1 = known | (unknown & (w_["past"] != OTHER)), unknown & (w_["past"] == OTHER)
    theta, count = jnp.zeros((3, TOPICS, NUMBERS)), jnp.zeros((3, TOPICS, NUMBERS), jnp.int32)
    put = lambda a, at, v, on: a.at[at].set(jnp.where(on, v, 0))
    theta = put(theta, (slice(2), 0), first @ SHARE, seen0[:, None])
    theta = put(theta, (slice(2), 1), lawful[:, 1] @ SHARE, seen1[:, None])
    theta = put(theta, (N, 0), early[N, 0] @ SHARE, w_["known"] != NOTHING)
    count = put(count, (slice(2), 0), DRILL, seen0[:, None])
    count = put(count, (slice(2), 1), DRILL, seen1[:, None])
    return theta, put(count, (N, 0), DRILL, w_["known"] != NOTHING)


def lessons(w_, z, system):
    """What H4 adds to the forecasts of the unknown side after choice 8, and where."""
    unknown = (jnp.arange(2) == 1-w_["known"]) & (w_["extra"] != UNTAUGHT)
    topic, which = jnp.where(w_["extra"] == NOW, 0, 3), jnp.where(w_["extra"] == NOW, 0, 1)
    got = (z["extra"][system][:, which]*z["rule"][:, topic][..., None]) @ SHARE
    zero, on = jnp.zeros((3, TOPICS, NUMBERS)), jnp.zeros((3, TOPICS, NUMBERS), bool)
    return zero.at[:2, topic].set(jnp.where(unknown[:, None], got, 0)), on.at[:2, topic].set(unknown[:, None])


def learn(w, e, base, signal, alpha):
    return learn_with_raw(w, e, base, signal, alpha)[:4]


def learn_with_raw(w, e, base, signal, alpha):
    """Also expose the unbounded proposal for the paired comparison in 26."""
    mod = signal-base
    raw = (1-alpha)*w + f.WEIGHT_LR*mod*e
    new = jnp.clip(raw, -fs.CLIP, fs.CLIP)
    return new, base+f.BASELINE_LR*mod, (raw != new).sum(), jnp.isfinite(raw).all() & jnp.isfinite(mod), raw


def better(v, old, new):
    """The point: how much closer the forecast is to the example it was not trained on."""
    return ((v-old)**2-(v-new)**2)/3


def life(z, w_):
    """z: draws made before birth. Returns every choice, [T, ...], and the state at the end."""
    topic, turned = schedule(w_, z)
    system = w_["system"]
    (mine, count), (others, _) = childhood(w_, z, system), childhood(w_, z, 1-system)
    (add, taught), (add_other, _) = lessons(w_, z, system), lessons(w_, z, 1-system)
    apart = lambda own, other: jnp.stack([other if i == BORROWED else own for i in range(LEARNERS)])
    theta, add = apart(mine, others), apart(add, add_other)
    systems, sides, who = jnp.array([1-system if i == BORROWED else system for i in range(LEARNERS)]), jnp.arange(2), jnp.arange(LEARNERS)
    noise = jnp.concatenate([z["noise"][:, z["place"]], z["noise"][:, 3:]], 1)          # the draws belong to positions, not to what stands there

    def wrong(theta, t):
        """Reducible squared error of all learners at L and R, on the marks now on show."""
        true = TRUE*z["rule"][sides, topic[t]]*turned[t][:, None]
        return ((theta[:, sides, topic[t]]-true)**2).mean(-1)

    def step(m, t):
        body, reserve = (jnp.where(w_["reset"] > 0, b, m[k]) for k, b in (("body", 6.), ("reserve", 2.)))
        now = (t == TAUGHT_AT) & taught
        theta, count = jnp.where(now, KEPT*m["theta"]+add, m["theta"]), m["count"]+DRILL*now
        # the choice, and the first move, which finds nothing
        p = jax.nn.softmax(m["w"])
        g = jnp.argmax(m["w"]+noise[t])
        ok1, b1, s1, _, _, fine1 = checking.eat(m["alive"], body, reserve, jnp.float32(0.), 0.)
        felt = lambda before, after: jnp.where(w_["still"] > 0, 0., drive(before)-drive(after))
        trace = f.TRACE_DECAY*m["trace"] + jax.nn.one_hot(g, 4)-p
        w, base, c1, sound1 = learn(m["w"], trace, m["base"], felt(body, b1), w_["alpha"])
        w, base, trace = (jnp.where(m["alive"], a, m[k]) for a, k in ((w, "w"), (base, "base"), (trace, "trace")))
        # what is seen after paying, by the individual and by those who only share the moment
        paid = (g < SKIP) & ok1
        before = wrong(theta, t)
        off = before[BEST]
        at = jnp.minimum(jnp.stack([g, g, jnp.array([R, L, N, SKIP])[g], z["three"][t], z["two"][t], (off[R] > off[L]+TIE).astype(jnp.int32)]), N)
        lawful, side = at < N, jnp.minimum(at, R)
        number, page = z["number"][t, at], jnp.where(lawful, topic[t, side], 0)
        rule = jnp.where(lawful, z["rule"][side, page, number]*turned[t, side], 1)
        facing = z["facing"][systems, t, at]                                            # the direction of the mark, [learner, example]
        pattern = facing*rule[:, None]*z["follows"][systems, t, at]
        pair = (facing*pattern).astype(jnp.float32)
        v, x = (jnp.where(w_["swap"] > 0, pair[:, 1-i], pair[:, i]) for i in (0, 1))
        old = theta[who, at, page, number]
        new = old + RATE*(x-old)
        held = m["held"][at[0], page[0], number[0]]
        train = paid & ((w_["points"] != SINGLE) | (held != 0) | (who != SELF))
        theta = theta.at[who, at, page, number].set(jnp.where(train, new, old))
        seen = count[at[0], page[0], number[0]]
        fades = jnp.float32((1-RATE)**2)**seen
        own = better(v[0], old[0], new[0])
        point = jnp.select([w_["points"] == i for i in (TABLE, PLAIN, EAGER, SURPRISE, CONSTANT, SINGLE, RANDOM)],
                           [jnp.where(lawful[0], LESSON, COIN_LESSON)*fades, ANY_LESSON*fades, LESSON*fades, better(x[0], old[0], new[0]), .05,
                            jnp.where(held != 0, better(held, old[0], new[0]), 0.), own*z["sign"][t]], own)
        point = jnp.where(paid, point, 0.).astype(jnp.float32)
        count = count.at[at[0], page[0], number[0]].add(train[0])
        store = m["held"].at[at[0], page[0], number[0]].set(jnp.where(paid & (w_["points"] == SINGLE) & (held == 0), x[0], jnp.where(paid, 0., held)))
        # the second move: the same meal for everyone
        ok2, b2, s2, _, _, fine2 = checking.eat(ok1, b1, s1, jnp.float32(MEAL), w_["fee"]*paid)
        trace2 = f.TRACE_DECAY*trace
        w2, base2, c2, sound2 = learn(w, trace2, base, felt(b1, b2)+w_["beta"]*point, w_["alpha"])
        w2, base2, trace2 = (jnp.where(ok1, a, b) for a, b in ((w2, w), (base2, base), (trace2, trace)))
        after = dict(alive=ok2, body=b2, reserve=s2, w=w2, base=base2, trace=trace2, theta=theta, count=count, held=store)
        return after, dict(p=p, g=g.astype(jnp.uint8), point=point, before=before[SELF], wrong=wrong(theta, t), clips=(c1+c2).astype(jnp.uint8),
                           ok=fine1 & fine2 & sound1 & sound2, stock=b2+s2)
    z4 = jnp.zeros(4)
    start = dict(alive=jnp.bool_(True), body=jnp.float32(6.), reserve=jnp.float32(2.), w=z4, base=jnp.float32(0.), trace=z4,
                 theta=theta, count=count, held=jnp.zeros((3, TOPICS, NUMBERS)))
    return jax.lax.scan(step, start, jnp.arange(T))


def mean_over(x, spans):
    """Means of x, [T, ...], over spans of choices."""
    return jnp.stack([x[a:b].mean(0) for a, b in spans.values()])


def summary(end, r):
    """What is kept of a life."""
    where = jax.nn.one_hot(r["g"], 4)
    marks = jnp.array(MARKS)-1
    return dict(p=mean_over(r["p"], WINDOWS), looks=jnp.stack([where[a:b].sum(0) for a, b in WINDOWS.values()]).astype(jnp.uint8),
                last=r["p"][-1], wrong=mean_over(r["wrong"], SPANS), at=r["wrong"][marks], g=r["g"], taught=r["before"][TAUGHT_AT],
                points=(r["point"][:, None]*where).sum(0), gains=(r["point"] > 0).sum(), losses=(r["point"] < 0).sum(), clips=r["clips"].astype(jnp.int32).sum(),
                w=end["w"], base=end["base"], stock=end["body"]+end["reserve"], alive=end["alive"], ok=r["ok"].all())
