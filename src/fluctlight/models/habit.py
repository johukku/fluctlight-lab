"""A habit of checking that is there from birth (experiments 23, 23B and 23C).

Wraps the rooms of experiment 22B without changing them: what is set at birth, what changes on day 49, and two ways of
giving up a cue that does not match what the own tongue found.
"""
import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.models import checking as m

PER, LOCK, DAYS, TURN = 16, 12, 256, 48                     # rooms in a day, rooms at one entrance, days, days before the change
KINDS = ("coin", "true", "mostly", "other")                 # what a bought cue says: nothing, today's sign, the same with slips, another series
COIN, TRUE, MOSTLY, OTHER = range(4)
COST = .5625                                                # one action without the fee
EXTRA = dict(born=0.,       # weight for paying at birth; the chance is 1/(1+exp(-2 born))
             rate=(-1., -1., -1.),                          # chance of paying on days 1-48, 49-96, 97-256; below 0: as the individual decides
             kind=1., later=-1.,                            # kind of cue, and from day 49 (below 0: the same)
             hold=0.,       # 1: the weights for paying stay as they are from day 49
             hungry=0.,     # 1: every morning from day 49 starts with body 6 and reserve 2
             shock=0.,      # 1: only the morning of day 49 does
             read=0.,       # above 0: on the morning of day 49 the weight that ties a bought cue to an entrance is set to this
             tally=0., hit=0., miss=0., keep=1.,            # 1: paying follows a count of right and wrong cues, which fades by `keep` a day
             sham=0.)       # 1: a coin says whether the cue was right
MORNING = dict(gain=2., own_cue=1., night_gate=1., beta=0., useful=0.)      # as in 22B; the cue of the day is handed in


def way(**change):
    return dict(m.WAY, **MORNING, **EXTRA) | change


def stack(ways):
    return {k: np.array([w[k] for w in ways], np.float32) for k in ways[0]}


def weight(q):
    return float(np.log(q/(1-q))/2)


def life(z, cues, signs, leans, w_, full=False, marks=()):
    """One life. cues: [kind, day], signs: [day], leans: [day, entrance]. Returns one row per day and the states at the end of `marks`."""
    days = jnp.arange(DAYS)
    kind = jnp.where((days >= TURN) & (w_["later"] >= 0), w_["later"], w_["kind"]).astype(jnp.int32)
    said, coin = cues[kind, days], cues[COIN]
    rooms = jax.tree.map(lambda v: v.reshape(DAYS, PER, *v.shape[1:]), m.inputs(dict(z, coins=said), signs, leans, PER))
    counts = w_["tally"] > 0

    def day(carry, i):
        s, tally, kept = carry
        d, coin, rooms = i
        late = d >= TURN
        rate = w_["rate"][jnp.where(d < TURN, 0, jnp.where(d < 2*TURN, 1, 2))]
        w = dict(w_, mode=jnp.where(rate >= 0, m.TABLE, w_["mode"]), table=jnp.where(rate >= 0, rate, w_["table"]))
        back = s["alive"] & (((w_["hungry"] > 0) & late) | ((w_["shock"] > 0) & (d == TURN)))
        gift = jnp.where(back, 8.-s["body"]-s["reserve"], 0.)
        s = dict(s, body=jnp.where(back, 6., s["body"]), reserve=jnp.where(back, 2., s["reserve"]))
        s = dict(s, w=s["w"].at[m.CUE].set(jnp.where(s["alive"] & (w_["read"] > 0) & (d == TURN), w_["read"], s["w"][m.CUE])))
        still, mine = counts | ((w_["hold"] > 0) & late), s["w"][m.PAY:]
        put = lambda v, new: v.at[m.PAY:].set(jnp.where(still, new, v[m.PAY:]))
        s = dict(s, e=put(s["e"], 0.))
        had = s["body"]+s["reserve"]

        def step(s, a):
            n, out = m.room(s, a, w, PER, LOCK)
            out.pop("probs")
            return dict(n, w=put(n["w"], mine), e=put(n["e"], 0.)), out
        s, out = jax.lax.scan(step, s, rooms)
        # the count of right and wrong cues, made at night from what was bought and what was tasted
        both = s["cue"]*s["today"]
        right = jnp.where(w_["sham"] > 0, coin*jnp.abs(both), both)
        tally = jnp.where(counts & s["alive"], w_["keep"]*tally+jnp.where(right > 0, w_["hit"], jnp.where(right < 0, w_["miss"], 0.)), tally)
        limit = lambda v: jnp.clip(v, -16., 16.)
        s = dict(s, w=s["w"].at[m.PAY:].set(jnp.where(counts, limit(w_["born"]+tally/2), s["w"][m.PAY:])))
        kept = {k: jax.tree.map(lambda new, old: jnp.where(d == k-1, new, old), {n: s[n] for n in m.KEPT}, v) for k, v in kept.items()}
        food = out["food"].astype(jnp.int32)
        row = dict(food=food.sum().astype(jnp.int16), alive=s["alive"], paid=out["paid"][0], kind=out["kind"][0], hope=out["hope"][0],
                   fee=jnp.where(out["paid"][0], jnp.clip(had-COST+food[0]/8-COST, 0., w_["price"]), 0.), gift=gift,
                   pay=s["w"][m.PAY:], cue=s["w"][m.CUE], body=s["body"], reserve=s["reserve"],
                   rooms=(out["gate"] >= 0).sum().astype(jnp.int8), clips=out["clips"].sum().astype(jnp.int8), ok=out["ok"].all())
        if full:
            row.update(all_gate=out["gate"], all_side=out["side"], tally=tally,
                       state=jnp.concatenate([s["w"], s["e"], s["score"], jnp.stack([s[k] for k in ("base", "usual", "then", "joy")])]))
        return (s, tally, kept), row
    s = m.birth(w_["stock"])
    s = dict(s, w=s["w"].at[m.PAY:].set(w_["born"]))
    blank = {k: {n: s[n] for n in m.KEPT} for k in marks}
    (s, _, kept), rows = jax.lax.scan(day, (s, jnp.float32(0.), blank), (days, coin, rooms))
    return dict(rows, end_w=s["w"], kept=kept)


# ---- one day of a copy, for measuring only ----

ARMS = ("skip", "buy", "late", "fake", "free")


def arms(names):
    """How a branch of the morning differs: forced to pay or not, told too late, told a coin, at no price."""
    row = lambda k: np.array([k == n for n in names])
    return dict(push=np.where(row("skip"), -m.SURE, m.SURE).astype(np.float32), late=row("late").astype(np.float32), fake=row("fake"), free=row("free"))


def evening(s, a, w_, b, trail=False):
    """A whole day from the state s. a: marks, labels, noise, coin, lean, sign; b: one of `arms`."""
    x, y, z, coin, lean, sign = a
    w_ = dict(w_, late=b["late"], price=jnp.where(b["free"], 0., w_["price"]))
    each = lambda v: jnp.broadcast_to(v, (PER, *jnp.shape(v)))
    seq = (x, y, z, each(b["push"]), each(jnp.where(b["fake"], coin, sign)), each(lean), each(sign), jnp.arange(PER))
    end, out = jax.lax.scan(lambda s, i: m.room(s, i, w_, PER, LOCK), s, seq)
    food = out["food"].astype(jnp.int32)
    seen = dict(locked=food[1:LOCK+1].sum(), later=food[LOCK+1:].sum()+food[0], paid=out["paid"][0], lived=end["alive"], body=end["body"],
                moved=(end["w"]-s["w"])[m.PAY:], ok=out["ok"].all())
    return dict(seen, gate=out["gate"], side=out["side"], end=end["w"]) if trail else seen
