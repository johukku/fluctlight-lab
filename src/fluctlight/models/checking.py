"""When is it worth paying to check one's own judgement? (experiments 22 and 22B)

A day has `rooms` rooms. In the first one the food stands where it always starts and the individual may pay to
learn today's sign. It then walks through `lock` rooms at one entrance of its choice, and is free again until night.
"""
import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.anomaly_worlds import shapes
from fluctlight.dynamics import phase1 as p
from fluctlight.models import foresight as fs, forager as f, zones
from fluctlight.models.paid_cue import drive

KINDS = ("other", "one", "two")
GATE, SIDE, MEMORY, TODAY, CUE, PAY, SIZE = 0, 3, 6, 9, 10, 11, 14          # where each kind of weight starts
LEARNED, TABLE, HUNGRY, DOUBT = range(4)                                    # who decides about paying
SURE = 1e9
WAY = dict(price=.25,       # extra food burnt with the last move of the first room
           mode=LEARNED, table=(0., 0., 0.), limit=0.,                      # a rule instead of the learned weights
           beta=.5,         # the laboratory's point for the individual's own forecasts
           surprise=0., progress=0.,                                        # the same two signals, for the bought cue
           night_gate=0., night_pay=0.,                                     # 1: learn the morning's choice from the whole day
           gain=1.,         # strength of the morning's inputs
           useful=1.,       # 1: the cue is today's sign, 0: a coin
           own_cue=0.,      # 0: a bought sign counts as today's sign, 1: it has a weight of its own
           late=0.,         # 1: the cue is heard after the entrance has been chosen
           stock=0.)        # reserve added at birth


def way(**change):
    return dict(WAY, **change)


def stack(ways):
    return {k: np.array([w[k] for w in ways], np.float32) for k in WAY}


def birth(stock=0.):
    z = jnp.zeros
    return dict(alive=jnp.bool_(True), body=jnp.float32(6.), reserve=jnp.float32(2.)+jnp.asarray(stock, jnp.float32),
                w=z(SIZE), e=z(SIZE), base=jnp.float32(0.),                 # weights, trace, usual signal
                theta=z(3), held=z(3), visits=z(3, jnp.int32),              # forecasts at the three entrances
                says=z(3), kept=z(3), heard=z(3, jnp.int32),                # forecast of the cue after each shape
                past=z(4, jnp.int32), today=jnp.int32(0), cue=jnp.int32(0), goal=jnp.int32(0),
                score=z(SIZE), then=jnp.float32(0.), joy=jnp.float32(0.), usual=jnp.float32(0.))


def kind_of(past):
    one, two = shapes(*past)
    return jnp.where(one, 1, jnp.where(two, 2, 0))


def learn(w, e, base, signal):
    mod = signal-base
    raw = w + f.WEIGHT_LR*mod*e
    new = jnp.clip(raw, -fs.CLIP, fs.CLIP)
    return new, base+f.BASELINE_LR*mod, (raw != new).sum(), jnp.isfinite(raw).all() & jnp.isfinite(mod)


def eat(alive, body, reserve, meal, cost):
    """One action of the laboratory's physics: a single slot holding `meal`, then metabolism with an extra cost."""
    world = p.World(jnp.zeros((1, 2), jnp.int32), jnp.array([1], jnp.int32), alive[None], body[None], reserve[None], meal[None, None])
    after, eaten, spent = p.step(world, p.EAT, brain_cost=f.BRAIN_COST+cost)
    b, s = after.body[0], after.reserve[0]
    return after.alive[0], b, s, eaten, spent, (body+reserve+eaten == b+s+spent) & (meal == after.food.sum()+eaten)


def features(m, lean, w_, t, lock):
    """Entrance inputs [source, entrance]: memory after each shape, today's sign, the bought cue."""
    known = jnp.where(t > lock, m["today"], 0)
    heard = jnp.where((w_["late"] > 0) & (t <= 1), 0, m["cue"])
    known = jnp.where((w_["own_cue"] == 0) & (known == 0), heard, known)
    cue = jnp.where((w_["own_cue"] > 0) & (known == 0), heard, 0)
    memory = m["past"][3]*(jnp.arange(3) == kind_of(m["past"]))*(known == 0)
    level = jnp.concatenate([w_["gain"]*memory, known[None].astype(jnp.float32), w_["gain"]*cue[None]])
    return level.astype(jnp.float32)[:, None]*lean*(t > 0)


def odds(w, x):
    return w[GATE:SIDE] + w[MEMORY:PAY] @ x


def wish(m, lean, w_):
    """Log odds of paying. Uses the own record, the own body and the own weights; nothing about today."""
    k = kind_of(m["past"])
    x = (m["past"][3]*w_["gain"]*(jnp.arange(3) == k))[:, None]*lean
    sure = jax.nn.softmax(m["w"][GATE:SIDE] + m["w"][MEMORY:TODAY] @ x.astype(jnp.float32)).max()
    chance = w_["table"][k]
    rule = jnp.select([w_["mode"] == TABLE, w_["mode"] == HUNGRY, w_["mode"] == DOUBT],
                      [jnp.where(chance <= 0, -SURE, jnp.where(chance >= 1, SURE, jnp.log(chance/(1-chance)))),
                       jnp.where(m["body"] < w_["limit"], SURE, -SURE), jnp.where(sure < w_["limit"], SURE, -SURE)], 0.)
    return jnp.where(w_["mode"] == LEARNED, w_["gain"]*m["w"][PAY+k], rule), k


def room(m, a, w_, rooms, lock):
    """x: mark, y: outcome sides, z: choice noise, pay: noise of the decision to pay, coin: the useless cue."""
    x, y, z, pay, coin, lean, sign, t = a
    t = jnp.asarray(t)
    first, chosen, held, night = t == 0, t == 1, (t >= 2) & (t <= lock), t == rooms-1
    live, slow = m["alive"], (w_["night_gate"] > 0) & chosen
    # to the entrance
    feat = features(m, lean, w_, t, lock)
    logits = odds(m["w"], feat)
    probs = jax.nn.softmax(logits)
    g = jnp.where(held, m["goal"], jnp.argmax(logits+z[:3]))
    grade = jnp.zeros(SIZE).at[GATE:SIDE].set(jax.nn.one_hot(g, 3)-probs).at[MEMORY:PAY].set(feat[:, g]-feat @ probs)*~held
    ok1, b1, s1, _, cost1, fine1 = eat(live, m["body"], m["reserve"], jnp.float32(0.), 0.)
    e = f.TRACE_DECAY*m["e"] + jnp.where(slow, 0., grade)
    w, base, c1, ok = learn(m["w"], e, m["base"], drive(m["body"])-drive(b1))
    score = jnp.where(first, 0., m["score"]) + jnp.where(slow, grade, 0.)
    # to a side, and the decision to pay
    logit = w[SIDE+g]*x
    side = (logit+z[3] > 0).astype(jnp.int32)
    hope, k = wish(dict(m, w=w, body=b1), lean, w_)
    paid = first & (hope+pay > 0)
    free = first & (w_["mode"] == LEARNED)
    vote = jnp.zeros(SIZE).at[PAY+k].set(w_["gain"]*(paid-jax.nn.sigmoid(hope)))*free
    e2 = f.TRACE_DECAY*e + jnp.zeros(SIZE).at[SIDE+g].set((side-jax.nn.sigmoid(logit))*x) + jnp.where(w_["night_pay"] > 0, 0., vote)
    score = score + jnp.where(w_["night_pay"] > 0, vote, 0.)
    meal = (fs.PLAIN + (fs.RICH-fs.PLAIN)*jnp.where(first, 1, sign)*lean[g]).astype(jnp.float32)
    ok2, b2, s2, eaten, cost2, fine2 = eat(ok1, b1, s1, meal, w_["price"]*paid)
    learned = zones.predict(m["theta"], m["held"], m["visits"], g, x, y[g], "recent")
    # the cue
    got = paid & ok2
    said = jnp.where(w_["useful"] > 0, sign, coin)
    newest = jnp.where(m["past"][3] == 0, 1, m["past"][3])
    *forecast, better, off = zones.predict(m["says"], m["kept"], m["heard"], k, newest, said, "recent")
    joy = jnp.where(got, w_["surprise"]*off + w_["progress"]*better, 0.)
    now = jnp.where(w_["night_pay"] > 0, 0., joy)
    w2, base2, c2, okk = learn(w, e2, base, drive(b1)-drive(b2) + w_["beta"]*learned[3] + now)
    # the night
    then = jnp.where(first, drive(b1), m["then"])
    kept_joy = jnp.where(first, joy-now, m["joy"])
    look = (w_["night_gate"] > 0) | (w_["night_pay"] > 0)
    whole = then-drive(b2)+kept_joy
    w3, usual, c3, ok3 = learn(w2, score, m["usual"], whole)
    w3, usual, c3 = (jnp.where(night & look, a, b) for a, b in ((w3, w2), (usual, m["usual"]), (c3, 0)))
    taste = jnp.sign(eaten-fs.PLAIN).astype(jnp.int32)*lean[g]*~first
    today = jnp.where(first, 0, jnp.where(taste != 0, taste, m["today"]))
    cue = jnp.where(first, jnp.where(got, said, 0), m["cue"])
    seen = jnp.where((today == 0) & (w_["own_cue"] == 0), cue, today)

    def half(a, b):
        return jax.tree.map(lambda i, j: jnp.where(ok1, i, j), a, b)

    def alive_(a, b):
        return jax.tree.map(lambda i, j: jnp.where(live, i, j), a, b)
    theta, held_, visits = half(tuple(learned[:3]), (m["theta"], m["held"], m["visits"]))
    says, kept, heard = jax.tree.map(lambda i, j: jnp.where(got, i, j), tuple(forecast), (m["says"], m["kept"], m["heard"]))
    w_new, e_new, base_new = alive_(half((jnp.where(ok2, w3, w2), e2, base2), (w, e, base)), (m["w"], m["e"], m["base"]))
    after = dict(alive=ok2, body=b2, reserve=s2, w=w_new, e=e_new, base=base_new, theta=theta, held=held_, visits=visits,
                 says=says, kept=kept, heard=heard, past=jnp.where(night, jnp.append(m["past"][1:], seen), m["past"]),
                 today=today, cue=cue, goal=jnp.where(chosen, g, m["goal"]), score=score, then=then, joy=kept_joy,
                 usual=jnp.where(ok2, usual, m["usual"]))
    out = dict(gate=jnp.where(live, g, -1).astype(jnp.int8), side=jnp.where(ok1, side, -1).astype(jnp.int8),
               food=(jnp.where(ok1, eaten, 0.)*8).astype(jnp.int8), alive=ok2, paid=paid & ok1, kind=k.astype(jnp.int8),
               hope=jnp.where(first & live, hope, 0.), probs=probs,
               clips=jnp.where(live, c1, 0)+jnp.where(ok1, c2, 0)+jnp.where(ok2, c3, 0),
               ok=fine1 & fine2 & (~live | ok) & (~ok1 | okk) & (~ok2 | ok3))
    return after, out


def inputs(z, signs, leans, rooms):
    """Lay the days of one unit out room by room. signs: [day], leans: [day, entrance]."""
    days = len(signs)
    each = lambda a: jnp.repeat(a, rooms, 0)
    return (z["marks"], z["labels"], z["noise"], each(z["pay"]), each(z["coins"]), each(leans), each(signs), jnp.tile(jnp.arange(rooms), days))


KEPT = ("alive", "body", "reserve", "w", "e", "base", "theta", "held", "visits", "says", "kept", "heard", "usual", "past")


def ledger(out, rooms):
    """What leaves the device, day by day."""
    day = {k: v.reshape(-1, rooms, *v.shape[1:]) for k, v in out.items()}
    food = day["food"].astype(jnp.int32)
    return dict(food=food.sum(1).astype(jnp.int16), alive=day["alive"][:, -1], paid=day["paid"][:, 0], kind=day["kind"][:, 0],
                hope=day["hope"][:, 0], begun=day["gate"][:, 0] >= 0, rooms=(out["gate"] >= 0).sum(), whole=out["alive"].sum(),
                ok=out["ok"].all(), clips=out["clips"].sum())


def lifetime(z, signs, leans, w_, rooms, lock, half, full=False, every=16):
    """A whole life; the state at the end of day `half` is kept for the copies."""
    a = inputs(z, signs, leans, rooms)
    n = half*rooms

    def step(m, i):
        after, out = room(m, i, w_, rooms, lock)
        out.pop("probs")
        if full:
            out["state"] = jnp.concatenate([after["w"], after["e"], after["score"], jnp.stack([after[k] for k in ("base", "usual", "then", "joy")])])
        return after, out
    middle, one = jax.lax.scan(step, birth(w_["stock"]), tuple(v[:n] for v in a))
    end, two = jax.lax.scan(step, middle, tuple(v[n:] for v in a))
    out = jax.tree.map(lambda i, j: jnp.concatenate([i, j]), one, two)
    keep = lambda m: {k: m[k] for k in KEPT}
    trail = {k: out.pop(k)[every-1::every] for k in ("state",) if full} | ({f"all_{k}": out[k] for k in ("gate", "side", "paid")} if full else {})
    return dict(ledger(out, rooms), middle=keep(middle), end=keep(end), **trail)


# ---- copies used for measuring only ----

ENDS = np.array([[1, 1, 1, 1], [0, 1, 1, -1], [1, 1, -1, -1]], np.int32)    # other, one, two; the older sign is +
MIND = ("w", "theta", "held", "visits", "says", "kept", "heard", "usual")
BRANCHES = ("own", "buy", "skip", "late", "fake", "free")


def copy_of(kept, past, real=False, level=False):
    """Same weights and forecasts with a given record, in the body of a newborn or (real) in its own.

    level: the weights for paying are set to 0. Forced to pay or not, only the size of its own lesson depends on them.
    """
    mine = {k: kept[k] for k in MIND+(("alive", "body", "reserve", "e", "base") if real else ())}
    copy = dict(birth(), **mine, past=past)
    return dict(copy, w=copy["w"].at[PAY:].set(0.)) if level else copy


def branches(names=BRANCHES):
    """One change to the way of living for each branch, and what is added to the draw that decides about paying."""
    row = lambda k: np.array([k == n for n in names])
    return dict(late=row("late"), fake=row("fake"), free=row("free"),
                push=np.where(row("own"), 0, np.where(row("skip"), -SURE, SURE)).astype(np.float32))


def morning(m, a, w_, b, rooms, lock, upto, trail=False):
    """The first `upto` rooms of a day of a copy. a: marks, labels, noise, pay, coin, lean, sign; b: one of `branches`."""
    pick = lambda c, x, y: jnp.where(c, jnp.float32(x), y)
    w_ = dict(w_, late=pick(b["late"], 1, w_["late"]), useful=pick(b["fake"], 0, w_["useful"]), price=pick(b["free"], 0, w_["price"]))
    pay = jnp.where(b["push"] == 0, a[3], b["push"])
    same = lambda v: jnp.broadcast_to(v, (upto, *jnp.shape(v)))
    seq = (a[0][:upto], a[1][:upto], a[2][:upto], same(pay), same(a[4]), same(a[5]), same(a[6]), jnp.arange(upto))
    end, out = jax.lax.scan(lambda s, i: room(s, i, w_, rooms, lock), m, seq)
    food, g = out["food"].astype(jnp.int32), out["gate"][1]
    lean = a[5].astype(jnp.float32)
    seen = dict(locked=food[1:lock+1].sum(), later=food[lock+1:].sum(), paid=out["paid"][0], lived=end["alive"],
                went=jnp.where(g >= 0, a[5][jnp.maximum(g, 0)], 0),         # +1: where the first room was rich, -1: where it was poor
                lean=jnp.where(g >= 0, out["probs"][1] @ lean, 0.),         # the same as an expectation
                moved=end["w"][PAY:]-m["w"][PAY:], spent=m["body"]+m["reserve"]+food.sum()/8-end["body"]-end["reserve"], ok=out["ok"].all())
    return dict(seen, gate=out["gate"], side=out["side"], end=end["w"]) if trail else seen
