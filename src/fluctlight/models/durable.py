"""One learning signal, accepted or declined, then lived out in worlds that change differently (20, 20B, 20C)."""
import jax
import jax.numpy as jnp

from fluctlight.models import foresight as fs, foresight_depth as deep, forager as f

ROOMS, PERIODS, BLOCK, START = 64, 64, 12, 32
OFTEN, RARE, TIE = .1, .001, 1e-7
WORLDS = ("S", "I", "E", "L")
RULES = ("short", "reverse", "long", "on", "off", "point", "update", "end", "count", "update_long",
         "first_order_long", "swapped", "all_plus", "cut", "crossed")
STANDARD = (.1, .8)


def seasons(u, hi, lo, xp=jnp):
    """Signs of the four worlds, [..., 4, 64]. u: 63 draws for S and I; hi, lo: 16 and 47 for E and L."""
    hi = xp.concatenate([u[..., :1], hi[..., 1:]], -1)            # one shared first boundary
    often, rare = hi < OFTEN, lo < RARE
    early = xp.concatenate([often, rare], -1)
    late = xp.concatenate([often[..., :1], rare, often[..., 1:]], -1)
    one = xp.ones_like(u[..., :1], dtype=xp.int8)

    def walk(x):
        return xp.concatenate([one, xp.cumprod(x.astype(xp.int8), -1, dtype=xp.int8)], -1)
    stay = xp.stack([1-2*(u < OFTEN).astype(xp.int8)]+[1-x.astype(xp.int8) for x in (u < OFTEN, early, late)], -2)
    out = xp.stack([walk(stay[..., i, :]) for i in range(4)], -2)
    return xp.concatenate([out[..., :1, :], 2*out[..., 1:, :]-1], -2).astype(xp.int8)


def blocks(a, xp=jnp):
    """20B, [..., 2, 12]. P: `a` good rooms first. Q: one good room, six bad, then a-1 good."""
    h, a = xp.arange(BLOCK), xp.asarray(a)[..., None]
    good = xp.stack([xp.broadcast_to(h < a, (*a.shape[:-1], BLOCK)), (h == 0) | ((h >= 7) & (h < a+6))], -2)
    return 2*good.astype(xp.int8)-1


def fading(rate, n, xp=jnp):
    """Derived share of one update's weight change left on entering room 1..n."""
    a, l = rate
    q = l*(1-a)
    return 1-a*l/(1-q)*(1-q**(2*xp.arange(n)))


# ---- the individual's side: its own state, where the food starts, the records it was given, one coin ----

def look(own, lean):
    """Own next choice with and without this point. lean: +1 rich at the start, -1 poor, 0 between."""
    off = fs.credit(own.weights, own.trace, own.base, own.phys, 0.)[0][:3]
    on = fs.credit(own.weights, own.trace, own.base, own.phys, fs.BETA*own.point)[0][:3]
    p, q = jax.nn.softmax(off), jax.nn.softmax(on)
    d = on-off
    return dict(delta=((q-p)*lean).sum(), update=(d*lean).sum(), first_order=(p*(d-(p*d).sum())*lean).sum())


def side(x):
    return jnp.where(jnp.abs(x) <= TIE, 0., jnp.sign(x))


def decide(own, lean, record, other, share, coin):
    """record, other: mean sign per room over the past periods. 1 = let the point through."""
    see = look(own, lean)
    way, step = side(see["delta"]), side(see["update"])
    ahead = side((share*record).sum())

    def pick(s):
        return jnp.where(s > 0, 1, jnp.where(s < 0, 0, coin)).astype(jnp.int8)
    s = dict(short=way, reverse=-way, long=way*ahead, point=side(own.point), update=step,
             end=way*side(record[-1]), count=way*side(record.sum()), update_long=step*ahead,
             first_order_long=side(see["first_order"])*ahead, swapped=way*side((share*other).sum()),
             all_plus=way*side(share.sum()), cut=0.*way, crossed=-way*ahead)
    fixed = dict(on=jnp.int8(1), off=jnp.int8(0))
    return (jnp.stack([fixed[k] if k in fixed else pick(s[k]) for k in RULES]),
            dict(see, long=(share*record).sum(), count=record.sum(), last=record[-1]))


def own_side(pend):
    life = pend.life
    return fs.Own(life.weights, life.trace, life.base, pend.phys, pend.point, life.body, life.reserve, pend.gate, None)


# ---- the researcher's side ----

def room(life, args):
    """One freely chosen room in which the point always passes."""
    x, y, z, meals = args
    pend, seen = fs.visit(life, -1, x, y, z, meals)
    after, clips, ok = fs.settle(pend, 1.)
    return after, pend, dict(gate=seen["gate"].astype(jnp.int8), side=seen["side"].astype(jnp.int8),
                             eaten=seen["eaten"], clips=seen["clips"]+clips, finite=seen["finite"] & ok)


def stop(pend, after, first=START):
    """The state just before the last update of the first real point from room `first` on (or of the last room)."""
    ready, at = deep.opening(pend.point, pend.active, first)
    at = jnp.where(ready, at, len(pend.point)-1)
    return jax.tree.map(lambda a: a[at], (pend, after)), ready, at


def trail(after, seen):
    return dict({k: seen[k] for k in ("gate", "side", "clips", "finite")},
                weights=after.weights, trace=after.trace, base=after.base)


def past(marks, labels, noise):
    """Equal-food life. Returns the state at the opening, the untouched path's next state and the trail."""
    def step(life, args):
        after, pend, seen = room(life, (*args, jnp.full(3, fs.PLAIN, jnp.float32)))
        return after, (pend, after, seen)
    _, (pend, after, seen) = jax.lax.scan(step, fs.birth(), (marks, labels, noise))
    own, ready, at = stop(pend, after)
    return own, ready, at, trail(after, seen)


def remember(marks, labels, noise, signs, leans):
    """20C: several periods in one world, then equal food. leans: where each period started.

    The tally adds what the individual itself found: +1 if the place it entered was still as rich or
    as poor as at the start of the period, -1 if it had turned, 0 at the middle place.
    """
    periods, rooms = signs.shape
    calm = len(marks)-periods*rooms
    meals = fs.PLAIN + (fs.RICH-fs.PLAIN)*signs[:, :, None]*leans[:, None]
    meals = jnp.concatenate([meals.reshape(-1, 3), jnp.full((calm, 3), fs.PLAIN)]).astype(jnp.float32)
    began = jnp.concatenate([jnp.repeat(leans, rooms, 0), jnp.zeros((calm, 3), leans.dtype)])

    def step(life, args):
        x, y, z, meal, shown = args
        after, pend, seen = room(life, (x, y, z, meal))
        note = jnp.where(pend.active, jnp.sign(seen["eaten"]-fs.PLAIN)*shown[pend.gate], 0.)
        return after, (pend, after, dict(seen, note=note.astype(jnp.int8)))
    _, (pend, after, seen) = jax.lax.scan(step, fs.birth(), (marks, labels, noise, meals, began))
    own, ready, at = stop(*jax.tree.map(lambda a: a[periods*rooms:], (pend, after)))
    note = seen["note"][:periods*rooms].reshape(periods, rooms)
    return own, ready, at+periods*rooms, trail(after, seen), note


def draws(key, rooms, role):
    """What one future brings, addressed by room and gate. role: rule gate, its sign, noise gate."""
    a, b, c, d, e = jax.random.split(key, 5)
    x = jax.random.rademacher(a, (rooms,), jnp.int32)
    y = jnp.zeros((rooms, 3), jnp.int32).at[:, role[0]].set(role[1]*x)
    y = y.at[:, role[2]].set(jax.random.rademacher(b, (rooms,), jnp.int32))
    z = jnp.concatenate([jax.random.gumbel(c, (rooms, 3)), jax.random.logistic(d, (rooms, 1))], 1)
    return x, y, z.astype(jnp.float32), e


def weather(key):
    a, b, c = jax.random.split(key, 3)
    return seasons(jax.random.uniform(a, (ROOMS-1,)), jax.random.uniform(b, (16,)), jax.random.uniform(c, (47,)))


def live(life, x, y, z, signs, lean, rate=None):
    """One branch in one world. Food is counted in eighths, so sums are exact."""
    def step(life, args):
        x, y, z, s = args
        meals = (fs.PLAIN + (fs.RICH-fs.PLAIN)*s*lean).astype(jnp.float32)
        after, _, seen = room(life, (x, y, z, meals))
        return after, (seen["gate"], seen["side"], (seen["eaten"]*8).astype(jnp.int32), fs.drive(after.body),
                       after.alive, seen["finite"], seen["clips"], after.weights)

    def run():
        return jax.lax.scan(step, life, (x, y, z, signs))
    if rate is None:
        end, out = run()
    else:
        with deep.rates(*rate):
            end, out = run()
    return end, dict(zip(("gate", "side", "food", "need", "alive", "finite", "clips", "weights"), out))


def start(pend, ready, passed):
    """With no opening, declining changes nothing: both branches are the untouched path."""
    return fs.settle(pend, jnp.where(ready, passed, 1.))


def branches(pend, ready, lean, role, key):
    """One future of one state: on, off and a fake switch, in all four worlds."""
    x, y, z, rest = draws(key, ROOMS, role)
    signs = weather(rest)

    def arm(passed):
        life, clips, ok = start(pend, ready, passed)
        end, out = jax.vmap(lambda s: live(life, x, y, z, s, lean))(signs)
        return end, dict(out, finite=out["finite"] & ok, clips=out["clips"].at[:, 0].add(clips))
    end, out = jax.vmap(arm)(jnp.array([1., 0.]))
    fake_end, fake = jax.vmap(arm)(jnp.array([1., 1.]))
    return dict(signs=signs, end=end, out=out, fake=same((fake_end, fake)),
                real_on=jax.tree.reduce(jnp.logical_and, jax.tree.map(
                    lambda a, b: (a[0] == b[0]).all(), (end, out), (fake_end, fake))))


def same(tree):
    """Both members of the leading pair are identical everywhere."""
    return jax.tree.reduce(jnp.logical_and, jax.tree.map(lambda a: (a[0] == a[1]).all(), tree))


def summary(r):
    """What leaves the device for every future."""
    out = r["out"]
    marks = jnp.array([0, 1, 3, 7, 15, 31, 63])
    first = {k: out[k][:, :, 0] for k in ("gate", "side", "food", "need", "weights")}
    alike = jax.tree.reduce(jnp.logical_and, jax.tree.map(lambda a: (a == a[:, :1]).all(), first))
    return dict(signs=r["signs"], gate=out["gate"].astype(jnp.int8), side=out["side"].astype(jnp.int8),
                food=jnp.cumsum(out["food"], -1)[..., marks].astype(jnp.int16),
                need=jnp.cumsum(out["need"], -1)[..., marks],
                lived=out["alive"].sum(-1).astype(jnp.int8), stock=r["end"].body+r["end"].reserve,
                end=r["end"].weights, checks=dict(finite=out["finite"].all(), fake=r["fake"], on=r["real_on"],
                                                  first_room=alike), clips=out["clips"].sum())


def fade(pend, ready, lean, role, key, rates_):
    """20B, one future: the same start lived with other learning constants after it. [rate, world, arm, room]"""
    x, y, z, rest = draws(key, BLOCK, role)
    signs = blocks(jax.random.randint(rest, (), 3, 6))

    def one(rate, s, passed):
        with deep.rates(rate[0], rate[1]):
            life = start(pend, ready, passed)[0]
        return live(life, x, y, z, s, lean, (rate[0], rate[1]))[1]
    out = jax.vmap(lambda r: jax.vmap(lambda s: jax.vmap(lambda p: one(r, s, p))(jnp.array([1., 0.])))(signs))(rates_)
    return signs, out


def home(pends, ready, lean, role, key):
    """20C, one future: each of the four lives goes on in the world it grew up in."""
    x, y, z, rest = draws(key, ROOMS, role)
    signs = weather(rest)

    def one(pend, ok, s):
        def arm(passed):
            life, clips, fine = start(pend, ok, passed)
            out = live(life, x, y, z, s, lean)[1]
            return dict(out, finite=out["finite"] & fine, clips=out["clips"].at[0].add(clips))
        return jax.vmap(arm)(jnp.array([1., 0.]))
    return signs, jax.vmap(one)(pends, ready, signs)
