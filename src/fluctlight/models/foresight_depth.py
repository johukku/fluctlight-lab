"""Whose habit is inside an update (19B), and how long one point lasts (19C)."""
from contextlib import contextmanager

import jax
import jax.numpy as jnp

from fluctlight.models import foresight as fs, forager as f

WINDOW, OPEN, STALE = 32, .01, 32
AGES = (12, 64, 256, 512)
HORIZON = 64


@contextmanager
def rates(baseline, decay):
    """Trace the model with other learning constants. Compile inside this block."""
    old = f.BASELINE_LR, f.TRACE_DECAY
    f.BASELINE_LR, f.TRACE_DECAY = baseline, decay
    try:
        yield
    finally:
        f.BASELINE_LR, f.TRACE_DECAY = old


def room(life, args):
    """One freely chosen room in which the point always passes."""
    x, labels, draws, meals = args
    pend, seen = fs.visit(life, -1, x, labels, draws, meals)
    after, clips, ok = fs.settle(pend, 1.)
    return after, pend, dict(gate=seen["gate"].astype(jnp.int8), side=seen["side"].astype(jnp.int8),
                             clips=seen["clips"]+clips, finite=seen["finite"] & ok)


def opening(point, active, age):
    """The first room at or after `age` with a real point. Uses the past only."""
    r = jnp.arange(len(point))
    ok = (r >= age-1) & (r < age-1+WINDOW) & (jnp.abs(point) >= OPEN) & active
    return ok.any(), jnp.argmax(ok)


def grow(marks, labels, noise, meals):
    """19B: a whole life, read at the first opening after each age."""
    def step(carry, args):
        life, share = carry
        before = jax.nn.softmax(life.weights[:3])
        after, pend, seen = room(life, (*args, meals))
        share = f.TRACE_DECAY*(f.TRACE_DECAY*share + before)   # what "minus the expected" put in the trace
        off = fs.settle(pend, 0.)[0].weights[:3]
        return (after, share), (dict(seen, active=pend.active, weights=after.weights, trace=after.trace, base=after.base),
                                dict(off=off, d=after.weights[:3]-off, point=pend.point, share=share,
                                     before=before, gate=pend.gate))
    _, (seen, own) = jax.lax.scan(step, (fs.birth(), jnp.zeros(3, jnp.float32)), (marks, labels, noise))

    def read(age):
        ready, at = opening(own["point"], seen["active"], age)
        out = {k: v[at] for k, v in own.items() if k != "before"}
        return dict(out, ready=ready, at=at, stale=own["before"][jnp.maximum(at-STALE, 0)])
    return dict(seen=seen, at={str(a): read(a) for a in AGES})


def past(marks, labels, noise, age):
    """19C: an equal-food life, stopped at its opening just before the last policy update."""
    def step(life, args):
        after, pend, seen = room(life, (*args, jnp.full(3, fs.PLAIN, jnp.float32)))
        return after, (pend, seen)
    _, (pend, seen) = jax.lax.scan(step, fs.birth(), (marks, labels, noise))
    ready, at = opening(pend.point, pend.active, age)
    return jax.tree.map(lambda a: a[at], pend), dict(seen, ready=ready, at=at)


def futures(pend, lean, marks, labels, noise, worlds):
    """Every branch of one state under one set of draws. lean: +1 rich, -1 poor, 0 between."""
    on, off = fs.settle(pend, 1.)[0], fs.settle(pend, 0.)[0]
    deaf = on._replace(base=off.base)                 # weights get the point, the baseline does not
    n = len(marks)
    sign = dict(flat=jnp.zeros(n), hold=jnp.ones(n), swap=jnp.where(jnp.arange(n) == 0, 1., -1.))

    def live(life, world):
        def step(life, args):
            x, labels, draws, s = args
            entering = life.weights[:3]
            meals = fs.PLAIN + (fs.RICH-fs.PLAIN)*s*lean
            after, _, seen = room(life, (x, labels, draws, meals.astype(jnp.float32)))
            return after, dict(seen, weights=entering, need=fs.drive(after.body), alive=after.alive)
        return jax.lax.scan(step, life, (marks, labels, noise, sign[world].astype(jnp.float32)))[1]
    runs = {}
    for w in worlds:
        runs[w] = dict(on=live(on, w), off=live(off, w))
    runs["flat"]["deaf"] = live(deaf, "flat")
    return runs


def effect(runs, lean, world, arm):
    """Difference from the blocked branch: weights, rich-minus-poor chance, squared deficit."""
    a, b = runs[world][arm], runs[world]["off"]
    n = a["need"].shape[-1]
    now = jnp.where((world == "swap") & (jnp.arange(n) > 0), -1., 1.)
    chance = jax.nn.softmax(a["weights"])-jax.nn.softmax(b["weights"])
    return dict(weights=a["weights"]-b["weights"], rich=(chance@lean.astype(jnp.float32))/2*now,
                need=a["need"]-b["need"], level=b["need"])


def average(pend, lean, marks, labels, noise, worlds):
    """Mean over the futures of one state; raw choices never leave the device."""
    def one(x, y, z):
        runs = futures(pend, lean, x, y, z, worlds)
        out = {w: effect(runs, lean, w, "on") for w in worlds}
        out["deaf"] = effect(runs, lean, "flat", "deaf")
        leaves = [r for w in runs.values() for r in w.values()]
        return out, dict(finite=jnp.stack([r["finite"].all() for r in leaves]).all(),
                         clips=sum(r["clips"].sum() for r in leaves),
                         dead=sum((~r["alive"][-1]).astype(jnp.int32) for r in leaves))
    out, check = jax.vmap(one)(marks, labels, noise)
    return (jax.tree.map(lambda a: a.mean(0), out),
            dict(finite=check["finite"].all(), clips=check["clips"].sum(), dead=check["dead"].sum()))


def remaining(baseline, decay, room):
    """Derived share of a point's weight change left on entering room 1, 2, ... after the choice."""
    q = decay*(1-baseline)
    return 1 - baseline*decay/(1-q)*(1-q**(2*(room-1)))


grow_batch = jax.jit(jax.vmap(jax.vmap(grow)))
