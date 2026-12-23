"""Second count of experiments 20, 20B and 20C from the saved records alone. NumPy only; imports no experiment code.

--replay N also rebuilds N evenly spaced blocks of experiment 20 from their seeds (needs JAX) and compares the
SHA-256 of every action, world and end state with the archived digest.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
Z6, Z4 = NormalDist().inv_cdf(1-.05/12), NormalDist().inv_cdf(1-.05/8)
STATE = ["weights", "trace", "base", "phys", "point", "body", "reserve", "gate"]
SAVED = dict(core=STATE+["seed", "ready", "at", "lean", "role", "coin", "record", "choice", "see_delta", "see_update",
                         "see_first_order", "see_long", "see_count", "see_last"],
             fade=STATE+["seed", "ready", "at", "lean", "role", "coin", "record", "see_delta", "see_update", "short", "long",
                         "count", "update_long"],
             tally=STATE+["seed", "ready", "at", "lean", "role", "coin", "see_delta", "see_update", "notes", "looked", "archive",
                          "short"]+["pick_"+k for k in (
                              "tally1", "tally2", "tally4", "tally8", "archive", "weighted", "swapped", "archive_count")]
             + ["num_"+k for k in ("tally1", "tally2", "tally4", "tally8", "archive", "weighted", "swapped", "archive_count")])


def near(a, b, tol=1e-9, name=""):
    gap = float(np.max(np.abs(np.asarray(a, float)-np.asarray(b, float))))
    assert gap <= tol, (name, gap)
    return gap


def softmax(w):
    p = np.exp(w-w.max(-1, keepdims=True))
    return p/p.sum(-1, keepdims=True)


def delta(a, bonus=.5, rate=1.5):
    """Difference in the next chance of the rich place minus the poor one, with and without the point."""
    w, e = a["weights"][..., :3].astype(float), a["trace"][..., :3].astype(float)
    base, phys, point = (a[k].astype(float)[..., None] for k in ("base", "phys", "point"))
    lean = a["lean"].astype(float)
    lean = lean[:, None] if w.ndim == 3 else lean
    off, on = np.clip(w+rate*(phys-base)*e, -16, 16), np.clip(w+rate*(phys+bonus*point-base)*e, -16, 16)
    return ((softmax(on)-softmax(off))*lean).sum(-1), ((on-off)*lean).sum(-1)


def left(alpha, lam, rooms):
    q = lam*(1-alpha)
    return np.array([1-alpha*lam*(1-q**(2*h))/(1-q) for h in range(rooms)])


def pick(sign, coin):
    coin = np.reshape(coin, (-1, *[1]*(np.ndim(sign)-1)))
    return np.where(sign > 0, 1, np.where(sign < 0, 0, coin))


def sign(x, tie=1e-7):
    return np.sign(x)*(np.abs(x) > tie)


def interval(x, z, limit=None):
    m, s = float(np.mean(x)), float(np.std(x, ddof=1)/np.sqrt(len(x)))
    r = dict(mean=m, lower=m-z*s, upper=m+z*s)
    if limit is not None:
        r["verdict"] = "support" if r["lower"] > limit else "reject" if r["upper"] < limit else "hold"
    return r


def agree(mine, theirs, name):
    for k in mine:
        if k == "verdict":
            assert mine[k] == theirs[k], (name, k)
        else:
            near(mine[k], theirs[k], 1e-9, name+" "+k)
    print(f"  {name}: {mine['mean']:+.5f} [{mine['lower']:+.5f}, {mine['upper']:+.5f}] {mine.get('verdict', '')}")


def load(root, part):
    d = root/part
    with np.load(d/"units.npz") as z:
        a = {k: z[k] for k in z.files}
    s = json.loads((d/"summary.json").read_text())
    if "decisions" in s:
        buf = io.BytesIO()
        np.savez_compressed(buf, **{k: a[k] for k in sorted(SAVED[part])})
        same = hashlib.sha256(buf.getvalue()).hexdigest() == s["decisions"]["sha256"]
        print(f"{part}: {s['exp_id']} {s['git_commit'][:7]} units {s['units']}; decisions file rebuilt with the same SHA-256: {same}")
        assert same
    assert np.array_equal(a["seed"], s["seed_base"]+np.arange(s["units"]))
    return a, s


def core(root):
    a, s = load(root, "core")
    n, f = s["units"], s["futures"]
    d, step = delta(a)
    near(d, a["see_delta"], 1e-5)
    r = left(.1, .8, 64)
    m = a["record"]/64
    ahead, count = np.einsum("nwh,h->nw", m, r), a["record"].sum(-1)
    near(ahead, a["see_long"], 1e-4)
    way = sign(d)[:, None]
    mine = dict(short=pick(way, a["coin"]), long=pick(way*sign(ahead), a["coin"]), count=pick(way*sign(count), a["coin"]),
                update_long=pick(sign(step)[:, None]*sign(ahead), a["coin"]), end=pick(way*sign(a["record"][..., -1]), a["coin"]),
                swapped=pick(way*sign(ahead[:, [1, 0, 3, 2]]), a["coin"]))
    order = ["short", "reverse", "long", "on", "off", "point", "update", "end", "count", "update_long"]
    order += ["first_order_long", "swapped", "all_plus", "cut", "crossed"]
    apart = {k: int((np.broadcast_to(v, (n, 4)) != a["choice"][..., order.index(k)]).sum()) for k, v in mine.items()}
    print("  decisions that differ from the saved ones:", apart)
    assert not any(apart.values())
    with np.load(root/"core/futures.npz") as z:
        off, gain, lived = z["off"].astype(np.int64), z["gain"].astype(np.int64), z["lived"]
    assert off.shape == (n, f, 4)
    np.testing.assert_array_equal(off.sum(1), a["food"][:, 1, :, -1])
    np.testing.assert_array_equal((off+gain).sum(1), a["food"][:, 0, :, -1])
    y = np.stack([off+gain, off], -1).sum(1)/8/f                         # [unit, world, (on, off)]
    on, short, long = y[..., 0], mine["short"][:, 0], mine["long"]
    side = np.where(short == 1, 1, -1)
    ab = side[:, None]*(y[..., 0]-y[..., 1])
    chosen = np.where(long == 1, on, y[..., 1])
    first = np.where(short[:, None] == 1, on, y[..., 1])
    cols = [ab[:, 0], -ab[:, 1], -ab[:, 2], ab[:, 3], (chosen-first).mean(1),
            chosen[:, 2:].mean(1)-np.maximum(y[:, 2:, 0].mean(1), y[:, 2:, 1].mean(1))]
    for i, (x, limit) in enumerate(zip(cols, (0, .005, .005, .005, .005, .005))):
        agree(interval(x, Z6, limit), s["main"][i], f"item {i+1}")
    print("  deaths", int((lived < 64).sum()), "of", lived.size, "| futures where on = off exactly:", np.round((gain == 0).mean((0, 1)), 3))
    with np.load(root/"core/checked.npz") as z:
        g, w = z["gate"], z["signs"]
    k, j = g.shape[:2]
    lean = np.broadcast_to(a["lean"][:k, None, None, None], (*g.shape[:4], 3))
    food = 9+np.take_along_axis(lean, g.astype(int), -1)*w[:, :, None]
    np.testing.assert_array_equal(food[:, :, 1].sum(-1), off[:k, :j])
    np.testing.assert_array_equal(food[:, :, 0].sum(-1), (off+gain)[:k, :j])
    print(f"  food recounted room by room for {k*j*8} saved paths")
    flip = (w[:, :, 2:] == 1).sum(-1)
    assert np.array_equal(w[:, :, 2, -1], w[:, :, 3, -1]) and (w[..., 0] == 1).all()
    print("  E and L end alike in every saved future; mean room of change", np.round([flip[..., i][flip[..., i] < 64].mean()+1 for i in (0, 1)], 1))


def fade(root):
    a, s = load(root, "fade")
    f = s["futures"]
    d, step = delta(a)
    near(d, a["see_delta"], 1e-5)
    share = np.stack([left(*r, 12) for r in s["rates"]])
    ahead = np.einsum("nwh,rh->nrw", a["record"].astype(float), share)
    short = pick(sign(d), a["coin"])
    own = pick(sign(d)[:, None, None]*np.sign(ahead), a["coin"])
    assert np.array_equal(short, a["short"]) and np.array_equal(own, a["long"])
    y = a["food"]/8/f                                                    # [unit, rate, world, (on, off)]
    ab = np.where(short == 1, 1, -1)[:, None, None]*(y[..., 0]-y[..., 1])
    near(ab, np.where(short == 1, 1, -1)[:, None, None]*a["gain"][..., -1]/8/f, 1e-12)
    chosen = np.where(own == 1, y[..., 0], y[..., 1])
    cols = [ab[:, 1, 0], -ab[:, 0, 0], -ab[:, 1, 1], chosen[:, 1].mean(1)-y[:, 1].mean(1).max(-1),
            chosen[:, :2, 0].mean(1)-y[:, :2, 0].mean(1).max(-1)]
    for i, x in enumerate(cols):
        agree(interval(x, Z6, 0), s["main"][i], f"B{i+1}")
    even = np.zeros((2, 12))
    for good in (3, 4, 5):
        even[0] += np.where(np.arange(12) < good, 1, -1)/3
        even[1] += np.where((np.arange(12) == 0) | ((np.arange(12) >= 7) & (np.arange(12) < 6+good)), 1, -1)/3
    base, inside, widest = .125*np.abs(np.where(a["ready"], a["see_delta"], 0).astype(float)), [], 0
    for row in s["B6"]["rows"]:
        x = ab[:, row["rate"], "PQ".index(row["world"])]
        r = x.mean()/base.mean()
        half = Z6*np.std(x-r*base, ddof=1)/base.mean()/np.sqrt(len(x))
        t = share[row["rate"]]@even["PQ".index(row["world"])]
        near([r, r-half, r+half, t], [row["value"], row["lower"], row["upper"], row["theory"]], 1e-6)   # runner: float32 mean of |delta|
        inside.append(abs(r-t)+half < .15)
        widest = max(widest, abs(r-t))
    assert all(inside) == (s["B6"]["verdict"] == "support")
    print(f"  B6: {sum(inside)} of 12 inside; largest gap from the formula {widest:.3f}")


def tally(root):
    a, s = load(root, "tally")
    f = s["futures"]
    d, _ = delta(a)
    near(d, a["see_delta"], 1e-5)
    note = np.cumsum(a["notes"].astype(int), -1)
    r = left(.1, .8, 64)
    numbers = dict(tally1=note[..., 0], tally2=note[..., 1], tally8=note[..., 7], swapped=note[:, [1, 0, 3, 2], 7],
                   archive=a["archive"]@r)
    for k, v in numbers.items():
        assert np.array_equal(pick(sign(d)*np.sign(v), a["coin"]), a["pick_"+k]), k
    y = a["food"]/8/f                                                    # [unit, world, (on, off)]

    def got(c):
        return np.where(c == 1, y[..., 0], y[..., 1])
    base = got(a["short"])
    over = {k: got(a["pick_"+k])-base for k in numbers}
    agree(interval(over["tally8"].mean(1), Z4, .005), s["main"]["C1"], "C1")
    agree(interval((over["tally8"]-over["swapped"])[:, 2:].mean(1), Z4, .005), s["main"]["C2"], "C2")
    x, b = over["tally8"].mean(1), over["archive"].mean(1)
    q = x.mean()/b.mean()
    half = Z4*np.std(x-q*b, ddof=1)/b.mean()/np.sqrt(len(x))
    near([q, q-half, q+half], [s["main"]["C3"][k] for k in ("value", "lower", "upper")])
    print(f"  C3: {q:.4f} [{q-half:.4f}, {q+half:.4f}] {'support' if q-half > .8 else 'other'}")
    c4 = interval((over["tally2"]-over["tally1"]).mean(1), Z4)
    agree(c4, s["main"]["C4"], "C4")
    assert ("support" if c4["upper"] < 0 else "reject" if c4["lower"] > 0 else "hold") == s["main"]["C4"]["verdict"]


def replay(root, blocks):
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
    import jax
    import exp20 as e
    jax.config.update("jax_default_matmul_precision", "highest")
    s = json.loads((root/"core/summary.json").read_text())
    lines = (root/"core/digest.txt").read_text().splitlines()[1:]
    done = 0
    for i in np.linspace(0, len(lines)-1, blocks).astype(int):
        seed, n, *want = lines[i].split()
        first, n = int(seed)-s["seed_base"], int(n)
        chunk = s["seed_base"]+first//1024*1024+np.arange(min(1024, s["units"]))   # as run: the last digit depends on the batch
        z = e.stack([e.begin(x, 63) for x in chunk])
        (pend, _), ready, _, _ = jax.device_get(e.past_batch(z["marks"], z["labels"], z["noise"]))
        at = slice(first % 1024, first % 1024+n)
        r = jax.device_get(e.run_core(e.part(pend, at), ready[at], z["lean"][at], z["role"][at], e.keys(chunk[at], s["futures"])))
        assert [e.digest(r["signs"], r["gate"], r["side"]), e.digest(r["food"], r["need"], r["end"])] == want, seed
        done += 1
    print(f"replay: {done} of {len(lines)} blocks rebuilt from seeds with the archived SHA-256")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT/"docs/results/durable-change")
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--replay", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="read the core only")
    o = parser.parse_args()

    class At:                                                             # root/part/stage
        def __truediv__(self, part):
            head, *tail = str(part).split("/")
            return Path(o.root, head, o.stage, *tail)
    for job in (core,) if o.dry_run else (core, fade, tally):
        job(At())
    if o.replay:
        replay(At(), o.replay)
    print("all checks passed")
