"""Experiments 22 and 22B: paying for a look, the fixed rooms, two ways to learn it, the copies and the scores."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from fluctlight import anomaly_worlds as aw, checking_reference as ref, checking_stats as st
from fluctlight.models import anomaly as m21, checking as m, foresight as fs
from fluctlight.models.paid_cue import drive

jax.config.update("jax_default_matmul_precision", "highest")
F = lambda way: {k: jnp.asarray(v, jnp.float32) for k, v in way.items()}
MORNING = dict(gain=2., own_cue=1., night_gate=1., beta=0.)


def draws(seed, rooms, days):
    rng, n = np.random.default_rng(seed), rooms*days
    x = rng.integers(0, 2, n, dtype=np.int32)*2-1
    y = np.zeros((n, 3), np.int32)
    y[:, 0], y[:, 2] = x, rng.integers(0, 2, n)*2-1
    return dict(marks=x, labels=y, noise=np.concatenate([rng.gumbel(size=(n, 3)), rng.logistic(size=(n, 1))], 1).astype(np.float32),
                pay=rng.logistic(size=days).astype(np.float32), coins=np.int32(rng.integers(0, 2, days)*2-1),
                leans=np.int32([rng.permutation([1, 0, -1]) for _ in range(days)]))


def live(way, seed=5, rooms=16, lock=12, days=12, signs=None, full=True):
    z = draws(seed, rooms, days)
    s = np.int32(([1, -1, -1, 1, 1, -1]*days)[:days]) if signs is None else signs
    w = F(way)
    return z, s, jax.device_get(jax.jit(m.lifetime, static_argnums=(4, 5, 6, 7))(z, s, z["leans"], w, rooms, lock, days//2, full))


def state(way=None, **change):
    s = dict(m.birth(), past=jnp.array([0, 1, 1, -1]), w=jnp.asarray(np.random.default_rng(1).normal(size=m.SIZE), jnp.float32))
    return dict(s, **change)


def first_day(s, way, seed=3, sign=1, rooms=16, lock=12, name="own", **change):
    z = dict(draws(seed, rooms, 1), **change)
    b = jax.tree.map(lambda v: v[0], m.branches((name,)))
    a = (z["marks"], z["labels"], z["noise"], z["pay"][0], z["coins"][0], z["leans"][0], jnp.int32(sign))
    return jax.device_get(m.morning(s, a, F(way), b, rooms, lock, rooms, True))


# ---- the plan's numbers ----

def test_the_six_numbers_of_the_plan_and_its_counterexample():
    older = np.array([[ref.table(w, k) for k in (1, 2)] for w in range(3)])
    assert np.allclose(older, [[.700119, .308114], [.1928, .1928], [0, .8]], atol=1e-6)
    assert np.allclose(older, [[aw.chance(m.ENDS[k][None], w)[0][0] for k in (1, 2)] for w in range(3)])
    gain = 8*.25*np.minimum(older, 1-older)-.25
    assert np.allclose(gain, [[.34976, .36623], [.1356, .1356], [-.25, .15]], atol=1e-5)
    d = gain[1:]
    values = [d.mean(), d.mean()/2, d[:, 1].sum()/4, (d.sum()-d[1, 0])/4]
    assert np.allclose(values, [.0428, .0214, .0714, .1053], atol=1e-4) and abs(values[3]-values[2]-.0339) < 1e-4


def test_how_much_of_a_check_a_fading_trace_can_feel():
    share = lambda k: sum(.64**r for r in range(1, k+1))/k
    assert abs(share(8)-.216) < 5e-4 and abs(share(12)-.1475) < 5e-4
    assert abs(share(8)-1.778*(1-.64**8)/8) < 1e-3


def test_shapes_come_as_often_as_in_long_histories():
    rng = np.random.default_rng(0)
    s = aw.history(rng.random((400, 200)), rng.random((400, 200))).astype(int)
    one, two = aw.shapes(*(s[..., i:196+i] for i in range(4)))
    seen = np.stack([(~one & ~two).mean((0, 2)), one.mean((0, 2)), two.mean((0, 2))], 1)
    assert np.allclose(st.frequency().sum(1), 1) and np.abs(seen-st.frequency()).max() < .01


# ---- one life ----

def test_without_paying_it_is_the_individual_of_21C():
    days, rooms = 6, 64
    z, s, r = live(m.way(mode=m.TABLE, table=(0., 0., 0.)), rooms=rooms, lock=1, days=days)
    end, out = jax.device_get(m21.spend(m21.newborn(0), z["marks"], z["labels"], z["noise"], jnp.asarray(s), jnp.asarray(s), jnp.asarray(z["leans"]), 0, m21.mask("own_today"), 2))
    assert np.array_equal(out["gate"], r["all_gate"]) and np.array_equal(out["side"], r["all_side"])
    at = [*range(6), *(6+m21.SOURCES.index(k) for k in (*m21.SHAPED, "today"))]
    assert np.abs(end[0].weights[at]-r["end"]["w"][:10]).max() < 1e-5 and np.array_equal(end[1]["past"], r["end"]["past"])


def test_paying_costs_once_and_everything_balances():
    s = state()
    buy, skip, free = (first_day(s, m.way(), name=n) for n in ("buy", "skip", "free"))
    assert abs(buy["spent"]-16*1.125-.25) < 1e-5 and abs(skip["spent"]-18) < 1e-5 and abs(free["spent"]-18) < 1e-5
    assert buy["paid"] and free["paid"] and not skip["paid"]
    one = [first_day(s, m.way(price=0.), name=n) for n in ("buy", "skip")]
    assert one[0]["gate"][0] == one[1]["gate"][0]


def test_the_decision_does_not_see_today():
    s, w = state(), m.way(**MORNING)
    z = draws(3, 16, 1)
    other = {k: v.copy() for k, v in draws(99, 16, 1).items()}
    for k in ("marks", "labels", "noise"):
        other[k][0] = z[k][0]                               # the first room itself is seen; everything after it may differ
    base = F(w)

    def hope(sign, z_, coin):
        a = (z["marks"][0], z["labels"][0], z["noise"][0], z["pay"][0], coin, z["leans"][0], sign, 0)
        return jax.device_get(m.room(s, a, base, 16, 12)[1])
    rows = [hope(sign, z, coin) for sign in (1, -1) for coin in (1, -1)]
    assert all(r["hope"] == rows[0]["hope"] and r["paid"] == rows[0]["paid"] and np.array_equal(r["probs"], rows[0]["probs"]) for r in rows)
    late = [first_day(s, w, sign=sign, **{k: v for k, v in o.items() if k in ("marks", "labels", "noise")}) for sign in (1, -1) for o in (z, other)]
    assert len({bool(r["paid"]) for r in late}) == 1 and len({int(r["gate"][0]) for r in late}) == 1


def test_who_dies_from_paying_hears_nothing():
    s = state(body=jnp.float32(1.), reserve=jnp.float32(.6), w=jnp.zeros(m.SIZE))        # 1.6-.5625+1.25-.5625 = 1.725
    r = first_day(s, m.way(price=1.8, beta=0.), name="buy")
    assert r["paid"] and not r["lived"] and (r["gate"][1:] == -1).all() and (r["side"][1:] == -1).all() and r["locked"] == 0
    a = draws(3, 16, 1)
    step = (a["marks"][0], a["labels"][0], a["noise"][0], jnp.float32(1e9), 1, a["leans"][0], 1, 0)
    after = jax.device_get(m.room(s, step, F(m.way(price=1.8)), 16, 12)[0])
    assert after["cue"] == 0 and not after["alive"] and (after["heard"] == 0).all()
    assert first_day(s, m.way(price=1.8, beta=0.), name="skip")["gate"][1] >= 0


def test_the_entrance_is_fixed_and_not_learned_as_a_choice():
    for lock in (8, 12):
        r = first_day(state(), m.way(), lock=lock, name="buy")
        assert len(set(r["gate"][1:lock+1])) == 1
    s = dict(state(), goal=jnp.int32(1), e=jnp.ones(m.SIZE))
    z = draws(3, 16, 1)
    after, out = m.room(s, (z["marks"][4], z["labels"][4], z["noise"][4], 0., 1, z["leans"][0], 1, 4), F(m.way()), 16, 12)
    assert out["gate"] == 1 and np.allclose(after["e"][:3], .64) and np.allclose(after["e"][m.MEMORY:], .64)


def test_a_late_cue_cannot_move_the_entrance_and_a_false_one_is_the_coin():
    s = state(w=jnp.zeros(m.SIZE).at[m.TODAY].set(9.))
    for seed in range(6):
        free = m.way(price=0., beta=0.)
        late, skip, early = (first_day(s, free, seed=seed, sign=-1, name=n) for n in ("late", "skip", "buy"))
        assert late["gate"][1] == skip["gate"][1] and early["went"] == -1
        coin = draws(seed, 16, 1)["coins"][0]
        assert first_day(s, free, seed=seed, sign=-1, name="fake")["went"] == coin


def test_the_free_choice_is_one_of_the_forced_ones():
    for seed in range(4):
        own, buy, skip = (first_day(state(), m.way(**MORNING), seed=seed, name=n) for n in ("own", "buy", "skip"))
        want = buy if own["paid"] else skip
        assert all(np.array_equal(own[k], want[k]) for k in own)


def test_entrances_have_no_names_and_signs_no_side():
    s, order = state(), np.array([2, 0, 1])
    z = draws(4, 16, 1)
    turned = dict(s, w=s["w"].at[:3].set(s["w"][order]).at[3:6].set(s["w"][3+order]))
    noise = z["noise"].copy()
    noise[:, :3] = noise[:, order]
    a = first_day(s, m.way(), seed=4, name="buy")
    b = first_day(turned, m.way(), seed=4, name="buy", labels=z["labels"][:, order], noise=noise, leans=z["leans"][:, order])
    assert np.array_equal(a["gate"], order[b["gate"]]) and np.array_equal(a["side"], b["side"]) and a["locked"] == b["locked"]
    x = m.features(s, z["leans"][0], F(m.way()), 1, 8)
    y = m.features(dict(s, past=-s["past"]), -z["leans"][0], F(m.way()), 1, 8)
    assert np.array_equal(x, y) and np.abs(x).sum() > 0


def test_the_night_teaches_the_morning_once():
    s = state(usual=jnp.float32(.01))
    w = F(m.way(**MORNING, night_pay=1., price=.5))
    z = draws(8, 16, 1)
    for push in (1e9, -1e9):
        x, seen = s, []
        for t in range(16):
            x, _ = m.room(x, (z["marks"][t], z["labels"][t], z["noise"][t], jnp.float32(push), 1, z["leans"][0], 1, t), w, 16, 12)
            seen.append(jax.device_get(x))
        assert all(np.array_equal(v["w"][m.PAY:], s["w"][m.PAY:]) for v in seen[:-1])
        p = 1/(1+np.exp(-2*float(s["w"][m.PAY+1])))
        gain = float(seen[0]["then"]-drive(seen[-1]["body"]))-.01
        want = 1.5*gain*2*((push > 0)-p)
        assert abs(float(x["w"][m.PAY+1]-s["w"][m.PAY+1])-want) < 1e-5 and abs(float(x["usual"])-.01-.1*gain) < 1e-6


def test_the_two_curiosities_pay_for_different_things():
    s = state()
    w = F(m.way(surprise=1., progress=0.))
    z = draws(3, 16, 1)
    step = lambda s, sign, w: m.room(s, (z["marks"][0], z["labels"][0], z["noise"][0], jnp.float32(1e9), 1, z["leans"][0], sign, 0), w, 16, 12)[0]
    known = dict(s, says=jnp.ones(3), heard=jnp.array([4, 4, 4]))                        # expects the cue to equal the newest sign, which is -
    d = [float(step(known, sign, w)["base"]-step(known, sign, dict(w, surprise=jnp.float32(0.)))["base"]) for sign in (-1, 1)]
    assert abs(d[0]) < 1e-7 and abs(d[1]-.1*4) < 1e-5
    grow = dict(w, surprise=jnp.float32(0.), progress=jnp.float32(1.))
    young = dict(s, kept=jnp.ones(3), heard=jnp.array([1, 1, 1]))                        # its second cue trains the forecast
    assert float(step(young, -1, grow)["base"]-step(young, -1, dict(grow, progress=jnp.float32(0.)))["base"]) > 0


# ---- second calculation ----

def reference(way, tamper=False, **k):
    z, s, r = live(way, **k)
    one = lambda v: np.asarray(v)[None]
    gate = r["all_gate"].copy()
    if tamper:
        gate[40] = (gate[40]+1) % 3
    q = ref.lifetimes({k_: one(v) for k_, v in z.items()}, one(s), {k_: one(np.float32(v)) for k_, v in way.items()},
                      dict(gate=one(gate), side=one(r["all_side"]), paid=one(r["all_paid"]), state=one(r["state"])), k.get("rooms", 16), k.get("lock", 12))
    return q, r


def test_every_way_of_living_agrees_with_the_reference():
    ways = [m.way(), m.way(price=.5, stock=20.), m.way(mode=m.TABLE, table=(0., 1., .5)), m.way(mode=m.HUNGRY, limit=5.), m.way(mode=m.DOUBT, limit=.5),
            m.way(**MORNING), m.way(**MORNING, night_pay=1.), m.way(**MORNING, surprise=.05, useful=0.), m.way(**MORNING, progress=.5), m.way(late=1.)]
    for i, w in enumerate(ways):
        q, r = reference(w, seed=i)
        assert q["worst"] < 1e-4 and np.array_equal(q["food"][0]*8, r["food"]) and np.array_equal(q["alive"][0], r["alive"])


def test_the_reference_notices_another_choice():
    with unittest.TestCase().assertRaises(AssertionError):
        reference(m.way(), tamper=True)


def test_starving_is_followed_too():
    q, r = reference(m.way(mode=m.TABLE, table=(1., 1., 1.), price=2.), days=16)
    assert not r["alive"][-1] and np.array_equal(q["alive"][0], r["alive"]) and np.array_equal(q["food"][0]*8, r["food"])


def test_cutting_the_point_leaves_the_forecasts_going():
    z = draws(2, 64, 4)
    s = np.int32([1, -1, 1, 1])
    go = lambda *a: jax.device_get(m21.spend(m21.newborn(1), z["marks"], z["labels"], z["noise"], jnp.asarray(s), jnp.asarray(s), jnp.asarray(z["leans"]), 1, m21.mask("own"), 1, False, *a))
    (plain, _), _ = go()
    (on, _), a = go(1.)
    (off, _), b = go(0.)
    assert all(np.array_equal(x, y) for x, y in zip(plain, on)) and not np.array_equal(on.weights, off.weights)
    assert np.abs(off.theta).sum() > 0 and off.visits.sum() == 256
    old, fs.BETA = fs.BETA, 0.                              # no point at all is the same as a point that is kept away
    try:
        (none, _), _ = go(1.)
    finally:
        fs.BETA = old
    assert np.array_equal(none.weights, off.weights)


# ---- scores ----

def test_same_number_at_random_is_the_formula():
    rng = np.random.default_rng(3)
    q, d = rng.random((50, 3, 2)), rng.normal(size=(50, 3, 2))
    y = np.zeros((50, 3, 2, 6))
    y[..., st.BUY] = d
    x = st.fifteen(q, y, np.zeros((50, 3, 2)), np.zeros(50))
    own = (q*d).mean(-1)
    shuffled = (own+(q[..., ::-1]*d).mean(-1))/2            # the same two decisions, in the old order or exchanged
    assert np.allclose(x[:, 8], (own-shuffled)[:, 1:].mean(1))
    even = st.fifteen(np.full_like(q, .5), y, np.zeros((50, 3, 2)), np.zeros(50))
    assert np.allclose(even[:, [6, 7, 8]], 0) and np.allclose(even[:, 9], -even[:, 12])


def test_the_dead_are_not_counted_as_undecided():
    """Development of 22B once drew the growing curve with the dead at one half, from day 128 on."""
    alive = np.ones((1, 3, 1, 32), bool)
    alive[0, 1, 0, 9:] = False
    on = st.started(alive)
    r = dict(alive=alive, kind=np.zeros(alive.shape, np.int8), hope=np.where(on, 2., 0.), food=on*8, paid=on, rooms=np.array([[[512], [150], [512]]]))
    total, days = st.curve(r, 16)
    assert days[:, 0, :, 0].tolist() == [[16, 16], [10, 0], [16, 16]] and np.allclose(total[1, 0, 0, 0]/10, 1/(1+np.exp(-2)))
    assert st.sound(r, 16).sum() == 74
    for bad in (dict(food=np.ones(alive.shape)), dict(rooms=np.full((1, 3, 1), 512))):
        try:
            st.sound(dict(r, **bad), 16)
        except Exception as e:
            assert "death" in str(e) or "days" in str(e)
        else:
            raise AssertionError("a broken life passed")


def test_the_number_of_units_follows_the_formula():
    x = np.random.default_rng(5).normal(size=(4000, 15))*.01
    x[:, 14] *= 90_000
    usable = np.arange(4000) % 4 > 0
    r, z = st.units(x, usable), st.z_value(15)
    assert np.isclose(r["need"][14], (z*x[:, 14].std(ddof=1)/23)**2) and np.isclose(r["need"][9], (z*x[usable, 9].std(ddof=1)/.0025)**2/.75)
    assert r["units"] % 1024 == 0 and r["units"] >= max(r["need"]) and r["units"]-max(r["need"]) < 1024 and not r["capped"]


def test_verdicts():
    assert st.judge(.1, .2, 0) == "support" and st.judge(-.2, -.1, 0) == "reject" and st.judge(-.1, .1, 0) == "hold"
    assert st.judge(-.05, .05, (-.1, .1)) == "support" and st.judge(.11, .2, (-.1, .1)) == "reject" and st.judge(.05, .15, (-.1, .1)) == "hold"
    t = st.rows(np.stack([np.ones(20), np.arange(20.)+50], 1), ("same", "large"), (0., 0.), 2)
    assert t[0]["verdict"] == "hold" and t[1]["verdict"] == t[1]["resampled_verdict"] == "support"
    assert st.items(t, dict(a=(0, 1), b=(1,))) == dict(a="hold", b="support")


def test_the_turning_price_and_its_error():
    prices = np.arange(9)/16
    rng = np.random.default_rng(1)
    true = rng.normal(.8, .1, 4000)
    felt = .15*true[:, None]-prices+rng.normal(0, .05, (4000, 1))
    r = st.felt_share(felt, true, prices)
    m_ = true.mean()
    assert abs(st.crossing(felt.mean(0), prices)-felt[:, 0].mean()) < 1e-12 and abs(r.mean()-felt[:, 0].mean()/m_) < 1e-9
    want = (felt[:, 0]-felt[:, 0].mean())/m_-felt[:, 0].mean()/m_**2*(true-m_)
    assert np.allclose(r-r.mean(), want, atol=1e-5)


Checking = type("Checking", (unittest.TestCase,), {k: staticmethod(f) for k, f in list(globals().items()) if k.startswith("test_")})


if __name__ == "__main__":
    unittest.main()
