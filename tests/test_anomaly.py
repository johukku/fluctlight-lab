"""Experiment 21: worlds, tokens, readings, wiring, and the individual that learns what an anomaly means."""
import itertools
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from fluctlight import anomaly_reference as ref, anomaly_stats as st, anomaly_worlds as aw
from fluctlight.models import anomaly as m, durable as d, foresight as fs

jax.config.update("jax_default_matmul_precision", "highest")
ALL = np.array(list(itertools.product([1, -1], repeat=8)), np.int8)


def signs(text):
    return np.array([{"+": 1, "-": -1, "0": 0}[c] for c in text], np.int8)


def draws(seed, periods, n=None):
    """One individual's marks, outcomes, noise and layouts."""
    rng, rooms = np.random.default_rng(seed), periods*64
    x = rng.integers(0, 2, rooms, dtype=np.int32)*2-1
    y = np.zeros((rooms, 3), np.int32)
    y[:, 0], y[:, 2] = x, rng.integers(0, 2, rooms)*2-1
    z = np.concatenate([rng.gumbel(size=(rooms, 3)), rng.logistic(size=(rooms, 1))], 1).astype(np.float32)
    return x, y, z, jnp.asarray(np.stack([rng.permutation([1, 0, -1]) for _ in range(periods)]), jnp.int32)


def spend(name, seed=3, periods=6, world=0, wait=1, s=None, other=None, full=False):
    x, y, z, l = draws(seed, periods)
    s = np.array([1, -1, -1, 1, 1, -1]*3)[:periods] if s is None else s
    other = np.roll(s, 1) if other is None else other
    return jax.device_get(m.spend(m.newborn(world), x, y, z, jnp.asarray(s, jnp.int32), jnp.asarray(other, jnp.int32), l, world,
                                  m.mask(name), wait, full))


# ---- worlds ----

def test_neighbours_differ_equally_often_in_every_world():
    go, plus, start = aw.CHAINS
    for w in range(3):
        assert np.allclose(go[w][start[w] > 0].sum(1), 1) and np.allclose(start[w] @ go[w], start[w])
        rate = sum(start[w][i]*go[w][i, j]*(plus[w][i]*(1-plus[w][j])+(1-plus[w][i])*plus[w][j]) for i in range(6) for j in range(6))
        assert abs(rate-.1928) < 1e-12 and abs(start[w] @ plus[w]-.5) < 1e-12


def test_filter_equals_the_sum_over_every_hidden_path():
    for w in range(3):
        every_path(w)


def every_path(w):
    go, plus, start = (c[w] for c in aw.CHAINS)
    states = np.flatnonzero(start)
    got, like = aw.chance(ALL, w)
    for i in range(0, 256, 5):
        paths = [(h, start[h]) for h in states]
        for t, s in enumerate(ALL[i]):
            shown = [(h, p*(plus[h] if s > 0 else 1-plus[h])) for h, p in paths]
            if t < 7:
                paths = [(j, p*go[h, j]) for h, p in shown if p for j in np.flatnonzero(go[h])]
        total = sum(p for _, p in shown)
        assert abs(total-like[i]) < 1e-12
        if total:
            assert abs(sum(p*(go[h] @ plus) for h, p in shown)/total-got[i]) < 1e-12
    assert abs(like.sum()-1) < 1e-12
    real = like > 0
    assert np.allclose((got+got[::-1])[real], 1)
    assert np.allclose(got[real], ref.next_plus(ALL[real], w))


def test_the_four_numbers_of_the_plan():
    rows = np.stack([signs(t) for t in ("+++++++-", "++++++--", "++-++--+", "++++---+")])
    assert np.allclose(aw.chance(rows, 0)[0], [.75248745, .36906233, .73018169, .42872453], atol=1e-8)
    assert np.allclose(aw.chance(rows, 1)[0], [.1928, .1928, .8072, .8072], atol=1e-12)


def test_worlds_are_built_twice():
    rng = np.random.default_rng(7)
    u, v = rng.random((3000, 40)), rng.random((3000, 40))
    s = aw.history(u, v)
    assert np.array_equal(s, ref.worlds(u, v))
    runs = np.diff(np.flatnonzero(np.diff(s[:, 2].ravel())))      # world C never stays for one period only
    assert (s[:, 2, 1:-1][(s[:, 2, 1:-1] != s[:, 2, :-2]) & (s[:, 2, 1:-1] != s[:, 2, 2:])]).size == 0 and len(runs)


def test_a_second_token_cannot_win_in_worlds_a_and_b_but_can_in_c():
    for w in range(3):
        p, like = aw.chance(ALL, w)
        a, b, c, e = ALL[:, 4:].astype(int).T
        two = aw.shapes(a, b, c, e)[1]
        back = (like*two*np.where(b > 0, p, 1-p)).sum()/(like*two).sum()
        assert (back < .5) == (w < 2)


# ---- tokens and readings ----

PATTERNS = [
    ("++-+", (1, 0)), ("++--", (-1, 0)), ("--+-", (1, 0)), ("--++", (-1, 0)), ("++--+", (-1, 1)), ("++---", (-1, -1)),
    ("+-+", (0, 0)), ("++0+", (0, 0)), ("++-0+", (0, 0)), ("0++-+", (1, 0)), ("+++++++", (0, 0)), ("++-++-", (1, 0)), ("++-++-+", (2, 0)),
    ("+-+-+-", (0, 0)), ("0000", (0, 0))]


def test_tokens_count_only_unbroken_patterns():
    for text, want in PATTERNS:
        s = signs(text)
        assert tuple(aw.tokens(s)[0]) == want == ref.votes(list(s))
        assert tuple(aw.tokens(-s)[0]) == want


def test_tokens_agree_with_a_written_list_and_do_not_cross_the_boundary():
    s = np.random.default_rng(2).choice([1, -1, 0], (300, 40), p=[.48, .48, .04])
    assert np.array_equal(aw.tokens(s)[0], [ref.votes(list(r)) for r in s])
    life, late = signs("++-"), signs("+")
    assert tuple(aw.tokens(life)[0]) == (0, 0) and tuple(aw.tokens(np.concatenate([life, late]))[0]) == (1, 0)


READINGS = [
    ("+++++++-", 2, 0, 1), ("+++++++-", -1, 5, -1), ("+++++++-", 0, 5, -1), ("++++++--", 5, 1, 1), ("++++++--", 5, -1, -1),
    ("++++++--", 5, 0, -1), ("++++++++", 5, 5, 1), ("-------+", 1, 0, -1), ("++++++-0", 1, 1, -1), ("00000000", 1, 1, 0),
    ("+++++0+-", 3, 3, -1), ("+0000000", 3, 3, 1)]


def test_readings():
    for text, first, second, want in READINGS:
        assert aw.after(signs(text), first, second) == want == ref.read(signs(text), first, second)


def test_rules_use_only_what_was_seen_and_mirror():
    rng = np.random.default_rng(4)
    life, late = (rng.choice([1, -1, 0], (50, 3, n), p=[.49, .49, .02]) for n in (32, 8))
    a, _ = aw.guesses(life, late, life*63.)
    b, _ = aw.guesses(-life, -late, -life*63.)
    assert all(np.array_equal(a[k], -b[k]) for k in a) and len(a) > 80
    for k in (2, 3, 4):
        assert np.array_equal(aw.table(life, late, k), -aw.table(-life, -late, k))


# ---- one point, 21 and 21B ----

def setUpModule():
    global HOME
    x, y, z, l = draws(11, 9)
    s = jnp.array([1, 1, -1, 1, 1, -1, -1, 1], jnp.int32)
    HOME = (x[:575], y[:575], z[:575], s, l[:8]), jax.device_get(jax.jit(m.dwell)(x[:575], y[:575], z[:575], s, l[:8]))


def test_what_is_seen_is_there():
    (_, _, _, s, _), (_, o) = HOME
    assert o["ok"] and o["odd"] == 0 and np.array_equal(o["sign"][o["sign"] != 0], np.asarray(s)[o["sign"] != 0])


def test_middle_place_or_first_room_alone_tells_nothing():
    x, y, z, l = draws(5, 1)
    z = z.copy()
    z[:, :3] = 0
    middle = int(np.flatnonzero(l[0] == 0)[0])
    z[:, middle] = 60.
    _, o = m.dwell(np.tile(x, 2)[:127], np.tile(y, (2, 1))[:127], np.tile(z, (2, 1))[:127], jnp.array([-1]), l)
    assert o["sign"][0] == 0 and o["rooms"][0] == 0
    z[0, middle], z[0, int(np.flatnonzero(l[0] == 1)[0])] = 0., 60.       # tastes the rich place in the first room only
    _, o = m.dwell(np.tile(x, 2)[:127], np.tile(y, (2, 1))[:127], np.tile(z, (2, 1))[:127], jnp.array([-1]), l)
    assert o["sign"][0] == 0 and o["rooms"][0] == 1 and o["odd"] == 0


def test_switch():
    (pend, o), lean, role, key = HOME[1], jnp.array([1, -1, 0]), jnp.array([0, 1, 2]), jax.random.key(9)
    assert all(bool(v) for v in m.wired(pend, o["ready"], lean, role, key).values())
    _, out = m.ahead(pend, jnp.bool_(False), lean, role, key)
    assert all(np.array_equal(v[0], v[1]) for v in out.values())          # no opportunity: both branches are one path


# ---- 21C ----

def test_without_the_new_way_it_is_the_old_individual():
    x, y, z, l = draws(3, 6)
    (life, _), o = spend("plain")
    old, s = fs.birth(), np.array([1, -1, -1, 1, 1, -1])

    def step(life, a):
        x, y, z, t = a
        sign = jnp.where(t % 64 == 0, 1, jnp.asarray(s)[t//64])
        after, _, seen = d.room(life, (x, y, z, (1.125+.125*sign*jnp.asarray(l)[t//64]).astype(jnp.float32)))
        return after, (seen["gate"], seen["side"])
    old, (gate, side) = jax.lax.scan(step, old, (x, y, z, jnp.arange(384)))
    assert np.array_equal(gate, o["gate"]) and np.array_equal(side, o["side"])
    assert np.array_equal(old.weights, life.weights[:6]) and not life.weights[6:].any()


def mind(past, sham=(0, 0, 0, 0), today=0, tally=0, tokens=(0, 0)):
    return dict(m.memory(), past=jnp.array(past), sham=jnp.array(sham), today=jnp.int32(today), tally=jnp.int32(tally),
                tokens=jnp.array(tokens), belief=jnp.asarray(aw.CHAINS[2][0], jnp.float32))


def test_what_each_source_says():
    lean, plus = jnp.array([1, 0, -1]), jnp.asarray(aw.CHAINS[1][0], jnp.float32)
    at = {k: i for i, k in enumerate(m.SOURCES)}

    def says(q, t=5, wait=1, looks=False, sign=1):
        x = np.asarray(m.signals(q, lean, plus, sign, wait, t, looks))
        assert np.array_equal(np.delete(x, at["taste"], 0)[:, 1], np.zeros(len(at)-1))
        return {k: int(x[i, 0]) for k, i in at.items() if k not in ("odds", "taste")}
    one = says(mind([1, 1, 1, -1], sham=[1, 1, -1, -1], tally=3, tokens=(2, -1)))
    assert one["latest"] == -1 and one["tally"] == 1 and one["one"] == -1 and one["two"] == one["other"] == 0
    assert one["tokens"] == 1 and one["sham_two"] == -1 and one["sham_one"] == 0 and one["today"] == 0 and one["truth"] == 1
    two = says(mind([1, 1, -1, -1], tokens=(2, -1)))
    assert two["two"] == -1 and two["one"] == 0 and two["tokens"] == -1
    assert not any(says(mind([1, 1, 1, -1], today=1), t=0, looks=True).values())                # nothing in the first room
    q = mind([1, 1, 1, -1], today=1)
    assert says(q, looks=False)["one"] == -1 and says(q, looks=False)["today"] == 0              # memory speaks all day
    assert says(q, looks=True)["one"] == 0 and says(q, looks=True)["today"] == 1                 # until today is tasted
    assert says(q, looks=True, wait=8)["one"] == -1 and says(q, looks=True, wait=8, t=8)["today"] == 1


def test_a_life_counts_the_same_tokens_as_the_rule_layer():
    (_, q), o = spend("tokens", periods=18)
    seen = o["today"].reshape(18, 64)[:, -1]
    assert np.array_equal(q["tokens"], aw.tokens(seen)[0]) and np.array_equal(q["past"], seen[-4:])


def test_the_world_label_reaches_only_the_calculators():
    s = np.array([1, 1, -1, -1, -1, 1, 1, 1, -1, 1])
    for name, same in (("own", True), ("tokens", True), ("today", True), ("odds", False)):
        a, b = (spend(name, periods=10, world=w, s=s)[1] for w in (0, 2))
        assert np.array_equal(a["gate"], b["gate"]) == same, name


def test_the_future_does_not_reach_back():
    s = np.array([1, 1, -1, -1, -1, 1, 1, 1])
    late = np.append(s[:6], [-1, -1])
    for name in ("own", "sham", "pair", "best", "own_today", "taste"):
        a, b = (spend(name, periods=8, s=v, other=s)[1] for v in (s, late))
        assert np.array_equal(a["gate"][:6*64+1], b["gate"][:6*64+1]), name


@mock.patch.object(m, "SPAN", 6)
def test_exchange_moves_three_weights_and_nothing_else():
    x, y, z, l = draws(8, 9)
    s = jnp.asarray(aw.history(*np.random.default_rng(1).random((2, 9))), jnp.int32)
    out, alive, w = jax.device_get(m.exchange(x, y, z, s, s[:, ::-1], l, np.array([[0, 1, 2], [2, 0, 0]])))
    assert alive.all() and w.shape == (3, 3) and out["ok"].all() and (w[0] != w[2]).any()
    straight = [m.ledger(*m.spend(m.newborn(k), x, y, z, s[k], s[k, ::-1], l, k, m.mask("own"), 1)) for k in range(3)]
    for k in range(3):                                       # arm 0 is simply the life that goes on
        assert np.array_equal(out["food"][0, k], straight[k]["food"][6:]) and np.array_equal(out["weights"][0, k], straight[k]["weights"])


def test_reference_follows_a_life_and_notices_a_forged_choice():
    use, periods = np.stack([m.mask("own_today")]*2), 6
    x, y, z, l = draws(3, periods)
    s = np.array([[1, -1, -1, 1, 1, -1]]*2)
    _, o = spend("own_today", wait=8, full=True)
    two = lambda v: np.stack([v, v])
    args = (dict(marks=two(x), labels=two(y), noise=two(z)), s, np.roll(s, 1, 1), two(l), np.zeros(2, int), use, np.full(2, 8))
    r = ref.lifetimes(*args, two(o["gate"]), two(o["side"]), two(o["state"][15::16]))
    assert r["worst"] < 1e-4 and np.array_equal(r["food"][0]*8, o["food"].reshape(6, 64).astype(int).sum(1))
    gate = two(o["gate"]).copy()
    gate[1, 100] = (gate[1, 100]+1) % 3
    try:
        ref.lifetimes(*args, gate, two(o["side"]), two(o["state"][15::16]))
    except AssertionError:
        return
    raise RuntimeError("a forged choice went unnoticed")


# ---- scores ----

def test_the_better_of_two_noisy_means_collects_noise():
    """Why 21-5 needs a fair opponent: no difference anywhere, and the planned bound still wins."""
    y = np.random.default_rng(0).normal(size=(4000, 3, 4, 2))
    y[:, 1:] = y[:, :1]
    act = np.random.default_rng(1).integers(0, 2, (4000, 3, 4))
    x, _, fair = st.lab(np.ones((4000, 3, 4), int), act, y, np.ones((4000, 3, 4), bool), np.array([1, -1, 1, -1])[None], 0*y)
    assert x[:, 4].mean() < -.3 and abs(fair.mean()) < 4*fair.std()/np.sqrt(4000)


def test_choices_and_expected_food():
    assert st.choose(np.array([1, -1, 0, 1]), np.array([1, 1, 1, 0]), np.array([0, 1, 1, 0])).tolist() == [1, 0, 1, 0]
    food = np.array([[[10., 20.], [30., 40.]]])              # on: 10 if +, 20 if -; off: 30, 40
    assert np.allclose(st.expected(food, np.array([.25])), [[37.5, 17.5]])


def test_lab_by_hand():
    guess = np.zeros((2, 3, 4), int)
    guess[0] = [[1, -1, -1, 1], [-1, 1, -1, 1], [-1, 1, 1, -1]]            # unit 0: everyone takes the right stance
    y = np.zeros((2, 3, 4, 2))
    y[0, 0, :2], y[0, 1, :2] = [0, 1], [0, -1]                             # passing pays in A and costs in B
    act = np.zeros((2, 3, 4), int)
    act[0, 0, :2] = 1
    usable = np.zeros((2, 3, 4), bool)
    usable[0] = True
    ahead = np.zeros_like(y)
    ahead[:, 0, :, 1], ahead[:, 1, :, 1] = -3., 2.                         # beforehand, blocking looks better for both
    a, b, c = st.lab(guess, act, y, usable, np.array([1, -1, 1, -1])[None], ahead)
    assert c.tolist() == [.5, 0]
    assert st.lab(guess, act, y, usable, np.array([1, -1, 1, -1])[None], -ahead)[2].tolist() == [.5, 0]
    assert a[0].tolist() == [1, 1, 1, 1, .5] and a[1].tolist() == [.5, .5, .5, .5, 0]
    assert b[0].tolist() == [1, 1] and b[1].tolist() == [.5, .5]


def test_learned_stances_point_the_right_way_and_equivalence_needs_the_whole_interval():
    w = np.tile(np.array([[-1., 1.], [1., 1.], [1., -1.]]), (400, 1, 1))
    flat = {k: np.zeros((400, 3)) for k in ("own", "latest", "sham", "odds", "best", "today", "own_today", "own_today_32", "today_32")}
    noise = np.random.default_rng(0).normal(size=(400, 3))
    flat["own_today"] = 100*noise
    x = st.learned(w, flat, np.zeros(400))
    assert (x[:, :6] == 1).all()
    assert st.table_c(x)[10]["verdict"] == "support"
    flat["own_today"] = 500*noise                             # too wide to say that nothing matters
    assert st.table_c(st.learned(w, flat, np.zeros(400)))[10]["verdict"] == "hold"
    flat["own_today"] = 100*noise+90
    assert st.table_c(st.learned(w, flat, np.zeros(400)))[10]["verdict"] == "reject"


Anomaly = type("Anomaly", (unittest.TestCase,), {k: staticmethod(f) for k, f in list(globals().items()) if k.startswith("test_")})


if __name__ == "__main__":
    unittest.main()
