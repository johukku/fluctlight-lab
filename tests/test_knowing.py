import itertools
from pathlib import Path
import sys
import unittest

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import exp24 as e                                                                    # noqa: E402
from fluctlight import knowing_reference as ref, knowing_second, knowing_stats as st # noqa: E402
from fluctlight.models import knowing as m                                           # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")
SEEDS = 700_970_000+np.arange(6)
TAPE = e.draw(SEEDS)


def live(ways, z=TAPE):
    """Every choice of every life, by name."""
    names = list(ways)
    r, _, full = e.go(z, m.stack(list(ways.values())), [(names[0], names[0], m.T)], names, True)
    return {n: {k: v[:, i] for k, v in {**r, **full}.items() if k != "same"} for i, n in enumerate(names)}


def slow(way, z=TAPE, force=None):
    n = len(z["place"])
    return ref.lives(z, {k: np.full(n, way[k], int if k in m.WHOLE else float) for k in m.WAY}, force)


def change(**k):
    return {**{name: v.copy() for name, v in TAPE.items()}, **k}


def pairs_of(mean):
    """All outcomes of two independent examples with this mean, and their chances."""
    up = (1+mean)/2
    return [(v, x, (up if v > 0 else 1-up)*(up if x > 0 else 1-up)) for v, x in itertools.product((1, -1), repeat=2)]


class FormulaTest(unittest.TestCase):
    """What the plan derives, against sums over every outcome."""

    def test_one_lesson(self):
        for mean in (.8, -.8, 0.):
            for theta in np.linspace(-1, 1, 9):
                e0, var = (theta-mean)**2, 1-mean**2
                after = sum(p*(theta+.25*(x-theta)-mean)**2 for _, x, p in pairs_of(mean))
                point = sum(p*float(m.better(v, theta, theta+.25*(x-theta))) for v, x, p in pairs_of(mean))
                same = sum(p*float(m.better(x, theta, theta+.25*(x-theta))) for _, x, p in pairs_of(mean))
                self.assertAlmostEqual(after, 9/16*e0+var/16, 6)
                self.assertAlmostEqual(point, (7*e0-var)/48, 6)
                self.assertAlmostEqual(same, 7/48*(e0+var), 6)                       # tested on the example it was trained on: surprise
                self.assertGreater(same, 0)

    def test_after_n_lessons(self):
        for mean, first in ((.8, m.LESSON), (0., m.COIN_LESSON)):
            up, worlds = (1+mean)/2, {0.: 1.}
            for n in range(6):
                point = sum(q*(7*(t-mean)**2-(1-mean**2))/48 for t, q in worlds.items())
                self.assertAlmostEqual(point, first*(9/16)**n, 9)
                after = {}
                for t, q in worlds.items():
                    for x, p in ((1, up), (-1, 1-up)):
                        after[t+.25*(x-t)] = after.get(t+.25*(x-t), 0)+q*p
                worlds = after
        self.assertAlmostEqual(m.LESSON, .0858333, 6)

    def test_lessons_before_birth_at_once(self):
        x = np.random.default_rng(0).integers(0, 2, (4, m.DRILL))*2.-1
        theta = np.full(4, .3)
        for i in range(m.DRILL):
            theta = theta+.25*(x[:, i]-theta)
        np.testing.assert_allclose(m.KEPT*.3+x@m.SHARE, theta, atol=1e-6)

    def test_a_rule_that_keeps_turning(self):
        """Long-run error and point when the rule has turned round with chance q since the mark was last seen."""
        def settled(q, mean=.8):
            r = 1-2*q
            u = .25*mean**2*r/(1-.75*r)
            return (.375*u+.0625)/.4375-2*u+mean**2
        rng = np.random.default_rng(1)
        for q in (.05, .25, .4):
            theta, s, n = np.zeros(200_000), np.ones(200_000), 0
            for i in range(60):
                s = np.where(rng.random(len(s)) < q, -s, s)
                error = ((theta-.8*s)**2).mean()
                theta = theta+.25*(s*np.where(rng.random(len(s)) < .1, -1, 1)-theta)
            self.assertAlmostEqual(error, settled(q), 2)
        low, high = 0., .5
        for _ in range(60):
            mid = (low+high)/2
            low, high = (mid, high) if settled(mid) < .64 else (low, mid)
        self.assertAlmostEqual(low, .2537, 4)
        self.assertAlmostEqual((7*settled(low)-.36)/48, m.LESSON, 6)

    def test_borrowed_error_is_what_the_count_gives(self):
        """Along a schedule drawn without looking at them, forecasts are as wrong as the number of lessons says."""
        rng, n = np.random.default_rng(2), 400_000
        theta, expected = np.zeros(n), .64
        for _ in range(4):
            theta = theta+.25*(np.where(rng.random(n) < .1, -1, 1)-theta)
            expected = 9/16*expected+.36/16
            self.assertAlmostEqual(((theta-.8)**2).mean(), expected, 2)


class LifeTest(unittest.TestCase):
    def test_reference_agrees_choice_by_choice_even_after_death(self):
        ways = {"poor": m.way(known=m.LEFT, fee=.25), "poorer": m.way(known=m.RIGHT, fee=.5, beta=2.), "table": m.way(known=m.LEFT, points=m.TABLE, alpha=.01, world=m.RENEW),
                "one": m.way(known=m.RIGHT, points=m.SINGLE, extra=m.NOW), "changing": m.way(world=m.CHANGING, beta=2.), "turning": m.way(world=m.TURNING, q=.1, points=m.RANDOM)}
        got, dead = live(ways), 0
        for name, way in ways.items():
            q = slow(way)
            np.testing.assert_array_equal(q["g"], got[name]["g"], name)
            np.testing.assert_allclose(q["p"], got[name]["p"], atol=1e-4)
            np.testing.assert_allclose(q["wrong"], got[name]["wrong"], atol=1e-5)
            np.testing.assert_allclose(q["w"], got[name]["w"], atol=1e-3)
            np.testing.assert_array_equal(q["alive"], got[name]["alive"])
            np.testing.assert_array_equal(q["body"]+q["reserve"], got[name]["stock"])
            dead += (~q["alive"]).sum()
            for i in np.flatnonzero(~q["alive"]):
                np.testing.assert_array_equal(np.diff(got[name]["p"][i, -5:], axis=0), 0)
        self.assertGreater(dead, 0)

    def test_an_implementation_written_from_the_plan_alone(self):
        ways = {"": m.way(known=m.RIGHT, extra=m.NOW, world=m.FLIP, alpha=.01), "table": m.way(known=m.LEFT, points=m.PLAIN, past=m.COIN, world=m.RENEW), "one": m.way(known=m.LEFT, points=m.SINGLE),
                "changing": m.way(world=m.CHANGING, beta=2., points=m.RANDOM), "turning": m.way(world=m.TURNING, q=1/16, swap=1), "fee": m.way(known=m.LEFT, past=m.REVERSED, fee=.25, reset=1, still=1)}
        words = {"": dict(known="right", extra="now", world="flip", alpha=.01), "table": dict(points="plain", past="coin", world="renew"), "one": dict(points="single"),
                 "changing": dict(known="none", world="changing", beta=2., points="random"), "turning": dict(known="none", world="turning", q=1/16, swap=True),
                 "fee": dict(past="reversed", fee=.25, reset=True, still=True)}
        got = live(ways)
        for u in range(3):
            tape = {("xy" if k == "follows" else k): v[u] for k, v in TAPE.items()}
            for name, how in words.items():
                q, r = knowing_second.life(tape, how), {k: v[u] for k, v in got[name].items()}
                np.testing.assert_array_equal(q["chosen"], r["g"], name)
                for a, b in ((q["p"], r["p"]), (q["C"], r["point"]), (q["w"], r["w"]), (q["e"][0], r["wrong"][:, 0]), (q["body"]+q["reserve"], r["stock"])):
                    np.testing.assert_allclose(a, b, atol=1e-4)
                if name != "one":
                    np.testing.assert_allclose(np.moveaxis(q["e"], 0, 1), r["wrong"], atol=1e-5)

    def test_the_same_meal_and_the_named_fee(self):
        got = live({"on": m.way(known=m.LEFT), "off": m.way(known=m.LEFT, beta=0.)})
        for r in got.values():
            np.testing.assert_array_equal(r["stock"], 8-(r["g"] < 3).sum(1)/32)
            self.assertTrue(r["alive"].all())

    def test_nothing_shows_before_it_is_looked_at(self):
        """Other rules, other examples, another future: the chances stay the same, bit for bit, until the first paid look at a changed thing."""
        ways = {"L": m.way(known=m.LEFT), "new": m.way(known=m.LEFT, world=m.NEW), "off": m.way(known=m.LEFT, beta=0.), "table": m.way(known=m.LEFT, points=m.TABLE)}
        a, b = live(ways), live(ways, change(rule=-TAPE["rule"], follows=-TAPE["follows"]))
        for name in ways:
            seen = a[name]["g"] < 3
            first = np.where(seen.any(1), seen.argmax(1), m.T)
            for i, t in enumerate(first):
                np.testing.assert_array_equal(a[name]["p"][i, :t+1], b[name]["p"][i, :t+1])
        for name in ("off", "table"):                                               # without points, or with points that only count, never
            np.testing.assert_array_equal(a[name]["p"], b[name]["p"])
        later = change(rule=np.concatenate([TAPE["rule"][:, :, :2], -TAPE["rule"][:, :, 2:]], 2))
        c = live(ways, later)
        for i in range(len(SEEDS)):                                                 # the rules of marks that come later
            back = np.flatnonzero(a["new"]["g"][i, m.NEW_AT:] == m.L)
            stop = m.NEW_AT+(back[0] if len(back) else m.T)
            np.testing.assert_array_equal(a["new"]["p"][i, :stop+1], c["new"]["p"][i, :stop+1])

    def test_the_direction_of_a_mark_does_not_matter(self):
        ways = {"L": m.way(known=m.LEFT), "turning": m.way(world=m.TURNING, q=.1)}
        a, b = live(ways), live(ways, change(facing=-TAPE["facing"]))
        for name in ways:
            np.testing.assert_array_equal(a[name]["g"], b[name]["g"])

    def test_places_are_only_places(self):
        """Move everything, with the draws that belong to the positions: the same life in other places."""
        way, turn = {"L": m.way(known=m.LEFT)}, np.array([1, 2, 0])
        noise = TAPE["noise"].copy()
        noise[:, :, turn] = TAPE["noise"][:, :, :3]
        a, b = live(way), live(way, change(place=turn[TAPE["place"]].astype(np.int32), noise=noise))
        np.testing.assert_array_equal(a["L"]["g"], b["L"]["g"])
        np.testing.assert_array_equal(a["L"]["p"], b["L"]["p"])

    def test_the_kept_example_never_trains(self):
        follows = TAPE["follows"].copy()
        follows[..., 0] *= -1
        way = {"off": m.way(known=m.LEFT, beta=0.), "on": m.way(known=m.LEFT)}
        a, b = live(way), live(way, change(follows=follows))
        np.testing.assert_array_equal(a["off"]["wrong"], b["off"]["wrong"])
        self.assertTrue((a["off"]["point"] != b["off"]["point"]).any())
        self.assertTrue((a["on"]["g"] != b["on"]["g"]).any())

    def test_testing_on_the_example_it_was_trained_on(self):
        """Then every look pays, coin tosses too; with a kept example the coin pays nothing on average."""
        got = live({"surprise": m.way(known=m.LEFT, points=m.SURPRISE), "own": m.way(known=m.LEFT)})
        at_coin = {n: r["point"][r["g"] == m.N] for n, r in got.items()}
        self.assertTrue((at_coin["surprise"] > 0).all())
        self.assertGreater(at_coin["surprise"].mean(), .1)
        self.assertLess(abs(at_coin["own"].mean()), .03)
        self.assertTrue((at_coin["own"] < 0).any())

    def test_exchanging_the_examples(self):
        way = m.way(known=m.LEFT, extra=m.NOW)
        a, b = live({"swap": dict(way, swap=1)})["swap"], live({"own": way}, change(follows=TAPE["follows"][..., ::-1], facing=TAPE["facing"][..., ::-1]))["own"]
        np.testing.assert_array_equal(a["p"], b["p"])

    def test_worlds_change_when_they_should(self):
        z = {k: v[0] for k, v in TAPE.items()}
        z["moves"] = np.array([1, 0, 1], np.int32)
        z["turn"] = np.where(np.isin(np.arange(m.T), (3, 7)), 0., 1.).astype(np.float32)
        at = lambda **k: tuple(np.asarray(v) for v in m.schedule({n: np.asarray(v) for n, v in m.way(**k).items()}, z))
        topic, turned = at(known=m.RIGHT, world=m.NEW)
        self.assertEqual((topic[127].tolist(), topic[128].tolist(), set(turned.ravel())), ([0, 0], [0, 2], {1}))
        topic, _ = at(known=m.LEFT, world=m.RENEW)
        self.assertEqual([topic[t].tolist() for t in (47, 48, 79, 80, 112, 144, 176, 191)], [[0, 0], [0, 4], [0, 4], [0, 5], [0, 6], [0, 7], [0, 8], [0, 8]])
        topic, turned = at(known=m.LEFT, world=m.FLIP)
        self.assertEqual((turned[127].tolist(), turned[128].tolist(), topic.max()), ([1, 1], [-1, 1], 0))
        topic, _ = at(world=m.CHANGING)
        self.assertEqual([topic[t].tolist() for t in (47, 48, 95, 96, 143, 144)], [[0, 0], [0, 1], [0, 1], [2, 1], [2, 1], [2, 3]])
        topic, turned = at(world=m.TURNING, q=1/16)
        self.assertEqual([turned[t].tolist() for t in (2, 3, 6, 7, 191)], [[1, 1], [1, -1], [1, -1], [1, 1], [1, 1]])

    def test_lessons_after_eight_choices(self):
        names = {"own": m.way(known=m.LEFT), "now": m.way(known=m.LEFT, extra=m.NOW), "other": m.way(known=m.LEFT, extra=m.ELSEWHERE)}
        got = live(names)
        for n in ("now", "other"):
            np.testing.assert_array_equal(got[n]["p"][:, :9], got["own"]["p"][:, :9])    # the first choice after the lessons is untouched
        np.testing.assert_array_equal(got["other"]["taught"], got["own"]["taught"])      # elsewhere: nothing changes here
        self.assertTrue((got["now"]["taught"][:, 1] < got["own"]["taught"][:, 1]).all())
        np.testing.assert_array_equal(got["now"]["taught"][:, 0], got["own"]["taught"][:, 0])


class CheckTest(unittest.TestCase):
    """The checks of a run must be able to fail."""

    @classmethod
    def setUpClass(cls):
        cls.ways = {**e.sided("own"), **e.sided("own new", world=m.NEW), **e.sided("off", beta=0.)}
        cls.names = list(cls.ways)
        cls.couples = e.pairs("plain", cls.names)
        cls.r = e.go(TAPE, m.stack(list(cls.ways.values())), cls.couples, cls.names)[0]

    def look(self, **broken):
        e.inspect({**self.r, **broken}, list(self.ways.values()), self.couples, self.names)

    def test_a_run_passes(self):
        self.look()
        e.check(TAPE, self.r, list(self.ways.values()), {})

    def test_what_must_stop_a_run(self):
        self.assertEqual({c[2] for c in self.couples}, {e.FIRST, e.NEVER, m.NEW_AT})
        for j, (a, _, until) in enumerate(self.couples):                            # one choice too early
            g = self.r["g"][0, self.names.index(a)]
            need = np.argmax(g < m.N)+1 if until == e.FIRST else until
            early = self.r["same"].copy()
            early[0, j] = need-1
            with self.assertRaisesRegex(ValueError, "too early"):
                self.look(same=early)
        for key, change, reason in (("alive", lambda v: ~v, "died"), ("ok", lambda v: ~v, "invalid"), ("stock", lambda v: v+1/64, "balance")):
            with self.assertRaisesRegex(ValueError, reason):
                self.look(**{key: change(self.r[key])})

    def test_the_reference_notices(self):
        g = self.r["g"].copy()
        g[0, 0, 100] = (g[0, 0, 100]+1) % 4
        with self.assertRaisesRegex(ValueError, "with a lead"):
            e.check(TAPE, {**self.r, "g": g}, list(self.ways.values()), {})
        for key in ("p", "wrong", "taught", "w", "points", "stock"):
            v = self.r[key].copy()
            v[0, 0] += .01
            with self.assertRaisesRegex(ValueError, "disagrees"):
                e.check(TAPE, {**self.r, key: v}, list(self.ways.values()), {})


class LearnerTest(unittest.TestCase):
    """Those who only share the moments of paying."""

    def test_they_are_the_forced_lives(self):
        got = live({"a": m.way(known=m.LEFT, extra=m.NOW), "b": m.way(known=m.LEFT, extra=m.NOW, system=1)})
        g = got["a"]["g"].astype(int)
        paid = g < 3
        for learner, way, places in ((m.BORROWED, m.way(known=m.LEFT, extra=m.NOW, system=1), g), (m.MIRROR, m.way(known=m.LEFT, extra=m.NOW), np.array([1, 0, 2, 3])[g]),
                                     (m.ANYWHERE, m.way(known=m.LEFT, extra=m.NOW), np.where(paid, TAPE["three"], 3)), (m.NOT_NOISE, m.way(known=m.LEFT, extra=m.NOW), np.where(paid, TAPE["two"], 3))):
            np.testing.assert_allclose(slow(way, force=places)["wrong"][:, :, 0], got["a"]["wrong"][:, :, learner], atol=1e-6)
        each = got["a"]["wrong"].mean((0, 1, 3))
        self.assertTrue((each[m.BEST] < each[:m.BEST]).all())

    def test_the_same_samples_or_no_points_leave_nothing_to_borrow(self):
        same = {k: v.copy() for k, v in TAPE.items()}
        for k in ("facing", "follows", "early", "coin", "extra"):
            same[k][:, 1] = same[k][:, 0]
        ways = {**e.sided("own"), **e.sided("own, b", system=1)}
        for z, w in ((same, ways), (TAPE, {n: dict(v, beta=0.) for n, v in ways.items()}), (TAPE, {n: dict(v, points=m.TABLE) for n, v in ways.items()})):
            r = live(w, z)
            h8 = sum(r[f"{a}|{s}"]["wrong"][:, :, 1]-r[f"{a}|{s}"]["wrong"][:, :, 0] for a in ("own", "own, b") for s in e.SIDES)
            np.testing.assert_allclose(h8, 0, atol=1e-6)

    def test_counts_cannot_tell_a_coin_from_a_rule(self):
        got = live({n: w for n, w in e.known_ways().items()})
        for t in (" table", " plain"):
            for w in ("", " flip"):
                np.testing.assert_array_equal(got[f"coin{t}{w}|L"]["p"], got[f"coin{t}{w}|R"]["p"])
                np.testing.assert_array_equal(got[f"coin{t}|L"]["p"], got[f"coin{t}{w}|L"]["p"])
        self.assertTrue((got["coin|L"]["g"] != got["coin|R"]["g"]).any())


class ScoreTest(unittest.TestCase):
    def test_a_verdict_needs_both_intervals_and_some_spread(self):
        rng, n = np.random.default_rng(3), 400
        x = np.stack([np.full(n, .05)+.01*rng.normal(size=n), np.full(n, .05), .01+.05*rng.normal(size=n), .02*rng.normal(size=n)-.02,
                      np.zeros(n)]+[np.full(n, .5)+rng.normal(size=n)]*3, 1)
        out = st.table("main", x, st.redraw(x, 1000))
        self.assertEqual([r["verdict"] for r in out[:5]], ["support", "hold", "hold", "reject", "hold"])
        self.assertEqual(out[3]["sign"], "below zero")
        self.assertEqual(st.judge(-.004, .003, (-.005, .005)), "support")
        self.assertEqual(st.judge(-.006, .003, (-.005, .005)), "hold")
        self.assertEqual(st.judge(.006, .009, (-.005, .005)), "reject")

    def test_drawing_units_again(self):
        x = np.random.default_rng(4).normal(size=(300, 2))
        means = st.redraw(x, 4000)
        self.assertEqual(means.shape, (4000, 2))
        np.testing.assert_allclose(means.mean(0), x.mean(0), atol=.01)
        np.testing.assert_allclose(means.std(0), x.std(0)/300**.5, rtol=.08)

    def test_sizes(self):
        rows = {"main": [dict(name="a", need=1.), dict(name="b", need=9000.)]}
        self.assertEqual(st.units("plain", rows)["units"], 9216)
        self.assertEqual(st.units("plain", {"main": [dict(name="a", need=1.)]})["units"], 8192)
        self.assertEqual(st.units("fade", {"fade": [dict(name="a", need=1e6)]}), dict(need={"a": 1e6}, units=16384, capped=True))

    def test_every_life_that_is_scored_exists_and_is_saved(self):
        rng, n = np.random.default_rng(5), 3
        sizes = dict(p=(6, 3), last=(3,), looks=(6, 3), wrong=(6, 4, 2), at=(6, 7, 2), taught=(2,))
        for part, ways in e.WAYS.items():
            names = list(ways())
            self.assertEqual(len(names), len(set(names)))
            held = {k: [v for v in names if k not in e.HELD.get(part, {}) or e.HEAD(v) in e.HELD[part][k]] for k in sizes}
            k = {key: rng.integers(0, 9000, (n, len(held[key]), *s)).astype(np.uint16) for key, s in sizes.items()}
            k.update(e.LABELS, **{"names_"+key: held[key] for key in sizes})
            full, saved = st.COLUMNS[part](st.Kept(k)), st.COLUMNS[part](st.Kept(e.pack(part, k, np.arange(n))))
            for t in full:
                self.assertEqual(full[t].shape, (n, len(st.ROWS[t])))
                np.testing.assert_allclose(full[t], saved[t], atol=1.1/st.GRAIN if part == "strength" else 0)
        self.assertEqual((st.WINDOWS, st.SPANS, st.MARKS), (tuple(m.WINDOWS), tuple(m.SPANS), m.MARKS))

    def test_seeds_are_new(self):
        self.assertEqual(len(e.seed_check()["ranges"]), 15)


if __name__ == "__main__":
    unittest.main()
