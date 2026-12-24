import unittest

import jax
import numpy as np

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import exp22 as e22   # noqa: E402
import exp23 as e     # noqa: E402
from fluctlight import checking_stats as old, habit_reference as ref, habit_stats as st   # noqa: E402
from fluctlight.models import checking as m, habit as h   # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")
SEEDS = 700_990_000+np.arange(4)
ROOT = Path(__file__).resolve().parents[1]


def runs(ways, seeds=SEEDS, change=None, full=True):
    z, cues, signs = e.draw(seeds)
    z = {k: z[k] for k in (*e.DRAWS, "leans")}
    if change:
        z, cues, signs = change(z, cues.copy(), signs)
    r = jax.device_get(e.run({k: z[k] for k in e.DRAWS}, cues, signs, z["leans"], h.stack(list(ways.values())), full, ()))
    return z, cues, signs, r, {k: i for i, k in enumerate(ways)}


class TurningTest(unittest.TestCase):
    P = np.arange(5)/4

    def test_inside(self):
        r = st.turning([4, 2, 1, -1, -3], self.P)
        self.assertEqual(r["status"], "inside")
        self.assertAlmostEqual(r["price"], .625)

    def test_an_exact_zero_between_both_signs(self):
        self.assertEqual(st.turning([4, 2, 0, -1, -3], self.P), dict(status="inside", price=.5))

    def test_everything_else_is_left_open(self):
        for want, y in dict(none=[5, 4, 3, 2, 1], edge=[4, 3, 2, 1, 0], flat=[2, 1, 0, 0, -1], several=[2, -1, 1, -1, -2], rising=[-2, -1, 1, 2, 3],
                            missing=[2, 1, np.nan, -1, -2], touch=[2, 1, 0, 1, 2]).items():
            r = st.turning(y, self.P)
            self.assertEqual((r["status"], r["price"]), (want, None), y)
        self.assertEqual(st.turning([0, 1, 1, -1, -2], self.P)["status"], "edge")
        self.assertEqual(st.turning([-1, -2, -1, -2, -3], self.P)["status"], "none")

    def test_prices_must_rise(self):
        with self.assertRaises(Exception):
            st.turning([1, 0, -1], [0, 1, 1])

    def test_share_needs_a_clear_sign_on_both_sides(self):
        rng = np.random.default_rng(0)
        line = 1-2*self.P
        small, big = (line+s*rng.normal(size=(200, 1))+s*rng.normal(size=(200, 5)) for s in (.01, 30.))
        value = .5+.01*rng.normal(size=200)
        good = st.share(small, value, self.P, 12, (.4, 1.6))
        self.assertEqual((good["status"], good["verdict"], good["between"]), ("inside", "support", [.25, .75]))
        self.assertEqual(st.share(small, value, self.P, 12, (2., 3.))["verdict"], "reject")
        self.assertEqual(st.share(small, value, self.P, 12, (.9, 1.1))["verdict"], "hold")
        self.assertEqual(st.share(big, value, self.P, 12, (.4, 1.6))["verdict"], "hold")
        self.assertEqual(st.share(small, value-.5, self.P, 12, (.4, 1.6))["verdict"], "hold")       # no clear value to divide by
        self.assertEqual(st.share(small+3, value, self.P, 12, (.4, 1.6))["verdict"], "hold")        # no turn in the range

    def test_the_nine_old_prices(self):
        """What the review found: with the old range only the usual rule has a turn; the published 1.270 was a line drawn on."""
        with np.load(ROOT/"docs/results/when-to-check/extend/confirm/units.npz") as f:
            ok, felt, gain = f["copied_alive"].all((1, 2)), f["copied_felt"].astype(float), f["copied_gain"].astype(float)
        self.assertEqual(int(ok.sum()), 3768)
        prices = np.arange(9)/16
        trace, reflect = (st.share(felt[ok][:, :, k].mean(1), gain[ok][:, :, k, 0].mean(1), prices, 20, lim) for k, lim in ((0, (.1, .2)), (1, (.7, 1.3))))
        self.assertEqual((trace["status"], reflect["status"], reflect["verdict"]), ("inside", "none", "hold"))
        self.assertAlmostEqual(trace["ratio"], .1496, 4)
        self.assertGreater(min(reflect["mean"]), .02)
        drawn_on = old.crossing(np.array(reflect["mean"]), prices)
        self.assertAlmostEqual(drawn_on/reflect["value"], 1.2698, 3)
        self.assertGreater(drawn_on, prices[-1])


class RegionTest(unittest.TestCase):
    def test_against_a_fine_grid(self):
        rng, p = np.random.default_rng(1), np.linspace(0, 1, 20001)
        for _ in range(300):
            u, n = rng.normal(size=(2, 3))
            inside = ((p[:, None]*u+(1-p[:, None])*n) > 0).all(1)
            r = st.above(u, n)
            if r is None:
                self.assertFalse(inside.any())
            elif r[1]-r[0] > 1e-3:
                self.assertAlmostEqual(p[inside].min(), r[0], 3)
                self.assertAlmostEqual(p[inside].max(), r[1], 3)

    def test_verdicts(self):
        rng = np.random.default_rng(2)
        make = lambda *c, s=.1: np.array(c)+s*rng.normal(size=(400, len(c)))
        self.assertEqual(st.region(make(1, 1), make(-1, -1), 4)["verdict"], "support")
        self.assertEqual(st.region(make(1, -1.5), make(-1.5, 1), 4)["verdict"], "reject")           # where one line is above 0 the other is below
        self.assertEqual(st.region(make(1, -1), make(-1, 1), 4)["verdict"], "hold")                 # both lines pass through 0 at the same share
        self.assertEqual(st.region(make(1, -1, s=9), make(-1, 1, s=9), 4)["verdict"], "hold")


class InsuranceTest(unittest.TestCase):
    def test_lesson_is_level_plus_spread(self):
        rng = np.random.default_rng(3)
        buy, skip = rng.uniform(2, 9, 500), rng.uniform(1, 10, 500)
        lack = lambda b: (1-b/10)**2
        both = np.stack([buy, skip], -1)
        level, spread = st.insurance(both.mean(0), (both**2).mean(0))
        self.assertAlmostEqual(level+spread, lack(skip).mean()-lack(buy).mean(), 12)


class LifeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ways = dict(F50=e.fixed(.5), T50=e.learner(.5, slow=False), R50=e.learner(.5), T90N=e.learner(.9, "N", False), R90=e.learner(.9), R90N=e.learner(.9, "N"), F90=e.fixed(.9), F100=e.fixed(1.),
                        F0=e.fixed(0.), stop=e.learner(.9, hold=1., later=0.), turn=e.learner(.9, later=0.), stay=e.learner(.9, later=1.), hungry=e.learner(.9, hungry=1.),
                        W=h.way(kind=e.CUE["N"], **e.W), A=h.way(kind=e.CUE["N"], **e.A), WU=h.way(**e.W), rich=e.fixed(.5, stock=40.), shock=e.fixed(.5, shock=1.), late=e.aged((.1, .9, .5)),
                        plain=e.learner(.9, "N", later=1.), reads=e.learner(.9, "N", later=1., read=1.1))
        cls.z, cls.cues, cls.signs, cls.r, cls.at = runs(cls.ways)

    def same(self, a, b, days=slice(None), keys=("food", "paid", "alive", "pay", "body", "reserve")):
        for k in keys:
            np.testing.assert_array_equal(self.r[k][:, :, self.at[a]][:, :, days], self.r[k][:, :, self.at[b]][:, :, days], (a, b, k))

    def test_reference_and_books(self):
        audit = {}
        e.check(dict(self.z), self.cues, self.signs, self.r, list(self.ways.values()), audit)
        e.inspect(self.r, list(self.ways.values()))
        self.assertEqual(audit["lives"], 4*3*len(self.ways))

    def test_the_old_lives(self):
        """With an even chance at birth and the same cue these are the lives of 22B."""
        z, signs = e22.draw(SEEDS, "extend")
        names = [("trace", 1), ("reflect", 1), ("always", 1), ("coin", 1), ("never", 1)]
        r = jax.device_get(e22.run_lives({k: z[k] for k in e.DRAWS}, signs, z["leans"], m.stack([e22.EXTEND[k] for k in names]), "extend", False))
        for j, k in enumerate(("T50", "R50", "F100", "F50", "F0")):
            np.testing.assert_array_equal(r["food"][:, :, j], self.r["food"][:, :, self.at[k]], k)
        # The two programs round differently, and that grows over 4096 rooms. The yardstick is measured, not chosen:
        # how far the same lives drift between 32 and 64 bits when nothing is taken over, without one choice changing.
        drift = e.loose(SEEDS, [self.ways[k] for k in ("T50", "R50", "F100", "F50", "F0")])
        self.assertEqual((drift["choices_that_differ"], drift["first_day"]), (0, None))
        gap = max(np.abs(r["end"]["w"][:, :, j]-self.r["end_w"][:, :, self.at[k]]).max() for j, k in enumerate(("T50", "R50", "F100", "F50", "F0")))
        self.assertLess(gap, drift["worst_state"])

    def test_chance_on_the_first_day(self):
        for k, q in dict(T90N=.9, R90=.9, R50=.5, W=.9999, A=.5).items():
            hope = self.r["hope"][:, :, self.at[k], 0]
            np.testing.assert_allclose(1/(1+np.exp(-hope)), q, atol=1e-6)

    def test_without_learning_a_weight_is_a_fixed_chance(self):
        q = .9
        ways = dict(fixed=e.fixed(q), held=h.way(born=h.weight(q), night_pay=1., tally=1.))          # a count that never counts holds the weight
        _, _, _, r, _ = runs(ways)
        np.testing.assert_array_equal(r["paid"][:, :, 0], r["paid"][:, :, 1])
        np.testing.assert_array_equal(r["food"][:, :, 0], r["food"][:, :, 1])

    def test_one_life_until_the_cue_changes(self):
        for k in ("turn", "stop", "hungry"):
            self.same("stay", k, slice(0, h.TURN))
        self.same("stay", "R90")
        self.assertTrue((self.r["food"][:, :, self.at["stay"]] != self.r["food"][:, :, self.at["turn"]]).any())

    def test_nothing_differs_before_the_first_new_cue_is_bought(self):
        a, b = self.at["stay"], self.at["turn"]
        for u in range(4):
            for w in range(3):
                bought = np.flatnonzero(self.r["paid"][u, w, a, h.TURN:])
                first = h.TURN+(bought[0] if len(bought) else h.DAYS-h.TURN)
                self.assertTrue(np.array_equal(self.r["food"][u, w, a, :first], self.r["food"][u, w, b, :first]))
                np.testing.assert_array_equal(self.r["hope"][u, w, a, :first+1], self.r["hope"][u, w, b, :first+1])

    def test_only_paying_is_stopped(self):
        pay, cue, at = self.r["pay"][:, :, self.at["stop"]], self.r["cue"][:, :, self.at["stop"]], h.TURN-1
        np.testing.assert_array_equal(pay[:, :, at:], np.broadcast_to(pay[:, :, at:at+1], pay[:, :, at:].shape))
        self.assertTrue((cue[:, :, at] != cue[:, :, -1]).any())

    def test_the_reading_is_one_weight_on_one_morning(self):
        self.same("plain", "reads", slice(0, h.TURN), ("food", "paid", "alive", "pay", "body", "reserve", "cue"))
        a, b = (self.r["state"][:, :, self.at[k], h.TURN] for k in ("plain", "reads"))
        idle = self.r["alive"][:, :, self.at["plain"], h.TURN] & ~self.r["paid"][:, :, self.at["plain"], h.TURN]
        self.assertTrue(idle.any())                                                                 # lives that did not buy on day 49 never use it that day
        np.testing.assert_array_equal(np.delete(a, m.CUE, -1)[idle], np.delete(b, m.CUE, -1)[idle])
        np.testing.assert_allclose(b[idle][:, m.CUE], 1.1, rtol=1e-6)
        self.assertTrue((self.r["food"][:, :, self.at["plain"], h.TURN:] != self.r["food"][:, :, self.at["reads"], h.TURN:]).any())

    def test_nothing_known_before_paying(self):
        """Other signs, cues and tomorrow's draws: the chance of paying on that morning is the same to the bit."""
        day = 60

        def change(z, cues, signs):
            signs, z = signs.copy(), {k: v.copy() for k, v in z.items()}
            cues[..., day:], signs[..., day:] = -cues[..., day:], -signs[..., day:]
            z["noise"][:, day*h.PER+1:] += 1
            return z, cues, signs
        _, _, _, r, _ = runs(self.ways, change=change)
        np.testing.assert_array_equal(r["hope"][..., :day+1], self.r["hope"][..., :day+1])
        np.testing.assert_array_equal(r["paid"][..., :day+1], self.r["paid"][..., :day+1])
        self.assertTrue((r["food"][..., day:] != self.r["food"][..., day:]).any())

    def test_one_miss_and_never_again(self):
        """W stops on the evening of the first bought cue that the own tongue contradicts."""
        j = self.at["W"]
        for u in range(4):
            for w in range(3):
                paid, lean = self.r["paid"][u, w, j], self.z["leans"][u]
                gate, side = self.r["all_gate"][u, w, j][:, 1:], self.r["all_side"][u, w, j][:, 1:]
                tasted = ((side >= 0) & (np.take_along_axis(lean, np.maximum(gate, 0).astype(int), 1) != 0)).any(1)
                wrong = np.flatnonzero(paid & tasted & self.r["alive"][u, w, j] & (self.cues[u, w, h.COIN] != self.signs[u, w]))
                if len(wrong):
                    self.assertFalse(paid[wrong[0]+1:].any())
                    self.assertGreaterEqual(paid[:wrong[0]+1].sum(), 1)
        self.assertGreater(self.r["paid"][:, :, self.at["WU"]].mean(), .9)                          # a true cue is never contradicted

    def test_gifts_and_the_dead(self):
        gift = self.r["gift"]
        self.assertFalse(np.delete(gift, [self.at["hungry"], self.at["shock"]], 2).any())
        self.assertFalse(np.delete(gift[:, :, self.at["shock"]], h.TURN, -1).any())
        np.testing.assert_array_equal(self.r["reserve"][:, :, self.at["rich"], 0]-self.r["reserve"][:, :, self.at["F50"], 0], 40.)
        dead = ~self.r["alive"]
        for k in ("body", "reserve"):
            self.assertFalse(self.r[k][dead].any())
        after = dead[..., :-1]
        self.assertFalse((self.r["pay"][..., 1:, :] != self.r["pay"][..., :-1, :])[after].any())

    def test_rates_by_age(self):
        paid, on = self.r["paid"][:, :, self.at["late"]], self.r["alive"][:, :, self.at["late"]]
        rate = [paid[..., a:b][on[..., a:b]].mean() for a, b in ((0, 48), (48, 96), (96, 256))]
        for got, want in zip(rate, (.1, .9, .5)):
            self.assertAlmostEqual(got, want, delta=.1)

    def test_a_broken_record_is_noticed(self):
        r = dict(self.r, state=self.r["state"].copy())
        r["state"][0, 0, 0, 5, 11] += .1
        with self.assertRaises(Exception):
            e.check(dict(self.z), self.cues, self.signs, r, list(self.ways.values()), {})
        r = dict(self.r, fee=self.r["fee"]*.5)
        with self.assertRaises(Exception):
            e.inspect(r, list(self.ways.values()))


class CueTest(unittest.TestCase):
    def test_kinds(self):
        _, cues, signs = e.draw(700_990_100+np.arange(200))
        same = lambda k: (cues[:, :, k] == signs).mean()
        turns = lambda v: (v[..., 1:] != v[..., :-1]).mean((0, -1))
        self.assertEqual(same(h.TRUE), 1)
        self.assertAlmostEqual(same(h.MOSTLY), .9, delta=.005)
        for k in (h.COIN, h.OTHER):
            self.assertAlmostEqual(same(k), .5, delta=.02)
        np.testing.assert_allclose(turns(cues[:, :, h.OTHER]), turns(signs), atol=.01)              # as regular as the truth
        np.testing.assert_allclose(turns(cues[:, :, h.COIN]), .5, atol=.01)

    def test_strongest_rules(self):
        self.assertEqual([k for k in e.CONSTANT], ["F0", "F10", "F50", "F90", "F100"])                # ties go to fewer planned checks
        planned = [48*a+48*b+160*c for a, b, c in e.AGED.values()]
        self.assertEqual(planned, sorted(planned))
        self.assertAlmostEqual(planned[list(e.AGED).index("90-50")], planned[list(e.AGED).index("50-90-50")])


class ScoreTest(unittest.TestCase):
    def test_last_common_day(self):
        q = np.arange(10.)[None]
        np.testing.assert_array_equal(e.at_day(q, np.array([4])), [3.])

    def test_columns_and_verdicts(self):
        self.assertEqual({k: len(v) for k, v in st.ITEMS.items()}, dict(main=9, poor=4, switch=7, sated=3, read=3, audit=12))
        self.assertEqual({k: len(v) for k, v in st.HALF.items()}, {k: len(v) for k, v in st.ITEMS.items()})
        rng = np.random.default_rng(4)
        x = [m_+.01*rng.normal(size=300) for m_ in (1, 1, 1, 1, 1, 1, 1, -1, 1)]
        self.assertEqual(st.judged("main", st.table("main", x)), {"1": "support", "2": "support", "3": "support", "4": "support", "5": "support", "6": "reject"})
        x[7] = 1+rng.normal(size=300)*100
        self.assertEqual(st.judged("main", st.table("main", x))["6"], "hold")

    def test_items_that_ask_for_no_difference(self):
        """All units equal gives no spread; then the share of units that could differ unseen is what counts."""
        for k, n, tail, want in ((0, 1000, .025, 1-.025**(1/1000)), (0, 50, .01, 1-.01**(1/50))):
            self.assertAlmostEqual(st.at_most(k, n, tail), want, 9)
        self.assertAlmostEqual(st.at_most(3, 200, .025), .0432, 4)                                  # tabulated Clopper-Pearson bound
        rng = np.random.default_rng(5)
        rows = lambda n: st.table("poor", [.1+rng.normal(size=n), np.zeros(n), np.r_[np.ones(3), np.zeros(n-3)], .1+rng.normal(size=n)])
        self.assertEqual([r["verdict"] for r in rows(16384)[1:3]], ["support"]*2)
        self.assertEqual([r["verdict"] for r in rows(300)[1:3]], ["hold"]*2)                        # too few units to exclude half a point

    def test_totals(self):
        v = st.Lives(dict(food=np.uint16([[[80, 40]]*3]), food48=np.uint16([[[8, 8]]*3]), fee=np.uint16([[[4, 0]]*3]), fee48=np.uint16([[[4, 0]]*3]), last=np.uint16([[[47, 48]]*3])), ["a", "b"])
        self.assertEqual((v.net("a")[0], v.net("a", True)[0], v.net("b")[0]), (9.75, 9., 5.))
        self.assertEqual((v.alive("a", 48)[0], v.alive("b", 48)[0]), (0, 1))


if __name__ == "__main__":
    unittest.main()
