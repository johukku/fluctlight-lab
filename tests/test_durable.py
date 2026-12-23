"""Experiment 20, 20B and 20C: worlds, decisions, branches, scores and saved records."""
import json
from pathlib import Path
import sys
import unittest

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import exp20 as e  # noqa: E402
from fluctlight import durable_reference as ref, durable_stats as st  # noqa: E402
from fluctlight.models import durable as m  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")
SEEDS = 700_800_000+np.arange(4)


def setUpModule():
    global Z, PEND, READY, SHARE
    Z = e.stack([e.begin(s, 63) for s in SEEDS])
    PEND, OWN, READY, *_ = e.openings(Z, {})
    SHARE = m.fading(m.STANDARD, 64, np)


def decide(i, record, other=None, lean=None, coin=1, own=None):
    record = np.float32(record)
    pend = jax.tree.map(lambda a: a[i], PEND)
    c, see = m.decide(own or m.own_side(pend), jnp.float32(Z["lean"][i] if lean is None else lean), record,
                      record if other is None else np.float32(other), jnp.float32(SHARE), jnp.int8(coin))
    return dict(zip(m.RULES, np.asarray(c).tolist())), see


class Worlds(unittest.TestCase):
    def test_hand_made_draws(self):
        u, hi, lo = np.ones(63), np.ones(16), np.ones(47)
        u[[4, 9]], hi[3], lo[20] = 0, 0, 0
        s, i, early, late = m.seasons(u, hi, lo, np)
        self.assertEqual([(s[:5] == 1).all(), (s[5:10] == -1).all(), (s[10:] == 1).all()], [True]*3)
        self.assertTrue((i[:5] == 1).all() and (i[5:] == -1).all())
        self.assertEqual([int((early == 1).sum()), int((late == 1).sum())], [4, 22])     # boundaries 4 and 22
        hi[3], lo[20] = 1, 1
        hi[15] = 0
        *_, early, late = m.seasons(u, hi, lo, np)
        self.assertEqual([int((early == 1).sum()), int((late == 1).sum())], [16, 63])
        u[0] = 0                                                                        # the shared first boundary
        self.assertTrue((m.seasons(u, hi, lo, np)[:, 1] == -1).all())

    def test_many_draws_are_paired_and_match_the_second_construction(self):
        r = np.random.default_rng(0)
        d = r.random((400, 63)), r.random((400, 16)), r.random((400, 47))
        a = m.seasons(*d, np)
        np.testing.assert_array_equal(a, ref.seasons(*d))
        np.testing.assert_array_equal(a, m.seasons(*(jnp.float32(x) for x in d)))
        self.assertTrue(e.paired(a))
        b = a.copy()
        b[0, 3, -1] *= -1
        self.assertFalse(e.paired(b))

    def test_expected_sums_of_the_plan(self):
        t = np.arange(64)
        once = lambda hazard: 2*np.concatenate([[1], np.cumprod(1-np.array(hazard))])-1
        want = (.8**t, 2*.9**t-1, once([.1]*16+[.001]*47), once([.1]+[.001]*47+[.1]*15))
        got = [float(m.fading(m.STANDARD, 64, np)@v) for v in want]
        np.testing.assert_allclose(got, [4.060, -30.967, -21.185, 25.298], atol=6e-4)
        for rate in e.RATES:
            np.testing.assert_allclose(m.fading(rate, 64, np), ref.fading(*rate, 64), atol=1e-12)

    def test_blocks_share_count_and_end(self):
        b = m.blocks(np.array([3, 4, 5]), np)
        np.testing.assert_array_equal(b, ref.blocks(np.array([3, 4, 5])))
        self.assertEqual(b[1].tolist(), [[1]*4+[-1]*8, [1]+[-1]*6+[1]*3+[-1]*2])
        self.assertEqual((b == 1).sum(-1).tolist(), [[3, 3], [4, 4], [5, 5]])


class Decisions(unittest.TestCase):
    def test_signs_and_controls(self):
        up, down = np.ones(64), -np.ones(64)
        for i in range(4):
            c, see = decide(i, up)
            short = int(see["delta"] > 0)
            self.assertEqual([c[k] for k in ("short", "long", "end", "count", "all_plus", "reverse", "crossed")],
                             [short]*5+[1-short]*2)
            c, _ = decide(i, down, up)
            self.assertEqual([c[k] for k in ("short", "long", "end", "count", "swapped", "crossed")],
                             [short, 1-short, 1-short, 1-short, short, short])
            self.assertEqual([c["on"], c["off"]], [1, 0])

    def test_shape_of_the_share_matters_only_near_zero(self):
        one = np.full(64, -1.)
        one[:32], one[32] = 1, .4
        self.assertLess(one.sum(), 2)
        r = np.r_[1., np.zeros(63)]
        r[40:42] = -.55                                    # count -0.1, weighted 1 - 1.1*0.714 > 0
        c, see = decide(0, r)
        self.assertLess(float(see["count"]), 0)
        self.assertGreater(float(see["long"]), 0)
        self.assertNotEqual(c["count"], c["long"])
        rng, inf, rho = np.random.default_rng(1), SHARE[-1], .72**2
        kappa = (1-inf)/(inf*(1-rho))
        self.assertAlmostEqual(kappa, .831, places=3)
        x = rng.uniform(-1, 1, (200_000, 64))*rng.uniform(0, 1, (200_000, 1))
        differ = np.sign(x@SHARE) != np.sign(x.sum(1))
        self.assertGreater(differ.sum(), 100)
        self.assertLess(np.abs(x.sum(1)[differ]).max(), kappa)

    def test_ties_use_the_shared_coin(self):
        for coin in (0, 1):
            c, _ = decide(0, np.r_[np.ones(32), -np.ones(32)], coin=coin)
            self.assertEqual([c["count"], c["cut"]], [coin, coin])
            c, see = decide(0, np.ones(64), lean=np.zeros(3), coin=coin)
            self.assertEqual([c[k] for k in ("short", "reverse", "long")], [coin]*3)

    def test_names_of_the_gates_do_not_matter(self):
        rng = np.random.default_rng(2)
        for i in range(4):
            p, own = np.array([2, 0, 1]), m.own_side(jax.tree.map(lambda a: a[i], PEND))
            move = np.r_[p, p+3]
            other = own._replace(weights=own.weights[move], trace=own.trace[move])
            record = rng.choice([-1., 1.], 64)
            self.assertEqual(decide(i, record)[0], decide(i, record, lean=Z["lean"][i][p], own=other)[0])

    def test_reference_agrees_on_random_records(self):
        rng = np.random.default_rng(3)
        record = rng.integers(-64, 65, (4, 4, 64))/64
        c, see = jax.device_get(e.propose(PEND, Z["lean"], np.float32(record), Z["coin"]))
        see = {k: v[:, 0] if k in ("delta", "update", "first_order") else v for k, v in see.items()}
        audit = {}
        e.check_choices(e.state_of(PEND), Z["lean"], record, record[:, [1, 0, 3, 2]], SHARE, Z["coin"], c, see, audit)
        self.assertEqual(audit["decisions_split_near_tie"], 0)
        wrong = c.copy()
        wrong[0, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            e.check_choices(e.state_of(PEND), Z["lean"], record, record[:, [1, 0, 3, 2]], SHARE, Z["coin"], wrong, see, {})


class Branches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = jax.device_get(e.run_core(PEND, READY, Z["lean"], Z["role"], e.keys(SEEDS, 6)))

    def test_checks_hold_and_the_first_room_is_shared(self):
        for k, v in self.r["checks"].items():
            self.assertTrue(v.all(), k)
        self.assertTrue(e.paired(self.r["signs"]))
        self.assertTrue((self.r["gate"][:, :, :, :1, 0] == self.r["gate"][..., 0]).all())

    def test_splitting_the_work_changes_nothing(self):
        for i in range(4):
            s = slice(i, i+1)
            one = jax.device_get(e.run_core(e.part(PEND, s), READY[s], Z["lean"][s], Z["role"][s], e.keys(SEEDS[s], 3)))
            for k in ("signs", "gate", "side", "food"):
                np.testing.assert_array_equal(one[k][0], self.r[k][i, :3])

    def test_no_opening_means_no_difference(self):
        r = jax.device_get(e.run_core(PEND, np.zeros(4, bool), Z["lean"], Z["role"], e.keys(SEEDS, 6)))
        np.testing.assert_array_equal(r["gate"][:, :, 0], r["gate"][:, :, 1])
        np.testing.assert_array_equal(r["end"][:, :, 0], r["end"][:, :, 1])
        np.testing.assert_array_equal(r["gate"][:, :, 0], self.r["gate"][:, :, 0])

    def test_records_cannot_reach_a_branch(self):
        import inspect
        names = set(inspect.signature(m.branches).parameters) | set(inspect.signature(m.live).parameters)
        self.assertFalse(names & {"record", "other", "coin", "choice"})
        self.assertFalse(set(inspect.signature(m.decide).parameters) & {"key", "signs", "world", "role", "seed", "pend"})

    def test_the_poorest_life_dies_at_the_door_of_room_61(self):
        life = jax.tree.map(lambda a: a[0], jax.vmap(lambda p: m.start(p, True, 1.)[0])(PEND))
        x, y, z, _ = m.draws(jax.random.key(1), 64, Z["role"][0])
        z = z.at[:, :3].set(jnp.where(jnp.arange(3) == 1, 1e6, 0.))
        _, out = m.live(life, x, y, z, jnp.ones(64), jnp.float32([0, -1, 1]))
        self.assertEqual([int(out["alive"].sum()), int(out["food"].sum())], [60, 60*8])   # 8-60/8 = 0.5 < 0.5625, the first cost

    def test_fading_changes_only_what_follows(self):
        signs, r = jax.device_get(e.raw_fade(PEND, READY, Z["lean"], Z["role"], e.keys(SEEDS, 6)))
        self.assertTrue((r["gate"][..., 0] == r["gate"][:, :, :1, :1, :, 0]).all())
        self.assertTrue((r["food"][..., 0] == r["food"][:, :, :1, :1, :, 0]).all())
        self.assertFalse(np.array_equal(r["weights"][:, :, 0, ..., 1, :], r["weights"][:, :, 1, ..., 1, :]))
        self.assertTrue((signs[:, :, 0].sum(-1) == signs[:, :, 1].sum(-1)).all())


class Tally(unittest.TestCase):
    def test_only_visited_places_are_counted(self):
        z = e.begin(700_800_100, 2*64+63)
        signs = np.ones((2, 64), np.int8)
        signs[0, 30:], signs[1, 1:] = -1, -1
        leans = np.int32([[1, 0, -1], [0, -1, 1]])
        _, _, _, seen, note = jax.device_get(m.remember(z["marks"], z["labels"], z["noise"], signs, leans))
        g = seen["gate"][:128].reshape(2, 64)
        want = np.where(np.take_along_axis(leans, g.astype(int), 1) != 0, signs, 0)
        np.testing.assert_array_equal(note, want)
        self.assertGreater((note == 0).sum(), 5)


class Scores(unittest.TestCase):
    def test_six_columns_by_hand(self):
        y = np.zeros((2, 4, 2))
        y[0] = [[3, 1], [1, 4], [1, 2], [5, 2]]            # S, I, E, L as (on, off)
        y[1] = [[1, 3], [4, 1], [2, 1], [2, 5]]
        short, long = np.array([1, 0]), np.array([[1, 0, 0, 1], [0, 1, 1, 0]])
        x = st.six(y, short, long)
        np.testing.assert_allclose(x[0], [2, 3, 1, 3, 1, .5])   # long-short: (0+3+1+0)/4; (2+5)/2 - max(3, 2)
        np.testing.assert_allclose(x[1], x[0])

    def test_common_choice_bounds_every_end_only_rule(self):
        rng = np.random.default_rng(4)
        y = rng.normal(size=(500, 4, 2))
        best = y[:, 2:].mean(1).max(-1)
        for c in (0, 1):
            self.assertTrue((y[:, 2:, c].mean(1) <= best+1e-12).all())

    def test_interval_verdict_and_size(self):
        self.assertAlmostEqual(st.z_value(6), 2.6383, places=4)
        r = st.describe(np.array([1., 2, 3, 4]), 2., 1.25)
        self.assertAlmostEqual(r["lower"], 2.5-2*np.sqrt(5/3)/2)
        self.assertEqual([r["verdict"], st.verdict(dict(lower=0, upper=1), 2), st.verdict(dict(lower=0, upper=1), .5)],
                         ["hold", "reject", "hold"])
        self.assertEqual(st.describe(np.ones(5), 2., 0.)["verdict"], "hold")
        x = np.zeros((1000, 6))
        x[:, 2] = np.tile([.1, -.1], 500)
        self.assertEqual(st.units(x)["units"], int(np.ceil((1.2*st.z_value(6)*x[:, 2].std(ddof=1)/.0025)**2/1024))*1024)
        self.assertEqual(st.units(x*.01)["units"], 8192)
        self.assertEqual([st.units(x*9)[k] for k in ("units", "capped")], [32768, True])

    def test_fade_columns_and_ratio(self):
        y = np.zeros((2, 2, 2, 2))
        y[0] = [[[0, 4], [0, 4]], [[3, 1], [1, 4]]]        # lasting then fading; P then Q; (on, off)
        y[1] = y[0][..., ::-1]
        x = st.fade_columns(y, np.array([1, 0]), np.array([[[0, 0], [1, 0]], [[1, 1], [0, 1]]]))
        np.testing.assert_allclose(x, [[2, 4, 3, 1, 1]]*2)      # (3+4)/2-max(2,2.5); (4+3)/2-max(1.5,2.5)
        r = st.ratio(np.array([2., 4]), np.array([1., 2]), 2.)
        self.assertEqual([r["value"], r["lower"], r["upper"]], [2, 2, 2])

    def test_resampling_covers_the_mean(self):
        x = np.random.default_rng(5).normal(size=(300, 2))
        low, high = st.resample(x, 6, 2000)
        self.assertTrue((low < x.mean(0)).all() and (high > x.mean(0)).all())


class Records(unittest.TestCase):
    """Published verdicts are recomputed from the saved units."""
    def load(self, name):
        root = ROOT/"docs/results/durable-change"/name/"confirm"
        if not root.exists():
            self.skipTest("not confirmed yet")
        return dict(np.load(root/"units.npz")), json.loads((root/"summary.json").read_text())

    def test_core(self):
        a, s = self.load("core")
        y = np.moveaxis(a["food"][..., -1].astype(float), 1, -1)/8/s["futures"]
        k = {r: a["choice"][..., i] for i, r in enumerate(m.RULES)}
        x = st.six(y, k["short"][:, 0], k["long"])
        for i, r in enumerate(s["main"]):
            np.testing.assert_allclose([r["mean"], r["sd"]], [x[:, i].mean(), x[:, i].std(ddof=1)], rtol=1e-9)
            half = st.z_value(6)*x[:, i].std(ddof=1)/np.sqrt(len(x))
            self.assertEqual(r["verdict"], st.verdict(dict(lower=x[:, i].mean()-half, upper=x[:, i].mean()+half), r["limit"]))

    def test_fade(self):
        a, s = self.load("fade")
        y = np.moveaxis(a["food"].astype(float)/8/s["futures"], 3, -1)
        x = st.fade_columns(y[:, :2], a["short"], a["long"][:, :2])
        np.testing.assert_allclose([r["mean"] for r in s["main"]], x.mean(0), rtol=1e-9)

    def test_tally(self):
        a, s = self.load("tally")
        t = e.tally_table(a, s["futures"])
        for k in ("C1", "C2", "C3", "C4"):
            self.assertEqual(t["main"][k]["verdict"], s["main"][k]["verdict"])


if __name__ == "__main__":
    unittest.main()
