import json
from pathlib import Path
import sys
import unittest

import jax
import numpy as np

from fluctlight import depth_reference as reference, depth_stats as st, receipt
from fluctlight.models import foresight_depth as deep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import exp19depth as study  # noqa: E402

SEED = 700_100_000                 # wiring only; outside every planned range


class FormulaTest(unittest.TestCase):
    def test_rebound_matches_the_plain_recursion(self):
        for al, la in ((.1, .8), (.4, .8), (.2, .95), (0., .8)):
            weight, base, trace = 1., al, 1.
            for room in range(1, 12):
                self.assertAlmostEqual(deep.remaining(al, la, room), weight, places=12)
                for _ in range(2):
                    trace *= la
                    weight -= base*trace
                    base *= 1-al

    def test_shortcut_is_exact_after_a_single_visit_elsewhere(self):
        rng = np.random.default_rng(0)
        p = rng.dirichlet([.4]*3, 20_000)
        d = np.eye(3)[2]-p                      # gate 2 was visited; gates 0 and 1 are compared
        change = st.first_order(p, d)
        exact = -(p[:, 0]-p[:, 1])*(1-(p*p).sum(1))
        np.testing.assert_allclose(change[:, 0]-change[:, 1], exact, atol=1e-12)
        self.assertTrue((np.sign(d[:, 0]-d[:, 1]) == np.sign(exact)).all())
        d = np.eye(3)[0]-p                      # a rare visit to a compared gate can break it
        change = st.first_order(p, d)
        self.assertTrue((np.sign(d[:, 0]-d[:, 1]) != np.sign(change[:, 0]-change[:, 1])).any())


    def test_no_habit_can_reverse_the_two_extreme_gates(self):
        rng = np.random.default_rng(3)
        p, d = rng.dirichlet([.3]*3, 50_000), rng.normal(size=(50_000, 3))
        cue = np.argsort(rng.random((50_000, 3)), -1)
        split = np.sign(st.contrast(d, cue)) != np.sign(st.contrast(st.first_order(p, d), cue))
        outside = st.middle_outside(d, cue)
        self.assertFalse(split[~outside].any())
        self.assertGreater(split[outside].mean(), .1)


class ScoreTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.n = 4000
        self.r = dict(off=rng.normal(0, 1, (self.n, 2, 3)), d=rng.normal(0, .02, (self.n, 2, 3)),
                      point=rng.normal(0, .1, (self.n, 2)), share=rng.random((self.n, 2, 3)),
                      stale=rng.dirichlet([1.]*3, (self.n, 2)))
        self.cue = np.argsort(rng.random((self.n, 2, 3)), -1)
        self.good = np.ones(self.n, bool)

    def test_scale(self):
        size = {s: np.ones((9, 2)) for s in st.SOURCES}
        for each, want in ((0., 0.), (1., 1.), (2., 2.)):
            loss = {(s, k): np.full((9, 2), each) for s in st.SOURCES for k in st.RULES}
            self.assertEqual(st.shares(size, loss, np.ones(9, bool))["own", "self"].value, want)

    def test_swapping_rich_and_poor_changes_nothing(self):
        a, b = st.score(self.r, self.cue), st.score(self.r, self.cue[..., [1, 0, 2]])
        for x, y in zip(jax.tree.leaves(a[1]), jax.tree.leaves(b[1]), strict=True):
            np.testing.assert_array_equal(x, y)

    def test_borrowed_update_and_borrowed_habit_come_from_the_partner(self):
        size, loss = st.score(self.r, self.cue)
        r = dict(self.r, d=self.r["d"][:, ::-1])
        np.testing.assert_allclose(st.score(r, self.cue)[0]["own"], size["borrowed"], atol=1e-15)
        flat = dict(self.r, off=np.zeros((self.n, 2, 3)))       # no habits: every self-model agrees
        size, loss = st.score(flat, self.cue)
        np.testing.assert_allclose(loss["own", "none"], loss["own", "other"], atol=1e-15)

    def test_interval_matches_resampling(self):
        size, loss = st.score(self.r, self.cue)
        s = st.shares(size, loss, self.good)
        r = (s["own", "other"]-s["own", "none"]).report(.025)
        rng, top, bottom, low = np.random.default_rng(2), loss["own", "other"].sum(1), size["own"].sum(1), loss["own", "none"].sum(1)
        draws = [((top-low)[i].sum()/bottom[i].sum()) for i in rng.integers(0, self.n, (1000, self.n))]
        self.assertAlmostEqual(np.std(draws)/r["se"], 1, delta=.1)

    def test_verdicts(self):
        self.assertEqual([st.verdict(dict(lower=a, upper=b), .02) for a, b in ((.03, .05), (0, .01), (.01, .03))],
                         ["support", "reject", "hold"])


class LifeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        jax.config.update("jax_default_matmul_precision", "highest")
        cls.z = study.couples(range(SEED, SEED+2))
        cls.food = study.meals(cls.z["rank"], .875)
        cls.r = jax.device_get(deep.grow_batch(cls.z["marks"], cls.z["labels"], cls.z["noise"], cls.food))
        cls.flat = dict(marks=study.flatten(cls.z["marks"]), labels=study.flatten(cls.z["labels"]),
                        noise=study.flatten(cls.z["noise"]), meals=study.flatten(cls.food).astype(float))
        cls.seen = {k: study.flatten(cls.r["seen"][k]) for k in ("gate", "side", "weights", "trace", "base")}

    def test_update_is_visits_minus_expectation(self):
        r = self.r["at"]["12"]
        for i, m in np.argwhere(r["ready"]):
            at, visits = r["at"][i, m], np.zeros(3)
            for g in self.r["seen"]["gate"][i, m, :at+1]:
                visits = .8*(.8*visits+np.eye(3)[g])
            np.testing.assert_allclose(r["d"][i, m], .75*r["point"][i, m]*(visits-r["share"][i, m]), atol=2e-6)

    def test_reading_ignores_the_future(self):
        noise = self.z["noise"].copy()
        last = int(self.r["at"]["12"]["at"].max())
        noise[:, :, last+1:] = -noise[:, :, last+1:]
        other = jax.device_get(deep.grow_batch(self.z["marks"], self.z["labels"], noise, self.food))
        for k, v in self.r["at"]["12"].items():
            np.testing.assert_array_equal(v, other["at"]["12"][k])

    def test_reference_rejects_a_changed_choice(self):
        reference.owner(self.flat, self.seen, (12,))
        gate = self.seen["gate"].copy()
        gate[0, 30] = (gate[0, 30]+1) % 3
        with self.assertRaises(AssertionError):
            reference.owner(self.flat, dict(self.seen, gate=gate), (12,))

    def test_branches_differ_only_where_stated(self):
        z = study.states(range(SEED+100, SEED+102), 2, 4)
        pend, _ = jax.vmap(lambda x, y, w: deep.past(x, y, w, 32))(z["marks"], z["labels"], z["noise"])
        runs = jax.vmap(lambda p, s, x, y, w: jax.vmap(lambda a, b, c: deep.futures(p, s, a, b, c, study.WORLDS))(x, y, w))(
            pend, z["lean"], z["next_marks"], z["next_labels"], z["next_noise"])
        first = lambda w, arm: np.asarray(runs[w][arm]["weights"][:, :, 0])
        np.testing.assert_array_equal(first("flat", "on"), first("flat", "deaf"))
        for w in ("hold", "swap"):
            np.testing.assert_array_equal(first(w, "on"), first("flat", "on"))
            np.testing.assert_array_equal(first(w, "off"), first("flat", "off"))
        # The first room is the same in both leaning worlds; they part afterwards.
        np.testing.assert_array_equal(runs["hold"]["on"]["need"][:, :, 0], runs["swap"]["on"]["need"][:, :, 0])

    def test_learning_constants_are_restored(self):
        with deep.rates(.4, .5):
            self.assertEqual((deep.f.BASELINE_LR, deep.f.TRACE_DECAY), (.4, .5))
        self.assertEqual((deep.f.BASELINE_LR, deep.f.TRACE_DECAY), (.1, .8))


class ReceiptTest(unittest.TestCase):
    def test_only_the_named_branch_counts(self):
        row = dict(id=1, after="a", before="0", ref=study.REF, activity_type="branch_creation", timestamp="t")
        self.assertEqual(receipt.received([row], "a", study.REF)["id"], 1)
        with self.assertRaises(RuntimeError):
            receipt.received([row], "a")


class RecordTest(unittest.TestCase):
    def test_archived_verdicts_follow_from_the_saved_couples(self):
        for stage in ("dev", "confirm"):
            root = study.ARCHIVE/stage
            if not root.exists():
                continue
            s = json.loads((root/"summary.json").read_text())
            with np.load(root/"owner.npz") as z:
                r = {k: z[k] for k in z.files}
            got = st.judge_owner(st.shares(*st.score(r, r["cue"].astype(int)), r["ready"].all(1)))
            for k, v in got.items():
                self.assertEqual(v["verdict"], s["owner_judgement"][k]["verdict"])
                self.assertAlmostEqual(v["value"], s["owner_judgement"][k]["value"], places=12)
            with np.load(root/"lasting.npz") as z:
                keep = {w: {k: z[f"{w}/{k}"][z["ready"]].astype(float) for k in keys}
                        for w, keys in dict(flat=["weights"], deaf=["weights"], hold=["rich"], swap=["rich"]).items()}
            got = st.judge_lasting(keep["flat"]["weights"][:, 0], keep, deep.remaining(.1, .8, 9))
            for k, v in got.items():
                self.assertEqual(v["verdict"], s["lasting_judgement"][k]["verdict"])
                self.assertAlmostEqual(v["value"], s["lasting_judgement"][k]["value"], places=5)


if __name__ == "__main__":
    unittest.main()
