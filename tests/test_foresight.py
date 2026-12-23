"""Experiment 19: hand calculations, blocked information, ties, death and stopping rules."""
import copy
import inspect as reflect
import math
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import exp19_foresight as e
from fluctlight import foresight_stats as st, receipt
from fluctlight.foresight_reference import check
from fluctlight.models import foresight as m, zones

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)
F = np.float32


def fixed(stage="smoke", n=48, base=700_000_000):
    """Pairs from a scratch range that no planned stage uses."""
    old = e.BASE[stage]
    e.BASE[stage] = base
    try:
        return e.sample(stage, n)
    finally:
        e.BASE[stage] = old


def own(**k):
    v = dict(weights=np.zeros(6), trace=np.zeros(6), base=0., phys=0., point=7/48, body=6., reserve=2.)
    v.update({a: b for a, b in k.items() if a not in ("gate", "last")})
    return m.Own(**{a: jnp.asarray(b, jnp.float32) for a, b in v.items()},
                 gate=jnp.int32(k.get("gate", 0)), last=jnp.int32(k.get("last", 1)))


def rules(o, cue, coin=0):
    c, view = m.propose(o, jnp.asarray(cue, jnp.int32), jnp.int32(coin))
    return dict(zip(m.ARMS, np.asarray(c).tolist())), {k: np.asarray(v) for k, v in view.items()}


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z = fixed()
        cls.r = e.simulate(cls.z)

    def test_sampling_follows_the_fixed_procedure(self):
        z = self.z
        u, a, b = z["place"].T
        np.testing.assert_array_equal(np.sort(z["place"], 1), np.tile([0, 1, 2], (len(u), 1)))
        for i in range(len(u)):
            path = z["path"][i]
            self.assertEqual((path[0], path[11], len(path)), (u[i], u[i], 12))
            self.assertEqual({path[1], path[2]}, {a[i], b[i]})
            self.assertTrue(set(path[3:11]) <= {a[i], b[i]})
            self.assertEqual((z["cue"][i, u[i]], z["cue"][i, a[i]], z["cue"][i, b[i]]), (0, 1, -1))
            xy = z["labels"][i]*z["marks"][i][:, None]
            self.assertEqual(abs(xy[:, u[i]].sum()), 13)
            blank = a[i] if z["blank"][i] else b[i]
            self.assertFalse(z["labels"][i][:, blank].any())
            self.assertTrue((np.abs(z["labels"][i][:, a[i] + b[i] - blank]) == 1).all())
        self.assertEqual(len({row.tobytes() for row in z["noise"]}), len(u))

    def test_planned_ranges_are_apart_and_unused(self):
        spans = sorted((e.BASE[k], e.BASE[k]+e.SIZE[k]) for k in e.BASE)
        self.assertEqual(e.SIZE, dict(smoke=2, dev=256, confirm=8192))
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])))
        self.assertEqual(e.seed_audit(False)["states_compared"], 0)

    def test_both_main_lines_equal_the_laboratory_model(self):
        z, n = self.z, len(self.z["seed"])
        push = z["noise"][:, :12].copy()
        i, t = np.indices(z["path"].shape)
        push[i, t, z["path"]] += 70
        run = jax.jit(jax.vmap(lambda r, x, y, d: zones.rollout(r, x, y, d, "equal", "progress", schedule="recent")))
        roles = jnp.ones((n, 3), jnp.int32)
        for name, noise in (("given", push), ("free", z["noise"][:, :12])):
            old = jax.device_get(run(roles, z["marks"][:, :12], z["labels"][:, :12], noise))
            q = self.r[name]
            for k in ("gate", "side", "seen", "alive", "body", "reserve", "eaten", "spent", "progress", "probs"):
                np.testing.assert_array_equal(q["seen"][k], old[k], err_msg=k)
            for a, b in (("weights", "weights"), ("trace", "trace"), ("base", "baseline"),
                         ("theta", "theta"), ("held", "held"), ("visits", "visits")):
                np.testing.assert_array_equal(q["after"][a], old[b], err_msg=a)

    def test_branch_changes_only_this_credit(self):
        f = self.r["given"]["fork"]
        life, o = f["real"]["life"], f["own"]
        np.testing.assert_array_equal(life["weights"][:, 0], self.r["given"]["after"]["weights"][:, 11])
        for k in ("trace", "theta", "held", "visits", "body", "reserve"):
            np.testing.assert_array_equal(life[k][:, 0], life[k][:, 1], err_msg=k)
        np.testing.assert_allclose(o["point"], 7/48, atol=1e-7)
        want = 1.5*.5*(7/48)*o["trace"].astype(float)
        np.testing.assert_allclose(life["weights"][:, 0].astype(float)-life["weights"][:, 1], want, atol=5e-7)
        np.testing.assert_allclose(life["base"][:, 0]-life["base"][:, 1], .05*7/48, atol=1e-7)

    def test_invariants_and_reference_accept_the_model(self):
        self.assertEqual(e.inspect(self.z, self.r)["clips"], 0)
        a = check(self.z, self.r)
        self.assertLess(a["max_error"], 2e-6)

    def test_reference_rejects_tampering(self):
        def broken(change):
            r = copy.deepcopy(self.r)
            change(r)
            with self.assertRaises(AssertionError):
                check(self.z, r)
        f = lambda r: r["given"]["fork"]
        broken(lambda r: f(r)["choice"].__setitem__((0, 0, 0), 1-f(r)["choice"][0, 0, 0]))
        broken(lambda r: f(r)["real"]["life"]["weights"].__setitem__((3, 1, 0), 5e-1))
        broken(lambda r: f(r)["real"]["room"]["body"].__setitem__((2, 0, 1), 6.))
        broken(lambda r: f(r)["view"]["guess"].__setitem__((1, 0, 2), .9))
        broken(lambda r: r["free"]["seen"]["gate"].__setitem__((0, 4), (r["free"]["seen"]["gate"][0, 4]+1) % 3))
        broken(lambda r: r["free"]["ready"].__setitem__(0, ~r["free"]["ready"][0]))
        broken(lambda r: f(r)["own"]["last"].__setitem__(5, self.z["place"][5, 0]))

    def test_invariants_reject_leaks_and_a_real_fake_switch(self):
        def broken(change):
            r = copy.deepcopy(self.r)
            change(r["given"]["fork"])
            with self.assertRaises(ValueError):
                e.inspect(self.z, r)
        broken(lambda f: f["fake"]["life"]["weights"].__setitem__((0, 1, 0), 9.))
        broken(lambda f: f["real"]["room"]["gate"].__setitem__((0, 0, 1), 7))
        broken(lambda f: f["real"]["room"]["alive"].__setitem__((0, 0, 0), False))
        broken(lambda f: f["choice"].__setitem__((0, 0, m.ARMS.index("cut")), 1-f["choice"][0, 0, 1]))

    def test_the_decision_cannot_see_researcher_information(self):
        self.assertEqual(set(reflect.signature(m.propose).parameters), {"own", "cue", "coin"})
        self.assertEqual(m.Own._fields, ("weights", "trace", "base", "phys", "point", "body", "reserve", "gate", "last"))
        z = {k: v.copy() for k, v in self.z.items()}
        z["marks"][:, 12] *= -1
        z["labels"][:, 12] = 0
        z["noise"][:, 12] = z["noise"][::-1, 12]
        z["lot"] = 1-z["lot"]
        r = e.simulate(z)
        for name in ("given", "free"):
            np.testing.assert_array_equal(r[name]["fork"]["choice"], self.r[name]["fork"]["choice"])
            e.equal(r[name]["fork"]["view"], self.r[name]["fork"]["view"], "future leaked")
            e.equal(r[name]["after"], self.r[name]["after"], "future leaked into the main line")
        z = dict(self.z, cue=-self.z["cue"])
        r = e.simulate(z)
        e.equal(r["given"]["after"], self.r["given"]["after"], "cue leaked into the main line")
        e.equal(r["given"]["seen"], self.r["given"]["seen"], "cue leaked into the main line")
        np.testing.assert_array_equal(r["given"]["fork"]["real"]["room"]["gate"][:, :, 0],
                                      self.r["given"]["fork"]["real"]["room"]["gate"][:, :, 1])
        np.testing.assert_array_equal(r["given"]["fork"]["choice"][:, 0], self.r["given"]["fork"]["choice"][:, 1])


class Decision(unittest.TestCase):
    def test_hand_calculated_forecast(self):
        # p = 1/3 each, d = 1.5 * .5 * C * e. With C = .4 this is .3 e.
        o = own(trace=[.6, -.4, -.2, 0, 0, 0], point=.4)
        c, v = rules(o, [0, 1, -1])
        np.testing.assert_allclose(v["d"], [.18, -.12, -.06], atol=1e-7)
        np.testing.assert_allclose(v["guess"], [1/3+.06, 1/3-.04, 1/3-.02], atol=1e-7)
        # From body 6: an empty move, then 1.25 or 1 minus one cost: 6.125 or 5.875.
        np.testing.assert_allclose([v["need_rich"], v["need_poor"]], [.3875**2, .4125**2], atol=1e-7)
        base = (.3875**2 + .4125**2)/2
        np.testing.assert_allclose(v["loss_off"], base, atol=1e-7)
        np.testing.assert_allclose(v["loss_on"], base + .02*.01, atol=1e-7)
        # Gate 1 is rich and loses more probability than gate 2, so the point should be blocked.
        self.assertEqual((c["predict"], c["swap"], c["update"], c["recent"], c["against"]), (0, 1, 0, 1, 0))
        c, _ = rules(o, [0, -1, 1])
        self.assertEqual((c["predict"], c["swap"], c["update"], c["recent"], c["against"]), (1, 0, 1, 0, 1))

    def test_prediction_and_update_rule_can_disagree(self):
        # The rich gate gets the larger step, but it is rare, so little probability reaches it.
        w = np.log([.1, .1, .8])
        o = own(weights=[*w, 0, 0, 0], trace=[-1.1, .6, .5, 0, 0, 0], point=.4)
        c, v = rules(o, [0, 1, -1])
        p, d = np.array([.1, .1, .8]), .3*np.array([-1.1, .6, .5])
        step = p*(d - p@d)
        self.assertGreater(d[1], d[2])
        self.assertLess(step[1], step[2])
        np.testing.assert_allclose(v["guess"]-v["plain"], step, atol=1e-6)
        self.assertEqual((c["update"], c["predict"]), (1, 0))

    def test_ties_use_the_shared_coin(self):
        for coin in (0, 1):
            for cue in ([0, 1, -1], [0, -1, 1]):
                c, v = rules(own(), cue, coin)
                self.assertEqual(float(v["loss_on"]), float(v["loss_off"]))
                self.assertEqual([c[k] for k in ("predict", "cut", "swap", "update", "place")], [coin]*5)
                self.assertEqual((c["point"], c["on"], c["off"]), (1, 1, 0))
        c, _ = rules(own(point=0.), [0, 1, -1], 1)
        self.assertEqual(c["point"], 1)
        c, _ = rules(own(point=-.1), [0, 1, -1], 1)
        self.assertEqual(c["point"], 0)
        self.assertEqual(rules(own(gate=1), [0, 1, -1], 0)[0]["place"], 1)
        self.assertEqual(rules(own(gate=2), [0, 1, -1], 1)[0]["place"], 0)

    def test_small_difference_is_still_ranked(self):
        c, v = rules(own(trace=[0, 2e-3, -2e-3, 0, 0, 0]), [0, 1, -1])
        self.assertLess(float(v["loss_on"]), float(v["loss_off"]))
        self.assertEqual((c["predict"], c["update"]), (1, 1))

    def test_limits_enter_the_own_estimate(self):
        o = own(weights=[15.99, 15.99, 15.99, 0, 0, 0], trace=[0, 1, -1, 0, 0, 0], point=.4)
        _, v = rules(o, [0, 1, -1])
        np.testing.assert_allclose(v["d"], [0, .01, -.3], atol=2e-6)

    def test_negative_guess_is_cut_and_rescaled(self):
        o = own(trace=[8, -4, -4, 0, 0, 0], point=2.)
        _, v = rules(o, [0, 1, -1])
        self.assertTrue(v["below"])
        self.assertTrue((v["guess"] >= 0).all())
        self.assertAlmostEqual(float(v["guess"].sum()), 1, places=6)
        np.testing.assert_allclose(v["guess"], [1, 0, 0], atol=1e-6)


class Death(unittest.TestCase):
    def room(self, body, reserve=0., meal=1.):
        life = m.birth()._replace(body=F(body), reserve=F(reserve), weights=jnp.arange(6)*F(.1))
        z3 = jnp.zeros(3, jnp.int32)
        pend, seen = m.visit(life, -1, 1, z3+1, jnp.zeros(4), jnp.full(3, F(meal)))
        return life, pend, m.settle(pend, 1.)[0], seen

    def test_no_choice_or_learning_after_dying_in_the_passage(self):
        life, pend, end, seen = self.room(.5)
        self.assertFalse(bool(pend.active))
        self.assertEqual((int(seen["gate"]), int(seen["side"]), float(seen["eaten"])), (2, -1, 0.))
        self.assertEqual(float(seen["spent"]), .5)
        self.assertEqual((float(end.body), float(end.reserve), bool(end.alive)), (0., 0., False))
        for a in (0., 1.):
            np.testing.assert_array_equal(m.settle(pend, a)[0].weights, pend.life.weights)
        self.assertFalse(np.asarray(end.visits).any())
        again, after = m.visit(end, -1, 1, jnp.ones(3, jnp.int32), jnp.ones(4), jnp.ones(3))
        self.assertEqual((int(after["gate"]), int(after["side"]), float(after["spent"])), (-1, -1, 0.))
        np.testing.assert_array_equal(m.settle(again, 1.)[0].weights, end.weights)

    def test_own_arithmetic_matches_the_body_everywhere(self):
        for body in np.arange(.25, 10.01, .25):
            for reserve in (0., .5, 2.):
                life = m.birth()._replace(body=F(body), reserve=F(reserve))
                end, _, alive = m.endpoints(life)
                for j, meal in enumerate((1.25, 1.)):
                    want = float(np.maximum(0, 1-np.asarray(end)[0, j]/10)**2)
                    self.assertAlmostEqual(float(m.need(F(body), F(reserve), F(meal))), want, places=6)
                self.assertEqual(bool(np.asarray(alive).all()), body+reserve > .5625)


class Statistics(unittest.TestCase):
    def test_score_and_threshold(self):
        d = np.array([.001, .000999, -.001, -.02, .02, .02, 0.])
        plus = np.array([1, 1, 0, 1, 1, 0, 1])
        minus = np.array([0, 0, 1, 0, 1, 1, 0])
        np.testing.assert_array_equal(st.score(d, plus, minus), [1, 0, 1, -1, 0, -1, 0])

    def test_planned_half_widths(self):
        self.assertAlmostEqual(st.half_width(8192, 2, .025), math.sqrt(2*math.log(40)/8192), places=14)
        self.assertAlmostEqual(st.half_width(8192, 4, .05/4), math.sqrt(8*math.log(80)/8192), places=14)
        self.assertAlmostEqual(st.half_width(8192, 2, .025), .03001, places=5)
        self.assertAlmostEqual(st.half_width(8192, 4, .05/4), .0655, places=3)

    def test_verdicts_at_the_edges(self):
        self.assertEqual(st.verdict(.2000001, .3), "support")
        self.assertEqual(st.verdict(.2, .26), "hold")
        self.assertEqual(st.verdict(.1, .2), "reject")
        self.assertEqual(st.verdict(.1, .2000001), "hold")

    def test_constant_sample_keeps_its_width(self):
        s = st.interval(np.ones(8192), 2, .025)
        self.assertTrue(s["constant"])
        self.assertLess(s["lower"], .98)

    def test_only_too_few_usable_pairs_stop_the_confirmation(self):
        self.assertTrue(st.proceed(np.arange(256) < 64))
        self.assertFalse(st.proceed(np.arange(256) < 63))

    def test_examples(self):
        self.assertEqual(st.exemplars(np.array([1, 1, 0, -1, -1])), [0, 3, 2])
        self.assertEqual(st.exemplars(np.array([0, 1, 1])), [0, 1])

    def test_symmetry_of_worlds_and_controls(self):
        z = fixed(n=32, base=700_001_000)
        r = e.simulate(z)
        v, w, freq = e.analyse(z, r)
        for k in ("cut", "point", "place", "on", "off"):
            self.assertFalse(v[k+"_score"].any(), k)
            np.testing.assert_allclose(v[k+"_gain"], 0, atol=1e-12)
        np.testing.assert_array_equal(v["swap_score"], -v["predict_score"])
        np.testing.assert_array_equal(v["against_score"], -v["recent_score"])
        np.testing.assert_allclose(v["swap_gain"], -v["predict_gain"], atol=1e-12)
        # Gain is half of .02 * |delta| for a right pair and its negative for a wrong one.
        sure = v["usable"]
        np.testing.assert_allclose(v["predict_gain"][sure], (.01*np.abs(v["delta"])*v["predict_score"])[sure], atol=1e-9)
        self.assertFalse(w["predict_score"][~r["free"]["ready"]].any())
        free = e.free_summary(z, r["free"], w)
        self.assertEqual(free["ready"] + sum(free["none"].values()), 32)
        self.assertEqual(len(freq["given"]), 8)

    def test_table_scores_can_be_rebuilt(self):
        z = fixed(n=16, base=700_002_000)
        r = e.simulate(z)
        v, w, _ = e.analyse(z, r)
        t = e.table(z, r, v, w)
        delta = (t["p_on_a"]-t["p_off_a"]) + (t["p_on_u"]-t["p_off_u"])/2
        np.testing.assert_allclose(delta, t["delta"], atol=1e-12)
        np.testing.assert_array_equal(st.score(delta, t["predict_plus"], t["predict_minus"]), t["predict_score"])


class Judgement(unittest.TestCase):
    """Hand-worked cases for the functions that turn arrays into verdicts (added after the review)."""
    def values(self):
        zero, n = np.zeros(4), 4
        v = {f"{k}_{part}": zero.copy() for k in st.ARMS for part in ("score", "gain", "lived")}
        v.update({f"{k}_{part}": np.zeros(n, int) for k in st.ARMS for part in ("plus", "minus")})
        v.update({f"{k}_{part}_right": np.zeros(n, bool) for k in st.ARMS for part in ("plus", "minus")})
        v.update(delta=np.array([.01, -.02, .0005, .03]), guessed=np.array([.01, .02, .0005, .03]),
                 usable=np.array([True, True, False, True]), error=np.full(n, .2), error_plain=np.full(n, .1))
        return v

    def test_judge_reads_the_right_arrays(self):
        v = self.values()
        v["predict_score"], v["update_score"] = np.array([1., 1, 0, -1]), np.array([1., 0, 0, -1])
        v["recent_score"], v["predict_gain"] = np.array([-1., -1, 0, 1]), np.array([4., 2, 0, -2])
        j = st.judge(v)
        half, rival = np.sqrt(np.log(40)/2), np.sqrt(2*np.log(80))        # n=4: widths 2 and 4
        self.assertAlmostEqual(j["primary"]["mean"], .25)
        self.assertAlmostEqual(j["primary"]["lower"], .25-half)
        self.assertAlmostEqual(j["primary"]["upper"], .25+half)
        self.assertAlmostEqual(j["rivals"]["update"]["lower"], .25-rival)
        self.assertAlmostEqual(j["rivals"]["recent"]["mean"], .5)
        self.assertEqual(j["primary"]["verdict"], "hold")
        self.assertFalse(any(j["beats"].values()) or j["beats_all"])
        self.assertEqual(j["direction"], dict(right=2, n=3))             # the small third pair is left out
        self.assertFalse(j["error"]["improved"])
        self.assertAlmostEqual(j["error"]["ratio"], 2.)
        self.assertAlmostEqual(j["gain"]["mean"], 1.)

    def test_a_large_clean_sample_is_supported_and_one_failed_rival_blocks_the_extra_claim(self):
        v = {k: np.tile(a, 2500) for k, a in self.values().items()}
        v["predict_score"][:] = 1
        self.assertTrue(st.judge(v)["beats_all"])
        v["update_score"][:] = 1
        j = st.judge(v)
        self.assertEqual((j["primary"]["verdict"], j["beats"]["update"], j["beats_all"]), ("support", False, False))
        v["predict_score"][:] = 0
        self.assertEqual(st.judge(v)["primary"]["verdict"], "reject")

    def test_errors_compare_each_guess_with_its_own_branch(self):
        w = np.zeros((1, 2, 6))
        w[0, 0, :3] = np.log([.5, .3, .2])                               # ON
        w[0, 1, :3] = np.log([.2, .3, .5])                               # OFF
        end = np.broadcast_to(np.array([6.125, 5.875]), (1, 2, 3, 2))
        fork = dict(real=dict(life=dict(weights=w), end_body=end, room=dict(body=np.array([[[7., 6.], [5., 4.]]]))),
                    choice=np.zeros((1, 2, len(st.ARMS)), int),
                    view=dict(plain=np.tile([.2, .3, .5], (1, 2, 1)), guess=np.tile([.4, .3, .3], (1, 2, 1))))
        fork["choice"][0, 0] = 1                                         # pass in the first world only
        v = st.evaluate(fork, np.array([[1, -1, 0]]))
        self.assertAlmostEqual(v["error"][0], (.01+.01)/3/2)
        self.assertAlmostEqual(v["error_plain"][0], (.09+.09)/3/2)
        self.assertAlmostEqual(v["delta"][0], .5+.1-(.2+.25))
        self.assertAlmostEqual(v["predict_lived"][0], (.3**2+.6**2)/2)   # ON body 7, then OFF body 4

    def test_frequencies_use_the_matching_branch_and_flag_a_mismatch(self):
        n = 900
        p = np.empty((n, 2, 3))
        p[:, 0], p[:, 1] = (1/3, 1/3, 1/3), (.8, .1, .1)
        gate = np.zeros((n, 2, 2), int)
        gate[:, 0] = (np.arange(n) % 3)[:, None]
        gate[:, 1] = np.where(np.arange(n) % 10 < 8, 0, np.where(np.arange(n) % 10 == 8, 1, 2))[:, None]
        fork, cue = dict(real=dict(room=dict(gate=gate))), np.tile([1, -1, 0], (n, 1))
        good = st.frequencies(fork, p, cue, np.arange(n)//30 % 2)
        self.assertLess(max(abs(good[f"{b}_gate{g}"]["z"]) for b in ("on", "off") for g in range(3)), 1e-9)
        bad = st.frequencies(fork, p[:, ::-1], cue, np.arange(n)//30 % 2)
        self.assertAlmostEqual(bad["on_gate0"]["z"], (300-720)/np.sqrt(n*.8*.2))
        self.assertGreater(abs(bad["on_gate0"]["z"]), 5)


class Receipt(unittest.TestCase):
    head, plan = "a"*40, "b"*40

    def setup_case(self, **change):
        c = dict(status="", tip=self.head, base=self.plan, remote="1"*40, stamp="2026-01-01T00:00:00Z",
                 kind="push", truncated=False, planned="1"*40)
        c.update(change)
        import datetime as dt
        now = dt.datetime(2026, 1, 2, tzinfo=dt.timezone.utc)

        def git(*a):
            return {"status": c["status"], "ls-remote": f"{c['tip']}\t{receipt.REF}", "merge-base": c["base"],
                    "-c": "100644 blob "+"1"*40+"\tplan.md"}.get(a[0]) if a[0] != "rev-parse" else (
                        self.head if a[1] == "HEAD" else c["planned"])

        def get(url):
            if "/git/trees/" in url:
                return dict(truncated=c["truncated"], tree=[dict(path="plan.md", sha=c["remote"], type="blob")]), None, now
            rows = [dict(id=1, activity_type=c["kind"], timestamp=c["stamp"], ref=receipt.REF, before="0", after=self.head)]
            old = [dict(id=0, activity_type="branch_creation", timestamp="2025-12-31T00:00:00Z",
                        ref=receipt.REF, before="0", after=self.plan)]
            return (old, None, now) if url == "next" else (rows, "next", now)
        return receipt.verify(".", "plan.md", self.plan, "x", get=get, run=git)

    def test_accepts_a_received_version_across_pages(self):
        r = self.setup_case()
        self.assertEqual((r["execution"]["after"], r["plan"]["after"], r["files_compared"]), (self.head, self.plan, 1))

    def test_refuses_every_gap(self):
        for change in (dict(status=" M x"), dict(tip="c"*40), dict(base="c"*40), dict(remote="2"*40),
                       dict(stamp="2999-01-01T00:00:00Z"), dict(kind="force_push"), dict(truncated=True),
                       dict(planned="3"*40)):
            with self.subTest(change), self.assertRaises(RuntimeError):
                self.setup_case(**change)


if __name__ == "__main__":
    unittest.main()
