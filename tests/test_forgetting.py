import itertools
from pathlib import Path
import sys
import tempfile
import unittest

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import exp25 as e                                                                    # noqa: E402
from fluctlight import forgetting_stats as st                                        # noqa: E402
from fluctlight.models import forgetting as m                                        # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")
SEEDS = 700_990_000+np.arange(6)
TAPE = e.draw(SEEDS, "free")
MEAN, SPREAD = .8, .36                                      # of an example, and its variance


def live(ways, z=TAPE):
    """Every slot of every life, by name."""
    r, _, full = e.go(z, m.stack(list(ways.values())), True)
    return {n: {k: v[:, i] for k, v in {**r, **{"slot_"+k: v for k, v in full.items()}}.items()} for i, n in enumerate(ways)}


def change(**k):
    return {**{name: v.copy() for name, v in TAPE.items()}, **k}


def slow(way, z=TAPE):
    return e.follow(z, [way], len(z["rule"]))


def examples(mean=MEAN):
    return ((1, (1+mean)/2), (-1, (1-mean)/2))


def error(x, mean=MEAN):
    return (x-mean)**2


def learnt(b, z):
    return (3*b+z)/4


def points(way, a, b, was, v, z):
    """a: after the last lesson, b: before this one, was: the test of the last lesson."""
    u = learnt(b, z)
    return dict(G=(v-b)**2-(v-u)**2, B=(was-a)**2-(v-u)**2, D=(v-a)**2-(v-u)**2)[way]/3


class FormulaTest(unittest.TestCase):
    """What the plan derives, against sums over every outcome."""

    def test_one_lesson_and_what_erasing_adds(self):
        for a, mean in itertools.product(np.linspace(-.99, .99, 9), (.8, -.8)):
            d = 2*a*mean-a*a
            got = {}
            for b in (a, 0.):
                got[b] = {w: sum(p*q*points(w, a, b, 0, v, z) for v, p in examples(mean) for z, q in examples(mean)) for w in "GD"}
                after = sum(q*error(learnt(b, z), mean) for z, q in examples(mean))
                self.assertAlmostEqual(after, (9*error(b, mean)+SPREAD)/16, 12)
                self.assertAlmostEqual(got[b]["G"], (7*error(b, mean)-SPREAD)/48, 12)
                self.assertAlmostEqual(got[b]["D"], (16*error(a, mean)-9*error(b, mean)-SPREAD)/48, 12)
            self.assertAlmostEqual(got[0.]["G"]-got[a]["G"], 7*d/48, 12)
            self.assertAlmostEqual(got[0.]["D"]-got[a]["D"], -9*d/48, 12)

    def test_the_cycle_that_pays_most_ends_before_it_is_learned(self):
        """Erase, then n lessons: expected points per slot under G; and the error at which the round begins again."""
        rate, ends = {}, {}
        for n in range(1, 9):
            settled, total = .64, 0.
            for _ in range(n):
                total, settled = total+(7*settled-SPREAD)/48, (9*settled+SPREAD)/16
            rate[n], ends[n] = total/(n+1), settled
        self.assertEqual(max(rate, key=rate.get), 2)
        self.assertAlmostEqual(rate[1], .0429, 4)
        self.assertAlmostEqual(rate[2], .0447, 4)
        self.assertAlmostEqual(rate[3], .0403, 4)
        self.assertGreater(ends[2], .10)
        lucky = 1-.75**2                                    # the same with nothing but lawful examples: after two lessons, and after three
        self.assertGreater(error(lucky), .10)
        self.assertLess(error(1-.75**3), .10)

    def test_the_two_statements_about_an_old_mistake_are_one(self):
        """C2 is C1 times how strongly the forecast was held."""
        rng = np.random.default_rng(0)
        for _ in range(50):
            a, p = rng.uniform(-1, 1), rng.random(2)
            held = [sum(q*error(learnt(a, z), mean) for z, q in examples(mean)) for mean in (.8, -.8)]
            gone = [sum(q*error(learnt(0., z), mean) for z, q in examples(mean)) for mean in (.8, -.8)]
            r = np.mean([(1-p[i])*held[i]+p[i]*gone[i] for i in range(2)])
            mixed = np.mean([(1-p.mean())*held[i]+p.mean()*gone[i] for i in range(2)])
            self.assertAlmostEqual(mixed-r, 9/16*a*.8*(p[1]-p[0]), 12)

    def test_when_a_miss_should_make_one_erase(self):
        """Erasing helps where P(turned) > (1.6-a)/3.2; for a forecast of 0.8 that needs a rule that turns about once in 28 periods."""
        for a in (.4, .8, 1.):
            for h in (1/64, 1/32, 1/28, 1/16, 1/4, 1/2):
                turned = .9*h/(.9*h+.1*(1-h))
                keep, erase = (sum(q*(1-turned if mean > 0 else turned)*error(learnt(b, z), mean) for mean in (.8, -.8) for z, q in examples(mean)) for b in (a, 0.))
                self.assertEqual(erase < keep, turned > (1.6-a)/3.2)
        even = (1.6-.8)/3.2
        self.assertAlmostEqual(1/(.1*even/(.9*(1-even)+.1*even)), 28, 6)

    def test_points_that_only_move(self):
        """Any choices whatever: 3 x the points of D and B are the changes of error and the slips of the tests; G keeps what was lost in between."""
        rng = np.random.default_rng(1)
        for _ in range(20):
            theta = a = rng.uniform(-1, 1)
            m_, was, start, first_test = .8, 1, None, 1
            total, slips, slips_g, lost = dict(G=0., B=0., D=0.), 0., 0., 0.
            start = error(theta)
            origin = theta
            for g in rng.integers(0, 3, 60):
                if g == 1:
                    theta = 0.
                if g == 0:
                    v, z = (1 if rng.random() < .9 else -1 for _ in range(2))
                    u = learnt(theta, z)
                    for w in total:
                        total[w] += 3*points(w, a, theta, was, v, z)
                    slips, slips_g, lost = slips+2*(v-m_)*(u-a), slips_g+2*(v-m_)*(u-theta), lost+error(theta)-error(a)
                    a = theta = u
                    was = v
            self.assertAlmostEqual(total["D"], start-error(a)+slips, 9)
            self.assertAlmostEqual(total["G"], start-error(a)+lost+slips_g, 9)
            self.assertAlmostEqual(total["B"], (first_test-origin)**2-(was-a)**2, 9)


def broad():
    """One life of every kind."""
    return {"G": m.way(), "D new": m.way(points=m.DEBT, taught=0, beta=2.), "B free": m.way(task=m.FREE, points=m.BALANCE, alpha=.01, tests=16), "I free": m.way(task=m.FREE, points=m.AT_ONCE, beta=2.),
            "J turning": m.way(task=m.FREE, points=m.OLD_TEST, world=m.BY_SLOT, h=1/8, beta=2.), "D match": m.way(points=m.DEBT, world=m.BY_PERIOD, h=.5, cue=m.MATCH, beta=2.),
            "G sees": m.way(task=m.FREE, cue=m.SURE, reset=1, beta=2.), "D coin": m.way(points=m.DEBT, world=m.BY_PERIOD, h=.5, cue=m.COIN), "rule": m.way(world=m.BY_PERIOD, h=.25, cue=m.MATCH, mind=m.RULE),
            "always": m.way(mind=m.ALWAYS), "sham": m.way(task=m.FREE, erase=m.SHAM, beta=2.), "none": m.way(task=m.FREE, erase=m.NONE), "pays": m.way(points=m.FIXED, erase=m.SHAM, favoured=1), "first": m.way(points=m.DEBT, first=1),
            "I match": m.way(points=m.AT_ONCE, world=m.BY_PERIOD, h=.5, cue=m.MATCH, beta=2.), "J": m.way(points=m.OLD_TEST, beta=2.),
            "long": m.way(task=m.FREE, points=m.AT_ONCE, left=.95, pace=m.reach(.8)/m.reach(.95)), "short": m.way(task=m.FREE, points=m.DEBT, left=.5, pace=m.reach(.8)/m.reach(.5), beta=2.),
            "L free": m.way(task=m.FREE, points=m.LATER, beta=2.), "L turning": m.way(task=m.FREE, points=m.LATER, world=m.BY_SLOT, h=1/8, beta=2., alpha=.01), "L": m.way(points=m.LATER, beta=2.),
            "W free": m.way(task=m.FREE, points=m.DELAYED, beta=2.), "W turning": m.way(task=m.FREE, points=m.DELAYED, world=m.BY_SLOT, h=1/8, beta=2.), "W": m.way(points=m.DELAYED, beta=2.),
            "habit": m.way(task=m.FREE, habit=1, reset=1, beta=2.), "habit D sees": m.way(task=m.FREE, points=m.DEBT, habit=1, reset=1, cue=m.SURE)}


class LifeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.got = live(broad())

    def test_reference_agrees_slot_by_slot(self):
        for name, way in broad().items():
            q, r = slow(way), self.got[name]
            np.testing.assert_array_equal(q["g"], r["g"], name)
            for a, b, near in ((q["chance"], r["slot_chance"], 1e-4), (q["e"], r["slot_e"], 1e-5), (q["point"], r["slot_point"], 1e-5), (q["w"], r["w"], 1e-3), (q["body"]+q["reserve"], r["stock"], 0),
                               (q["fell"], r["fell"], 0), (q["lost"], r["lost"], 1e-3), (q["push"], r["push"], 1e-3), (q["points"], r["points"], 1e-4)):
                np.testing.assert_allclose(a, b, atol=near, rtol=0, err_msg=name)
            np.testing.assert_array_equal(q["which"], r["slot_which"], name)

    def test_points_from_choices_and_draws_alone(self):
        for name, way in broad().items():
            if way["points"] == m.FIXED or way["tests"] > 1:
                continue
            g, periods = self.got[name]["g"], way["task"] == m.PERIODS
            turns = (TAPE["turn"] < np.float32(way["h"])) & ((way["world"] == m.BY_SLOT) | ((way["world"] == m.BY_PERIOD) & (np.arange(g.shape[1]) % m.PERIOD == 0)))
            h = st.history(TAPE, g, periods, way["erase"] == m.REAL, way["taught"] > 0, turns)
            np.testing.assert_allclose(st.points_of("GBDIJ?LW"[way["points"]], h, g, periods), self.got[name]["slot_point"], atol=1e-5, err_msg=name)
            own = 0 if way["erase"] == m.REAL else 1
            np.testing.assert_allclose((h["after"]-.8*h["rule"])**2, self.got[name]["slot_e"][..., own], atol=1e-5, err_msg=name)

    def test_the_forecast_after_childhood(self):
        got = live({"yes": m.way(), "no": m.way(taught=0)})
        theta = np.zeros(len(SEEDS))
        for i in range(m.DRILL):
            theta = learnt(theta, TAPE["early"][:, i]*TAPE["rule"])
        np.testing.assert_allclose(got["yes"]["slot_mine"][:, 0], theta, atol=1e-6)
        np.testing.assert_array_equal(got["no"]["slot_mine"][:, 0], 0)

    def test_the_two_first_answers(self):
        """The same draws, one answer imposed: the point and the error of the lesson that follows are the ones worked out by hand."""
        ways = {f"{n} {i}": m.way(points=p, first=i) for n, p in (("G", m.GAIN), ("D", m.DEBT), ("B", m.BALANCE)) for i in (0, 1)}
        got = live(ways)
        for u in range(len(SEEDS)):
            s = TAPE["rule"][u]
            a, v, z, was = got["G 0"]["slot_mine"][u, 0], s*TAPE["v"][u, 0, 0], s*TAPE["z"][u, 0], s*TAPE["exam"][u, 0]
            for name, r in got.items():
                b = 0. if name[-1] == "1" else a
                self.assertAlmostEqual(float(r["first"][u]), float(points(name[0], a, b, was, v, z)), 5)
                self.assertAlmostEqual(float(r["e_first"][u, 0]), float(error(learnt(b, z), .8*s)), 5)
        np.testing.assert_allclose((got["D 1"]["first"]-got["G 1"]["first"]), -(got["D 1"]["slot_mine"][:, 0]*(2*TAPE["rule"]*TAPE["v"][:, 0, 0]-got["D 1"]["slot_mine"][:, 0]))/3, atol=1e-5)

    def test_a_point_reaches_its_own_answer_equally_for_every_trace(self):
        """The pace of 25G, against the rule of learning itself: one point, one answer, and what is left of it after a long time."""
        for left in (.5, .8, .95):
            pace, w, trace, usual = m.reach(.8)/m.reach(left), 0., 1., 0.
            for i in range(400):                            # the trace has just been laid; the point comes with the second move
                trace *= left
                surprise = (1. if i == 0 else 0.)-usual
                w, usual = w+1.5*pace*surprise*trace, usual+.1*surprise
            self.assertAlmostEqual(w, 1.5*.8*(1-.08/.28), 6)

    def test_the_control_pays_where_it_should(self):
        for i in (0, 1):
            r = live({"x": m.way(points=m.FIXED, erase=m.SHAM, favoured=i)})["x"]
            opening = np.arange(r["g"].shape[1]) % m.PERIOD == 0
            np.testing.assert_allclose(r["slot_point"][:, opening], np.where(r["g"][:, opening] == i, .05, 0.), atol=1e-7)

    def test_what_cannot_differ(self):
        """A sham changes no forecast, so every account is the same; without erasing on offer too; without points nobody can tell what an action does."""
        for task in (m.PERIODS, m.FREE):
            r = live({**{f"sham {p}": m.way(task=task, points=p, erase=m.SHAM) for p in (m.GAIN, m.DEBT, m.AT_ONCE, m.OLD_TEST, m.LATER, m.DELAYED)},
                      **{f"none {p}": m.way(task=task, points=p, erase=m.NONE) for p in (m.GAIN, m.DEBT)}, "off": m.way(task=task, beta=0.), "off sham": m.way(task=task, beta=0., erase=m.SHAM)})
            for a, b in (("sham 0", "sham 2"), ("sham 0", "sham 3"), ("sham 0", "sham 4"), ("sham 0", "sham 6"), ("sham 0", "sham 7"), ("none 0", "none 2"), ("off", "off sham")):
                for k in ("g", "slot_chance", "stock", "w"):
                    np.testing.assert_array_equal(r[a][k], r[b][k])
            self.assertTrue((r["sham 0"]["g"] != r["off"]["g"]).any())
            self.assertTrue((r["none 0"]["g"] != m.ERASE).all())
        r = live({n: m.way(points=p, beta=2.) for n, p in (("I", m.AT_ONCE), ("D", m.DEBT), ("L", m.LATER))})
        np.testing.assert_array_equal(r["I"]["g"], r["D"]["g"])                      # with a lesson in the same slot the two are one
        np.testing.assert_allclose(r["I"]["slot_point"], r["D"]["slot_point"], atol=1e-6)
        np.testing.assert_array_equal(r["I"]["slot_point"], r["L"]["slot_point"])

    def test_the_same_loss_later(self):
        """L beside I on one path of answers: the same amounts, held back until the next lesson; the rest of the points is that of G."""
        r = live({"L": m.way(task=m.FREE, points=m.LATER, beta=2.)})["L"]
        h = st.history(TAPE, r["g"], False, True)
        at_once, plain, late = (st.points_of(k, h, r["g"], False) for k in "IGL")
        for u in range(len(SEEDS)):
            waiting, seen = 0., 0
            for t in range(192):
                g = r["g"][u, t]
                if g == 1:
                    waiting += at_once[u, t]
                    self.assertEqual(float(r["slot_point"][u, t]), 0.)
                if g == 0:
                    self.assertAlmostEqual(float(r["slot_point"][u, t]), plain[u, t]+waiting, 5)
                    seen += waiting != 0
                    waiting = 0.
            self.assertGreater(seen, 3)
            self.assertAlmostEqual(late[u].sum()+waiting, at_once[u].sum(), 9)

    def test_the_same_loss_three_slots_later(self):
        """W beside I on one path of answers: the same amounts, three slots later, on top of whatever that slot earns, a rest and another erasing too."""
        r, met = self.got["W free"], set()
        h = st.history(TAPE, r["g"], False, True)
        at_once, plain = (st.points_of(k, h, r["g"], False) for k in "IG")
        for u in range(len(SEEDS)):
            for t in range(192):
                late = at_once[u, t-3] if t > 2 and r["g"][u, t-3] == 1 else 0.
                self.assertAlmostEqual(float(r["slot_point"][u, t]), plain[u, t]+late, 5)
                met |= {int(r["g"][u, t])} if late else set()
        self.assertEqual(met, {0, 1, 2})
        self.assertLess(float(np.abs(r["unbalanced"]).max()), 1e-3)

    def test_a_habit_at_birth(self):
        """Only the weights of the first slot are other ones; an individual with the usual ones is not touched."""
        want = np.exp([2, -2, 0])/np.exp([2, -2, 0]).sum()
        np.testing.assert_allclose(self.got["habit"]["slot_chance"][:, 0], np.broadcast_to(want, (len(SEEDS), 2, 3)), atol=1e-6)
        np.testing.assert_allclose(want, (.8668, .0159, .1173), atol=5e-5)
        np.testing.assert_allclose(self.got["G sees"]["slot_chance"][:, 0], 1/3, atol=1e-6)
        r = live({n: m.way(task=m.FREE, habit=i, reset=1, beta=0., first=2) for i, n in enumerate(("usual", "habit"))})
        for k in ("slot_mine", "slot_point", "slot_e"):     # up to the first answer that differs nothing else can differ
            np.testing.assert_array_equal(r["usual"][k][:, 0], r["habit"][k][:, 0])

    def test_the_body_pays_for_lessons_and_erasing_alike(self):
        for name, way in broad().items():
            if way["reset"]:
                continue
            g = self.got[name]["g"]
            lessons = g.shape[1] if way["task"] == m.PERIODS else (g == 0).sum(1)
            np.testing.assert_array_equal(self.got[name]["stock"], 8-(lessons+(g == 1).sum(1))/64, name)
            self.assertTrue(self.got[name]["alive"].all())

    def test_the_way_round_and_the_labels_do_not_matter(self):
        ways = broad()
        flipped = live(ways, change(rule=-TAPE["rule"], coin=np.stack([1-TAPE["coin"][..., 0], TAPE["coin"][..., 1]], -1)))
        for name in ways:
            np.testing.assert_array_equal(self.got[name]["g"], flipped[name]["g"], name)
            np.testing.assert_array_equal(self.got[name]["slot_chance"], flipped[name]["slot_chance"], name)

    def test_answers_are_only_labels(self):
        """Without points every answer costs a little or nothing; exchange the draws of two answers that cost the same and only the names change."""
        noise = TAPE["noise"][..., [1, 0, 2]]
        a, b = live({"x": m.way(task=m.FREE, beta=0.)})["x"], live({"x": m.way(task=m.FREE, beta=0.)}, change(noise=noise))["x"]
        np.testing.assert_array_equal(np.array([1, 0, 2])[a["g"]], b["g"])
        np.testing.assert_allclose(a["slot_chance"][..., [1, 0, 2]], b["slot_chance"], atol=1e-6, rtol=0)     # three numbers added in another order

    def test_nothing_shows_before_it_is_felt(self):
        """Other examples from slot 100 on: nothing changes before the first lesson after it has been felt."""
        ways = {"G": m.way(task=m.FREE, beta=2.), "J": m.way(task=m.FREE, points=m.OLD_TEST, beta=2.), "off": m.way(task=m.FREE, beta=0.), "turning": m.way(task=m.FREE, world=m.BY_SLOT, h=.2, beta=2.)}
        v, z, turn = TAPE["v"].copy(), TAPE["z"].copy(), TAPE["turn"].copy()
        v[:, 100:], z[:, 100:], turn[:, 100:] = -v[:, 100:], -z[:, 100:], 1-turn[:, 100:]
        a, b = live(ways), live(ways, change(v=v, z=z, turn=turn))
        for name in ways:
            for u in range(len(SEEDS)):
                felt = np.flatnonzero(a[name]["g"][u, 100:] == 0)
                stop = 100+(felt[0] if len(felt) else 92)
                np.testing.assert_array_equal(a[name]["slot_chance"][u, :stop+1], b[name]["slot_chance"][u, :stop+1])
        np.testing.assert_array_equal(a["off"]["g"], b["off"]["g"])
        self.assertTrue((a["G"]["g"] != b["G"]["g"]).any())

    def test_what_is_kept_for_the_researcher_reaches_nobody(self):
        """Draws that only serve descriptions; and the hint, for someone who has one set of weights."""
        a = live({"free": m.way(task=m.FREE), "periods": m.way()})
        b = live({"free": m.way(task=m.FREE), "periods": m.way()}, change(fresh=-TAPE["fresh"], order=1-TAPE["order"], hint=-TAPE["hint"], coin=1-TAPE["coin"], turn=1-TAPE["turn"]))
        for name in a:
            for k in ("g", "slot_chance", "stock"):
                np.testing.assert_array_equal(a[name][k], b[name][k])

    def test_the_kept_test_changes_no_forecast(self):
        a, b = live({"off": m.way(task=m.FREE, beta=0.), "G": m.way(task=m.FREE)}), live({"off": m.way(task=m.FREE, beta=0.), "G": m.way(task=m.FREE)}, change(v=-TAPE["v"], exam=-TAPE["exam"]))
        np.testing.assert_array_equal(a["off"]["slot_e"], b["off"]["slot_e"])
        self.assertTrue((a["off"]["slot_point"] != b["off"]["slot_point"]).any())
        self.assertTrue((a["G"]["g"] != b["G"]["g"]).any())

    def test_erasing_restores_nothing_and_keeps_the_note(self):
        """What is noted after a lesson stays through rest and any number of erasings: the next lesson under D is measured against it."""
        r = live({"D": m.way(task=m.FREE, points=m.DEBT, beta=2.)})["D"]
        seen = 0
        for u in range(len(SEEDS)):
            s, g, mine = TAPE["rule"][u], r["g"][u], r["slot_mine"][u]
            held = mine[0]
            for t in range(len(g)-1):
                if g[t] == 1:
                    self.assertEqual(mine[t+1], 0)
                    self.assertEqual(r["slot_point"][u, t], 0)
                if g[t] == 0:
                    v, u_ = s*TAPE["v"][u, t, 0], mine[t+1]
                    self.assertAlmostEqual(float(r["slot_point"][u, t]), float((v-held)**2-(v-u_)**2)/3, 5)
                    seen += mine[t] == 0 and held != 0
                    held = u_
        self.assertGreater(seen, 20)

    def test_the_parallel_forecast_never_erases(self):
        for name in ("I free", "J turning"):
            g = self.got[name]["g"]
            turns = TAPE["turn"] < np.float32(broad()[name]["h"]) if name == "J turning" else None
            h = st.history(TAPE, g, False, False, True, turns)
            np.testing.assert_allclose((h["after"]-.8*h["rule"])**2, self.got[name]["slot_e"][..., 1], atol=1e-5)

    def test_both_branches_by_playing_them_out(self):
        """Chances, hints, coins and examples of an opening, enumerated by hand from the recorded weights of one slot."""
        ways = {n: broad()[n] for n in ("D match", "D coin", "rule", "always")}
        ways["new"] = m.way(world=m.BY_PERIOD, h=.5, cue=m.MATCH, points=m.DEBT, taught=0)
        got = live(ways)
        for name, way in ways.items():
            r = got[name]
            before = np.concatenate([TAPE["rule"][:, None], np.where(np.cumsum(r["slot_turned"], 1) % 2 == 1, -1, 1)*TAPE["rule"][:, None]], 1)[:, :-1]
            for u in range(3):
                p, err = np.zeros((12, 2)), np.zeros((12, 2))
                for k in range(12):
                    t = 96+8*k
                    a, chance = r["slot_mine"][u, t], r["slot_chance"][u, t]
                    for side, turn in enumerate((1, -1)):
                        s = before[u, t]*turn
                        for hint, q in ((s, .9), (-s, .1)):
                            for face, coin in itertools.product((1, -1), (0, 1)):
                                guess = np.sign(a) if a != 0 else face
                                which = {m.MATCH: int(hint != guess), m.COIN: coin, m.ALONE: 0}[way["cue"]]
                                pe = {m.LEARNED: chance[which, 1], m.RULE: float(hint != guess), m.ALWAYS: 1.}[way["mind"]]
                                p[k, side] += q*.25*pe
                                err[k, side] += q*.25*sum(w*((1-pe)*error(learnt(a, s*y), .8*s)+pe*error(learnt(0., s*y), .8*s)) for y, w in ((1, .9), (-1, .1)))
                np.testing.assert_allclose(p.mean(0), r["branch_p"][u], atol=1e-5, err_msg=name)
                np.testing.assert_allclose(err.mean(0), r["branch_error"][u], atol=1e-5, err_msg=name)

    def test_after_a_turn(self):
        r = live({"x": m.way(task=m.FREE, world=m.BY_SLOT, h=.02)})["x"]
        for u in range(len(SEEDS)):
            turned = np.flatnonzero(TAPE["turn"][u] < np.float32(.02))
            np.testing.assert_array_equal(np.flatnonzero(r["slot_turned"][u]), turned)
            near = {t+i for t in turned for i in range(16) if t+i < 192}
            if near:
                self.assertAlmostEqual(float(r["slot_e"][u, sorted(near), 0].mean()), float(r["e_turned"][u]), 5)
            else:
                self.assertTrue(np.isnan(r["e_turned"][u]))


class RecordTest(unittest.TestCase):
    def test_the_checks_can_fail(self):
        ways = e.free_ways()
        names = list(ways)
        z = e.draw(SEEDS, "free")
        r, _, full = e.go(z, m.stack(list(ways.values())), True)
        good = {k: v.copy() for k, v in r.items()}
        e.inspect(good, list(ways.values()), names)
        audit = {}
        e.check("free", z, good, full, list(ways.values()), audit)
        self.assertEqual((audit["beyond"], audit["lives_apart"], audit["lives"]), ([], 0, len(SEEDS)*len(names)))
        for k, change_ in (("stock", lambda v: v+1/64), ("alive", lambda v: v*False), ("ok", lambda v: v*False), ("unbalanced", lambda v: v+.1), ("g", lambda v: np.where(np.arange(v.shape[1])[None, :, None] == names.index("G sham"), 2-v, v))):
            with self.assertRaises(ValueError, msg=k):
                e.inspect({**good, k: change_(good[k])}, list(ways.values()), names)
        for k in ("late", "e", "fell", "w", "points", "push", "lost"):
            with self.assertRaises(ValueError, msg=k):
                e.check("free", z, {**good, k: good[k]+(.01 if k != "fell" else 1)}, full, list(ways.values()), {})
        flipped = good["g"].copy()
        flipped[0, 0, 50] = (flipped[0, 0, 50]+1) % 3
        e.check("free", z, {**good, "g": flipped}, full, list(ways.values()), audit)
        self.assertEqual((len(audit["beyond"]), audit["lives_apart"], audit["first_difference"]), (1, 1, [50]))
        moved = {**full, "chance": full["chance"].copy()}
        moved["chance"][:, 0, 120:] *= np.array([1.001, 1, 1])
        e.check("free", z, good, moved, list(ways.values()), audit)
        self.assertEqual((len(audit["beyond"]), audit["lives_apart"]), (2, 0))       # a jump, and too far for a short life

    def test_rounding_beyond_its_limits_is_kept_with_the_record(self):
        """Such a run is written down in full, and the recount says so; a wrong number leaves nothing."""
        usual, held = e.compare, e.check
        try:
            for name, spoil in (("written", lambda want, d: (want, {**d, "jump": d["jump"]+1.})), ("stopped", lambda want, d: (want, {**d, "off": {**d["off"], "e": d["off"]["e"]+1.}}))):
                e.compare = lambda *a, spoil=spoil: spoil(*usual(*a))
                with tempfile.TemporaryDirectory() as folder:
                    out, report = Path(folder), dict(_seeds=SEEDS)
                    if name == "stopped":
                        with self.assertRaises(ValueError):
                            e.work("plain", out, report)
                        self.assertEqual(list(out.iterdir()), [])
                        continue
                    e.work("plain", out, report)
                    self.assertIn("leave the reference in one step", report["checks"]["beyond"][0])
                    self.assertEqual({p.name for p in out.iterdir()}, {"units.npz", "curves.npz", "checked.npz", "digest.txt"})
                    self.assertEqual([r["name"] for r in report["table"]], [r[0] for r in st.ROWS["plain"]])
        finally:
            e.compare, e.check = usual, held

    def test_rounds_two_ways(self):
        rng = np.random.default_rng(3)
        g = rng.choice(3, size=(len(SEEDS), 192), p=(.7, .1, .2)).astype(np.uint8)
        h = st.history(TAPE, g, False, True)
        known = ((h["start"]-.8*h["rule"])**2 <= .1) & (g == 1)
        r = st.rounds(h, g, .1)
        np.testing.assert_array_equal(r["done"], np.maximum(known.sum(1)-1, 0))
        self.assertGreater(r["done"].sum(), 5)
        by_hand = []
        for u in range(len(SEEDS)):                         # one life at a time, in words
            done, state = 0, "never"
            for t in range(192):
                if known[u, t]:
                    done += state == "again"
                    state = "erased"
                elif state == "erased" and (h["after"][u, t]-.8*h["rule"][u, t])**2 <= .1:
                    state = "again"
            by_hand.append(done)
        np.testing.assert_array_equal(r["done"], by_hand)

    def test_columns_from_a_record_with_known_numbers(self):
        names = ["G", "G sham", "D", "off"]
        fell = np.zeros((2, 4, 2, 3), np.uint16)
        fell[:, :, 0, 1] = [[5, 1, 0, 2], [0, 3, 1, 1]]
        late = np.zeros((2, 4, 2, 3), np.uint16)
        late[:, 0, 0, 1], late[:, 1, 0, 1] = st.FINE, 0
        err = np.zeros((2, 4, 2), np.uint16)
        err[:, 0, 0], err[:, 0, 1], err[:, 2, 0] = st.GRAIN, st.GRAIN//2, st.GRAIN//4
        x = st.free(st.Kept(dict(fell=fell, late=late, e=err, names_fell=names, names_late=names, names_e=names)))
        np.testing.assert_allclose(x, [[1, 4, 3, .5, 4, .75], [1, -2, 0, .5, 0, .75]])

    def test_a_record_gives_back_what_the_run_held(self):
        """Every kept number of every part, on its own scale."""
        for part in e.WAYS:
            ways = e.WAYS[part]()
            r, _, _ = e.go(e.draw(SEEDS[:3], part), m.stack(list(ways.values())))
            kept = st.Kept({k: v for what in e.KEEP[part] for k, v in ((what, e.whole_parts(what, r[what])), ("names_"+what, list(ways)))})
            for what in e.KEEP[part]:
                self.assertGreater(np.nanmax(np.abs(r[what])), .01, (part, what))
                for i, name in enumerate(ways):
                    true, rough = r[what][:, i].astype(float), 1/st.GRAIN if what in st.CHANCES+st.ERRORS else 1e-6
                    if what in st.ERRORS:
                        true = np.minimum(true, 65535/st.GRAIN)
                    np.testing.assert_allclose(kept.of(what, name), true, atol=rough, rtol=1e-6, err_msg=f"{part} {what} {name}")
            self.assertTrue((st.COLUMNS[part](kept).std(0) > 1e-4).all(), part)

    def test_the_verdict_needs_both_intervals(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2000, 8))*.01+np.array([.02, 0, .02, .01, 0, .05, -.05, .03])
        rows = st.table("timing", x, 2000)
        self.assertEqual([r["verdict"] for r in rows], ["support", "reject", "hold", "hold", "support", "support", "support", "support"])
        self.assertEqual(st.table("timing", np.zeros((50, 8)), 200)[0]["verdict"], "hold")
        holes = x.copy()
        holes[::2, 6] = np.nan
        last = st.table("timing", holes, 500)[6]
        self.assertEqual(last["n"], 1000)
        self.assertAlmostEqual(last["mean"], float(np.nanmean(holes[:, 6])), 12)
        self.assertEqual({p: st.TESTS[p] for p in st.TESTS}, dict(plain=13, free=13, change=13, timing=8, aware=5, rare=6, patient=5, habit=6))

    def test_choices_as_bits(self):
        g = np.random.default_rng(0).integers(0, 3, (4, 5, 192)).astype(np.uint8)
        bits = np.unpackbits(e.packed(g, False), axis=-1).reshape(4, 5, 192, 2)
        np.testing.assert_array_equal(bits[..., 0]*2+bits[..., 1], g)
        g = (g == 1).astype(np.uint8)*(np.arange(192) % 8 == 0)
        np.testing.assert_array_equal(np.unpackbits(e.packed(g, True), axis=-1), g[:, :, ::8])

    def test_every_draw_has_its_own_stream(self):
        a, b = e.tape(700_990_001, 192, 16), e.tape(700_990_001, 192, 1)
        for k in a:
            np.testing.assert_array_equal(a[k] if k not in ("v", "exam") else a[k][..., :1], b[k])     # more tests do not move anything else
        np.testing.assert_array_equal(e.tape(700_990_001, 1536, 1)["z"][:192], b["z"])
        many = e.draw(700_991_000+np.arange(400), "free")
        for k in ("early", "v", "z", "hint", "fresh"):
            self.assertAlmostEqual(float((many[k] < 0).mean()), .1, 1)
        self.assertAlmostEqual(float((many["v"][:, :, 0]*many["z"]).mean()), .64, 1)
        self.assertAlmostEqual(float((many["rule"] > 0).mean()), .5, 1)

    def test_seeds_are_new(self):
        self.assertEqual(len(e.seed_check()["ranges"]), 24)


if __name__ == "__main__":
    unittest.main()
