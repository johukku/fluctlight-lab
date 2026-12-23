"""Prespecified scores, intervals and stopping rules for experiment 19. Float64 NumPy only."""
import math

import numpy as np

from fluctlight.nutrient_stats import require, stats

ARMS = ("predict", "cut", "swap", "update", "recent", "against", "point", "place", "on", "off")
RIVALS = ("update", "recent", "against", "cut")
TINY, GOAL, MIN_USABLE = .001, .20, .25


def chance(weights):
    """Gate probabilities read from stored weights, independent of the model's softmax."""
    w = np.asarray(weights, float)[..., :3]
    e = np.exp(w - w.max(-1, keepdims=True))
    return e/e.sum(-1, keepdims=True)


def advantage(p_on, p_off, cue):
    """ON minus OFF probability of the rich meal in the world shown by cue."""
    return ((p_on - p_off)*(1 + cue)/2).sum(1)


def score(delta, plus, minus):
    return np.where(np.abs(delta) >= TINY, np.sign(delta)*(plus - minus), 0.)


def half_width(n, spread, tail):
    """One-sided Hoeffding bound for a mean of n independent values within an interval of length spread."""
    return spread*math.sqrt(math.log(1/tail)/(2*n))


def evaluate(fork, cue, ready=None):
    """All paired quantities. fork holds arrays with a leading pair axis."""
    n = len(cue)
    ready = np.ones(n, bool) if ready is None else ready
    p = chance(fork["real"]["life"]["weights"])             # pair, on/off, gate
    delta = advantage(p[:, 0], p[:, 1], cue)
    np.testing.assert_allclose(advantage(p[:, 0], p[:, 1], -cue), -delta, atol=1e-12, rtol=0)
    body = np.maximum(0., 1. - fork["real"]["end_body"].astype(float)/10.)**2   # pair, on/off, gate, rich/poor
    require((body[ready][..., 0] < body[ready][..., 1]).all(), "rich food must reduce the deficit")
    require(np.array_equal(body[:, 0], body[:, 1]), "branches must share their endpoints")
    cost = []
    for sign in (1, -1):
        rich = ((1 + sign*cue)/2)[:, None]
        cost.append((p*(rich*body[..., 0] + (1-rich)*body[..., 1])).sum(2))
    cost = np.stack(cost, 1)                                 # pair, world, on/off
    out = dict(delta=np.where(ready, delta, 0.), usable=ready & (np.abs(delta) >= TINY), p=p, cost=cost)
    i = np.arange(n)
    fixed = cost.mean(1)                                     # always ON, always OFF
    np.testing.assert_allclose(fixed[ready, 0], fixed[ready, 1], atol=1e-12, rtol=0)
    for a, name in enumerate(ARMS):
        c = fork["choice"][:, :, a]
        out[name+"_plus"], out[name+"_minus"] = c[:, 0], c[:, 1]
        out[name+"_score"] = np.where(ready, score(delta, c[:, 0], c[:, 1]), 0.)
        mean = (cost[i, 0, 1-c[:, 0]] + cost[i, 1, 1-c[:, 1]])/2
        out[name+"_gain"] = np.where(ready, fixed[:, 0] - mean, 0.)
        real = np.maximum(0., 1. - fork["real"]["room"]["body"].astype(float)/10.)**2     # pair, on/off, world
        out[name+"_lived"] = np.where(ready, (real[i, 1-c[:, 0], 0] + real[i, 1-c[:, 1], 1])/2, 0.)
        out[name+"_plus_right"] = out["usable"] & (c[:, 0] == (delta > 0))
        out[name+"_minus_right"] = out["usable"] & (c[:, 1] == (delta < 0))
    plain, guess = (fork["view"][k][:, 0].astype(float) for k in ("plain", "guess"))
    out["error"] = (((guess-p[:, 0])**2).mean(1) + ((plain-p[:, 1])**2).mean(1))/2
    out["error_plain"] = (((plain-p[:, 0])**2).mean(1) + ((plain-p[:, 1])**2).mean(1))/2
    out["guessed"] = advantage(guess, plain, cue)
    return out


def interval(x, spread, tail):
    s = stats(x)
    h = half_width(len(x), spread, tail)
    return dict(**s, half=h, lower=s["mean"]-h, upper=s["mean"]+h, constant=bool(np.ptp(x) == 0))


def verdict(lower, upper):
    return "support" if lower > GOAL else "reject" if upper <= GOAL else "hold"


def judge(v):
    primary = interval(v["predict_score"], 2, .025)
    primary["verdict"] = verdict(primary["lower"], primary["upper"])
    rivals = {k: interval(v["predict_score"] - v[k+"_score"], 4, .05/4) for k in RIVALS}
    beats = {k: r["lower"] > 0 for k, r in rivals.items()}
    gain = stats(v["predict_gain"])
    h = 1.959963984540054*gain["sd"]/math.sqrt(gain["n"])
    use = v["usable"]
    right = np.sign(v["guessed"][use]) == np.sign(v["delta"][use])
    improvement = v["error_plain"] - v["error"]
    return dict(
        primary=primary, rivals=rivals, beats=beats,
        beats_all=primary["verdict"] == "support" and all(beats.values()),
        gain=dict(**gain, normal95=[gain["mean"]-h, gain["mean"]+h],
                  hoeffding=half_width(gain["n"], .02, .025), positive_mean=gain["mean"] > 0),
        error=dict(model=stats(v["error"]), plain=stats(v["error_plain"]), improvement=stats(improvement),
                   ratio=float(v["error"].mean()/v["error_plain"].mean()),
                   improved=bool(improvement.mean() > 0)),
        direction=dict(right=int(right.sum()), n=int(use.sum())),
        usable=dict(count=int(use.sum()), fraction=float(use.mean())),
        delta=stats(v["delta"]), size=stats(np.abs(v["delta"])),
        arms={k: dict(score=stats(v[k+"_score"]), half=half_width(len(v["delta"]), 2, .025),
                      gain=stats(v[k+"_gain"]), lived=stats(v[k+"_lived"]),
                      plus_right=int(v[k+"_plus_right"].sum()), minus_right=int(v[k+"_minus_right"].sum()),
                      same_both=int((v[k+"_plus"] == v[k+"_minus"]).sum())) for k in ARMS},
        split=dict(pairs=int(((v["predict_plus"] != v["update_plus"]) & use).sum()),
                   predict_right=int(((v["predict_plus"] != v["update_plus"]) & v["predict_plus_right"]).sum())))


def frequencies(fork, p, cue, lot, ready=None):
    """Realised gates and rich meals against their probabilities, one z per branch and event."""
    keep = np.ones(len(cue), bool) if ready is None else ready
    out = {}
    for a, name in enumerate(("on", "off")):
        gate = fork["real"]["room"]["gate"][keep, a, 0]
        q = p[keep, a]
        for g in range(3):
            out[f"{name}_gate{g}"] = _z(gate == g, q[:, g])
        rich = (1 + cue[keep])/2
        got = np.take_along_axis(cue[keep], gate[:, None], 1)[:, 0]
        got = np.where(got == 0, lot[keep] == 1, got > 0)
        out[f"{name}_rich"] = _z(got, (q*rich).sum(1))
    return out


def _z(event, q):
    return dict(observed=float(event.mean()), expected=float(q.mean()),
                z=float((event - q).sum()/math.sqrt((q*(1-q)).sum())))


def proceed(usable):
    """The only development result allowed to stop the confirmation."""
    return float(np.mean(usable)) >= MIN_USABLE


def exemplars(x):
    picks = [0]
    for mask in (x > 0, x < 0, x == 0):
        picks += np.flatnonzero(mask)[:1].tolist()
    return list(dict.fromkeys(picks))
