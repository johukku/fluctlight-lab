"""Second count of experiments 21, 21B and 21C from the saved records alone. NumPy only; imports no experiment code.

--replay N also rebuilds N evenly spaced blocks of each part from their seeds (needs JAX and a GPU) and compares the
SHA-256 of every action, meal and end state with the archived digest.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STAY = 1/((1/.1928-1.6)/.2-2)                                # world C: chance that a settled state ends


def z(tests):
    return NormalDist().inv_cdf(1-.025/tests)


def interval(x, tests, limit=None):
    x = np.asarray(x, float)
    m, s = float(x.sum()/len(x)), float(np.sqrt(((x-x.sum()/len(x))**2).sum()/(len(x)-1)/len(x)))
    r = dict(mean=m, lower=m-z(tests)*s, upper=m+z(tests)*s)
    if limit is not None:
        r["verdict"] = "support" if r["lower"] > limit else "reject" if r["upper"] < limit else "hold"
    return r


def agree(mine, theirs):
    for k, v in mine.items():
        if k == "verdict":
            assert v == theirs[k], (theirs, mine)
        else:
            assert abs(v-theirs[k]) < 1e-7*max(1, abs(v)), (k, v, theirs)
    print(f"  {theirs['name']}: {mine['mean']:+.5f} [{mine['lower']:+.5f}, {mine['upper']:+.5f}] {mine.get('verdict', '')}")


def load(d):
    s = json.loads((d/"summary.json").read_text())
    with np.load(d/"units.npz") as f:
        a = {k: f[k] for k in f.files}
    assert s["status"] == "ok" and np.array_equal(a["seed"], s["seed_base"]+np.arange(s["units"]))
    print(f"{s['exp_id']} {s['git_commit'][:7]} units {s['units']}")
    return a, s


def words(x):
    """Every record as text, oldest first: p, m or . for a period that told nothing."""
    return ["".join(".pm"[v] for v in r) for r in x.reshape(-1, x.shape[-1]).tolist()]


def shape(tail):
    """'one', 'two' or None for the last four letters."""
    a, b, c, d = tail.rjust(4, ".")
    if "." not in b+c+d and b == c != d:
        return "one"
    if "." not in tail and a == b != c == d:
        return "two"
    return None


def count(record):
    got = dict(one=0, two=0)
    for t in range(3, len(record)):
        kind, now = shape(record[max(0, t-4):t]), record[t]
        if kind and now != ".":
            got[kind] += 1 if now != record[t-1] else -1    # both shapes: going back means leaving the newest sign
    return got["one"], got["two"]


def look(late, one, two):
    known = late.replace(".", "")
    if not known:
        return 0
    s = dict(p=1, m=-1)[known[-1]]
    vote = dict(one=one, two=two).get(shape(late[-4:]), 0)
    return -s if vote > 0 else s


def told(late, world, memo={}):
    """P(next is +) by listing every hidden story of eight periods that shows these letters."""
    if (late, world) in memo:
        return memo[late, world]
    if world == 0:
        go = {b: {b: .98, -b: .02} for b in (1, -1)}
        first, plus = {1: .5, -1: .5}, {1: .9, -1: .1}
    elif world == 1:
        go = {b: {b: 1-.1928, -b: .1928} for b in (1, -1)}
        first, plus = {1: .5, -1: .5}, {1: 1., -1: 0.}
    else:                                                    # (sign, age): two periods at least, over in .8 after two
        go = {(b, k): e for b in (1, -1) for k, e in enumerate((
            {(b, 1): 1.}, {(-b, 0): .8, (b, 2): .2}, {(-b, 0): STAY, (b, 2): 1-STAY}))}
        first = {(b, k): v for b in (1, -1) for k, v in enumerate((1, 1, .2/STAY))}
        first = {h: v/sum(first.values()) for h, v in first.items()}
        plus = {(b, k): float(b > 0) for b in (1, -1) for k in range(3)}

    def tell(h, i):
        """(chance of the letters from i on, and that together with + afterwards) from hidden state h."""
        here = plus[h] if late[i] == "p" else 1-plus[h]
        if not here:
            return 0., 0.
        ways = [(q, *(tell(j, i+1) if i+1 < len(late) else (1., plus[j]))) for j, q in go[h].items()]
        return here*sum(q*u for q, u, _ in ways), here*sum(q*v for q, _, v in ways)
    whole = [(p, *tell(h, 0)) for h, p in first.items()]
    memo[late, world] = sum(p*v for p, _, v in whole)/sum(p*u for p, u, _ in whole)
    return memo[late, world]


def act(way, guess, coin):
    s = np.asarray(way)*guess
    return np.where(s == 0, coin, s > 0).astype(int)


def token(d):
    a, s = load(d)
    n, f = s["units"], s["futures"]
    raw = (d/"decisions.npz").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == s["decisions"]["sha256"]
    with np.load(d/"decisions.npz") as z_:
        c = {k: z_[k] for k in z_.files}
    assert all(np.array_equal(a[k], c[k]) for k in a if k in c)
    print("  the decisions file is the one that was written before any future")
    life, late = words(a["seen"][:, :, :32]), words(a["seen"][:, :, 32:])
    real = words(a["true"][:, :, 32:])
    t = np.array([count(r) for r in life]).reshape(n, 3, 2)
    assert np.array_equal(t, a["tokens"])
    p = np.array([told(r, i % 3) for i, r in enumerate(real)]).reshape(n, 3)
    assert np.abs(p-a["chance"]).max() < 1e-12
    live = a["alive"][:, :, 31]
    lent = t.copy()
    lent[:, 0], lent[:, 1], lent[:, 2] = (np.where(live[:, j, None], t[:, j], t[:, i]) for i, j in ((0, 1), (1, 0), (2, 0)))
    guess = {}
    for name, u in dict(two_tokens=t, one_token=t*[1, 0], newest=0*t, exchanged=lent, fixed_change_hold=0*t+[-1, 1],
                        fixed_hold_hold=0*t+[1, 1], fixed_hold_change=0*t+[1, -1]).items():
        guess[name] = np.array([look(r, *u.reshape(-1, 2)[i]) for i, r in enumerate(late)]).reshape(n, 3)
    whole = a["seen"].astype(float)
    for r in np.arange(21)/20:
        v = np.zeros((n, 3))
        for k in range(40):                                  # one leaky counter, period after period
            v = r*v+whole[:, :, k]
        guess[f"forget{r:.2f}"] = np.where(np.abs(v) < 1e-9, guess["newest"], np.sign(v)).astype(int)
    x = a["seen"][:, :, :32]
    both = (x[..., 1:] != 0) & (x[..., :-1] != 0)
    rate = ((x[..., 1:]*x[..., :-1]) < 0).sum(-1)/np.maximum(both.sum(-1), 1)
    for r in (.05, .1, .15, .2, .25, .3, .35, .4, .45, .5):
        for side, on in (("over", rate > r), ("under", rate < r)):
            for how, other in (("flip", -guess["newest"]), ("hold", guess["fixed_hold_change"])):
                guess[f"rate_{side}{r:.2f}_{how}"] = np.where(on, other, guess["newest"])
    way = np.sign(np.where(np.abs(a["delta"]) > 1e-7, a["delta"], 0))
    coin = a["coin"][:, None]
    mine = {k: act(way, v, coin) for k, v in guess.items()}
    mine.update(on=np.ones((n, 3), int), off=np.zeros((n, 3), int), short=act(way, 1, coin), reverse=act(way, -1, coin))
    checked = [k for k in mine if "act_"+k in c]
    assert len(checked) == len(mine) and all(np.array_equal(mine[k], c["act_"+k]) for k in checked)
    print(f"  {len(checked)} rules, tokens and true chances recomputed for every unit: no difference")
    for i, k in enumerate(s["best_simple"]):
        assert np.array_equal(c["act_"+k], a["act_simple"][..., i])
    food = a["food"]/8/f                                     # [unit, state, (on, off), (+, -)]
    def meal(states, chance, choice):
        q = chance[..., None]*food[:, states][..., 0]+(1-chance[..., None])*food[:, states][..., 1]
        return np.where(choice == 1, q[..., 0], q[..., 1])
    home = {k[4:]: meal([0, 1, 2], p, v) for k, v in c.items() if k.startswith("act_") and k != "act_m"}
    for k, v in home.items():
        assert abs((v-home["newest"]).sum()/3/n-s["rules"][k]["over_newest"]["mean"]) < 1e-9, k
    print(f"  food over 'newest' recounted for all {len(home)} rules")
    if s["stage"] != "confirm":
        simple = [k for k in home if k not in ("two_tokens", "one_token", "exchanged", "exchanged_AC", "neighbour", "shadow", "reader",
                                               "world_known", "blank") and not k.startswith("table")]
        for m, k in zip((2, 3), s["best_simple"]):
            assert home[k][:, :m].mean() >= max(home[j][:, :m].mean() for j in simple)-1e-12, k
    # M: the receiver reads tokens of A, B and C after four runs of eight
    runs = ("pppppppm", "mmmmmmmp", "ppppppmm", "mmmmmmpp")
    old, ok = np.array([1, -1, 1, -1]), live[:, :, None] & a["ready_m"][:, None]
    seen = words(a["seen_m"])
    g = np.array([[[look(seen[4*i+e], *t[i, w]) for e in range(4)] for w in range(3)] for i in range(n)])
    way = np.sign(np.where(np.abs(a["delta_m"]) > 1e-7, a["delta_m"], 0))
    m = act(way[:, None], g, a["coin"][:, None, None])
    assert np.array_equal(g, a["guess_m"]) and np.array_equal(m, a["act_m"])
    keep = np.where(ok, np.where(g == 0, .5, g == old), .5)
    q = np.array([[told(r, w) for r in runs] for w in range(3)])
    y = np.stack([[meal([3+e], np.full((n, 1), q[w, e]), np.full((n, 1), k))[:, 0] for e in (0, 1)] for w in (0, 1) for k in (0, 1)])
    y = y.reshape(2, 2, 2, n)                                # [world, action, ending, unit]
    pair = (ok[:, 0, :2] & ok[:, 1, :2]).T
    fit = sum(np.where(m[:, w, :2].T == 1, y[w, 1], y[w, 0]) for w in (0, 1))/2
    common = y.sum(0)/2                                      # [action, ending, unit]
    left = np.array([1-.08*(1-(.8*.9)**(2*h))/(1-.72) for h in range(64)])       # share of a step left after h rooms
    stay, turn = left.sum(), 2-left.sum()
    plan = sum(q[w, :2]*stay+(1-q[w, :2])*turn for w in (0, 1))*np.where(a["ready_m"][:, :2], a["delta_m"][:, :2], 0) > 0
    beforehand = np.where(plan.T, common[1], common[0])
    v = {k: home[k] for k in ("two_tokens", "one_token", "exchanged")}
    best = [home[k] for k in s["best_simple"]]
    cols = [keep[:, 0, :2].mean(1), 1-keep[:, 1, :2].mean(1), 1-keep[:, 0, 2:].mean(1), 1-keep[:, 1, 2:].mean(1),
            np.where(pair, fit-common.max(0), 0).mean(0), (v["two_tokens"]-best[0])[:, :2].mean(1),
            (v["two_tokens"]-v["exchanged"])[:, :2].mean(1), (v["two_tokens"]-v["one_token"])[:, :2].mean(1)]
    for x, r in zip(cols, s["main"]):
        agree(interval(x, 8, r["limit"]), r)
    more = [1-keep[:, 2, :2].mean(1), keep[:, 2, 2:].mean(1), (v["two_tokens"]-v["one_token"]).mean(1), (v["two_tokens"]-best[1]).mean(1),
            np.where(pair, fit-beforehand, 0).mean(0)]
    for x, r in zip(more, s["B"]):
        agree(interval(x, 6, r["limit"]), r)
    true = np.array([look(r, *count(u)) for r, u in zip(real, words(a["true"][:, :, :32]))]).reshape(n, 3)
    top, low = ((true == guess["two_tokens"]) & a["ready"]).sum(1), a["ready"].sum(1)
    r = top.sum()/low.sum()
    half = z(6)*np.std((top-r*low)/low.mean(), ddof=1)/np.sqrt(n)
    assert abs(s["B"][5]["value"]-r) < 1e-9 and abs(s["B"][5]["lower"]-(r-half)) < 1e-7
    print(f"  own guess = guess from the true signs: {r:.5f} [{r-half:.5f}, {r+half:.5f}] {s['B'][5]['verdict']}")
    with np.load(d/"checked.npz") as z_:
        g, fed = z_["future_gate"][:, :, 0], z_["future_side"][:, :, 0] >= 0      # [unit, state, (on, off), (+, -), room]
    lean = np.concatenate([np.repeat(a["lean"][:, None], 3, 1), np.repeat(a["lean_m"][:, None], 4, 1)], 1)[:len(g)]
    sign = np.ones((2, 64), int)
    sign[1, 1:] = -1
    at = np.take_along_axis(np.broadcast_to(lean[:, :, None, None], (*g.shape[:4], 3)), np.maximum(g, 0).astype(int), -1)
    np.testing.assert_array_equal(((9+at*sign)*fed).sum(-1), a["once"][:len(g)])       # who dies on the way in does not eat
    print(f"  food recounted room by room for {np.prod(g.shape[:4])} saved paths")


def own(d):
    a, s = load(d)
    names = list(s["lives"])
    np.testing.assert_array_equal(a["own_food"].astype(int).sum(-1), a["total"][:, :, names.index("own")])
    total = {k: a["total"][:, :, i]/8 for i, k in enumerate(names)}
    gone = a["last"] < 64                                    # nobody eats, or lives, after death
    assert (a["lived"][~gone] == 64*64).all() and (a["lived"][gone] <= (a["last"][gone].astype(int)+1)*64).all()
    # 1.125 a room is paid; the birth stock is 8: nobody can have lived on more than was eaten
    assert (8+a["total"]/8-1.125*a["lived"] >= -1e-9).all()
    w = a["own_weights"].astype(float)                       # [unit, world, (neither, one, two)]
    after = np.where(a["both"][:, None], a["after"], 0)/8
    x = [-w[:, 0, 1], w[:, 1, 1], w[:, 2, 1], w[:, 0, 2], w[:, 1, 2], -w[:, 2, 2]]
    x += [(total[p]-total[q]).sum(1)/3 for p, q in (("own", "latest"), ("own", "sham"))]
    x += [((after[:, 0, 0]-after[:, 1, 0])+(after[:, 0, 2]-after[:, 1, 2]))/2]
    x += [(total[p]-total[q]).sum(1)/3 for p, q in (("today", "odds"), ("own_today", "today"), ("own_today_32", "today_32"), ("odds", "best"))]
    for i, (v, r) in enumerate(zip(x, s["main"], strict=True)):
        if i == 10:
            mine = interval(v, 13)
            mine["verdict"] = "support" if -46 < mine["lower"] and mine["upper"] < 46 else "reject" if min(
                abs(mine["lower"]), abs(mine["upper"])) > 46 and mine["lower"]*mine["upper"] > 0 else "hold"
        else:
            mine = interval(v, 13, r["limit"])
        agree(mine, r)
    for i, k in enumerate(names):
        assert abs(total[k].mean()-s["lives"][k]["total"]["mean"]) < 1e-9 and np.allclose((a["last"][:, :, i] == 64).mean(0), s["lives"][k]["alive"])
    print(f"  lifetime food and survival recounted for {len(names)} conditions")


def replay(root, stage, blocks):
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
    import jax
    import exp21 as e
    jax.config.update("jax_default_matmul_precision", "highest")
    for part in ("token", "own"):
        d = root/part/stage
        s, lines = json.loads((d/"summary.json").read_text()), (d/"digest.txt").read_text().splitlines()[1:]
        for i in np.linspace(0, len(lines)-1, blocks).astype(int):
            seed, n, *want = lines[i].split()
            assert e.rebuild(part, s, int(seed)-s["seed_base"], int(n)) == want, (part, seed)
        print(f"replay {part}: {blocks} of {len(lines)} blocks rebuilt from seeds with the archived SHA-256")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT/"docs/results/anomaly")
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--replay", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="read 21C only")
    o = parser.parse_args()
    for name, job in (("token", token), ("own", own)):
        if name == "own" or not o.dry_run:
            job(o.root/name/o.stage)
    if o.replay:
        replay(o.root, o.stage, o.replay)
    print("all checks passed")
