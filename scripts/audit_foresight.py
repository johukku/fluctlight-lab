"""Recompute experiment 19 from its seeds, one pair at a time, and compare the archived files.

Written after the confirmation. Plain Python floats; imports nothing from the laboratory's code.
A recorded action is followed only if this calculation is within 2e-5 of a tie (counted).
"""
import argparse
import csv
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NEAR = 2e-5


def draw(seed):
    g = np.random.default_rng(seed)
    u, a, b = (int(v) for v in g.permutation(3))
    bit = [int(v) for v in g.integers(0, 2, 39)]
    gum = g.gumbel(size=(13, 3)).astype(np.float32).tolist()
    log = g.logistic(size=13).astype(np.float32).tolist()
    x = [2*v-1 for v in bit[:13]]
    y = []
    for t in range(13):
        row = [0, 0, 0]
        row[u] = (2*bit[13]-1)*x[t]
        row[b if bit[27] else a] = 2*bit[14+t]-1
        y.append(row)
    path = [u] + ([a, b] if bit[28] else [b, a]) + [a if v else b for v in bit[29:37]] + [u]
    return dict(u=u, a=a, b=b, x=x, y=y, gum=gum, log=log, path=path, coin=bit[37], lot=bit[38])


def soft(w):
    m = max(w[:3])
    e = [math.exp(v-m) for v in w[:3]]
    return [v/sum(e) for v in e]


def lack(b):
    return max(0., 1-b/10)**2


def act(b, s, meal):
    into = min(meal, 10-b)
    b, s = b+into-.5625, s+meal-into
    lift = min(s, max(0., 1-b))
    assert b+s > 0
    return b+lift, s-lift


class One:
    def __init__(self):
        self.w, self.e, self.r = [0.]*6, [0.]*6, 0.
        self.b, self.s = 6., 2.
        self.k, self.th, self.v = [0]*3, [0.]*3, [0.]*3

    def copy(self):
        o = One()
        o.w, o.e, o.r, o.b, o.s = self.w[:], self.e[:], self.r, self.b, self.s
        o.k, o.th, o.v = self.k[:], self.th[:], self.v[:]
        return o

    def update(self, reward):
        step = reward-self.r
        self.w = [min(16., max(-16., w+1.5*step*e)) for w, e in zip(self.w, self.e)]
        self.r += .1*step

    def room(self, z, t, forced, food, seen, log):
        """One room up to the last update. seen = recorded (gate, side)."""
        p = soft(self.w)
        if forced is None:
            v = [self.w[j]+z["gum"][t][j] for j in range(3)]
            g = v.index(max(v))
            if g != seen[0]:
                assert max(v)-v[seen[0]] < NEAR, "gate"
                log["near"] += 1
                g = seen[0]
        else:
            g = forced
            assert g == seen[0], "forced gate"
        self.e = [.8*e for e in self.e]
        for j in range(3):
            self.e[j] += (j == g)-p[j]
        was = lack(self.b)
        self.b, self.s = act(self.b, self.s, 0.)
        self.update(was-lack(self.b))
        x = z["x"][t]
        q = self.w[3+g]*x
        side = int(q+z["log"][t] > 0)
        if side != seen[1]:
            assert abs(q+z["log"][t]) < NEAR, "side"
            log["near"] += 1
            side = seen[1]
        self.e = [.8*e for e in self.e]
        self.e[3+g] += (side-1/(1+math.exp(-q)))*x
        was = lack(self.b)
        self.b, self.s = act(self.b, self.s, food[g])
        xy, point = x*z["y"][t][g], 0.
        if self.k[g] % 2:
            old = self.th[g]
            self.th[g] = old+.25*(xy-old)
            point = ((self.v[g]-old)**2-(self.v[g]-self.th[g])**2)/sum(k > 0 for k in self.k)
        else:
            self.v[g] = float(xy)
        self.k[g] += 1
        return g, was-lack(self.b), point


def fork(z, me, phys, point, last, rec, log):
    """Decisions of every informative rule, the exact consequence and both lived rooms."""
    off, on = me.copy(), me.copy()
    off.update(phys)
    on.update(phys+.5*point)
    p, q = soft(off.w), soft(on.w)
    d = [on.w[j]-off.w[j] for j in range(3)]
    mean = sum(a*b for a, b in zip(p, d))
    guess = [a*(1+b-mean) for a, b in zip(p, d)]
    assert min(guess) >= 0
    half = act(me.b, me.s, 0.)
    cost = {m: lack(act(*half, m)[0]) for m in (1.25, 1.)}
    u, a, b = z["u"], z["a"], z["b"]
    out = dict(p_on=q, p_off=p, guess=guess, choice={}, cost=[])
    for w, (rich, poor) in enumerate(((a, b), (b, a))):
        def need(r):
            return r[rich]*cost[1.25]+r[poor]*cost[1.]+r[u]*(cost[1.25]+cost[1.])/2
        gain = need(p)-need(guess)
        lead = d[rich]-d[poor]
        pick = dict(predict=int(gain > 0) if gain else z["coin"], update=int(lead > 0) if lead else z["coin"],
                    recent=int(last == rich), against=int(last == poor), cut=z["coin"], point=1, on=1, off=0,
                    place=z["coin"], swap=int(gain < 0) if gain else z["coin"])
        for k, limit, size in (("predict", 1e-7, gain), ("swap", 1e-7, gain), ("update", 1e-6, lead)):
            if pick[k] != rec["choice"][w][k]:
                assert abs(size) < limit, k
                log["rounded"] += 1
                pick[k] = rec["choice"][w][k]
        assert pick == rec["choice"][w], pick
        out["choice"][w] = pick
        out["cost"].append((need(q), need(p)))
        food = [0.]*3
        food[rich], food[poor], food[u] = 1.25, 1., 1.25 if z["lot"] else 1.
        for i, branch in enumerate((on, off)):
            me2 = branch.copy()
            me2.room(z, 12, None, food, rec["next"][i][w], log)
            assert me2.b == rec["body"][i][w], "test body"
    out["delta"] = (q[a]+q[u]/2)-(p[a]+p[u]/2)
    return out


def life(job):
    seed, rec = job
    z, log, out = draw(seed), dict(near=0, rounded=0), {}
    assert [int(v) for v in rec["path"]] == z["path"]
    for name in ("given", "free"):
        me, gates, result = One(), [], None
        for t in range(12):
            seen_all = min(me.k) > 0
            g, phys, point = me.room(z, t, z["path"][t] if name == "given" else None, [1.125]*3,
                                     rec[name]["acts"][t], log)
            if result is None and g == z["u"] and me.k[g] == 2 and seen_all:
                assert abs(point-7/48) < 1e-15
                last = next(v for v in reversed(gates) if v != g)
                result = dict(fork(z, me, phys, point, last, rec[name], log), room=t+1)
            me.update(phys+.5*point)
            gates.append(g)
            log["weights"] = max(log.get("weights", 0.), max(abs(a-b) for a, b in zip(me.w, rec[name]["w"][t])))
            assert (me.b, me.s) == (6., 2.)
        out[name], out[name+"_visits"] = result, [me.k[z[k]] for k in "uab"]
        assert (result is not None) == rec[name]["ready"]
    return dict(out, log=log)


def records(root):
    with np.load(root/"inputs.npz") as f:
        inputs = dict(f)
    with np.load(root/"paths.npz") as f:
        path = dict(f)
    names = json.loads((root/"summary.json").read_text())["arms"]
    data = {}
    for name in ("given", "free"):
        with np.load(root/f"fork_{name}.npz") as f:
            fk = {k: f[k] for k in ("choice", "real/room/gate", "real/room/side", "real/room/body",
                                    "real/life/weights", "view/guess", "view/plain")}
        acts = np.stack([path[name+"/gate"], path[name+"/side"]], 2).tolist()
        nxt = np.stack([fk["real/room/gate"], fk["real/room/side"]], 3).tolist()
        data[name] = [dict(acts=acts[i], w=path[name+"/weights"][i].tolist(), ready=bool(path[name+"/ready"][i]),
                           choice=[dict(zip(names, row)) for row in fk["choice"][i].tolist()],
                           next=nxt[i], body=fk["real/room/body"][i].tolist()) for i in range(len(acts))]
    jobs = [(int(s), dict(path=inputs["path"][i], given=data["given"][i], free=data["free"][i]))
            for i, s in enumerate(inputs["seed"])]
    return jobs, inputs


def spread(x):
    n = len(x)
    m = math.fsum(x)/n
    y = sorted(x)
    return dict(n=n, mean=m, sd=math.sqrt(math.fsum((v-m)**2 for v in x)/(n-1)), median=(y[(n-1)//2]+y[n//2])/2,
                positive=sum(v > 0 for v in x), tied=sum(v == 0 for v in x), negative=sum(v < 0 for v in x))


def score(r, rule):
    if r is None or abs(r["delta"]) < .001:
        return 0
    return (1 if r["delta"] > 0 else -1)*(r["choice"][0][rule]-r["choice"][1][rule])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    s = json.loads((a.root/"summary.json").read_text())
    jobs, inputs = records(a.root)
    n = len(jobs)
    assert n == s["n"] and [j[0] for j in jobs] == [s["seed_base"]+i for i in range(n)]
    if a.dry_run:
        print("dry-run pairs", n, "VRAM=0 MiB (CPU)", life(jobs[0])["given"]["delta"])
        return
    with Pool(4) as pool:
        lives = pool.map(life, jobs, 128)
    g, f, j = [r["given"] for r in lives], [r["free"] for r in lives], s["judgement"]
    worst = 0.

    def same(name, got, want, tol=0.):
        nonlocal worst
        for k in got:
            gap = abs(got[k]-want[k])
            assert gap <= (tol if k in ("mean", "sd", "median") else 0), (name, k, got[k], want[k])
            worst = max(worst, gap)
    with (a.root/"paired.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for i, row in enumerate(rows):
        assert int(row["seed"]) == jobs[i][0] and abs(float(row["delta"])-g[i]["delta"]) < 1e-6
        for k in s["arms"]:
            assert [int(row[k+"_plus"]), int(row[k+"_minus"])] == [g[i]["choice"][w][k] for w in (0, 1)]
            assert int(row[k+"_score"]) == score(g[i], k), (i, k)
        assert int(row["free_predict_score"]) == score(f[i], "predict")
    scores = {k: [score(r, k) for r in g] for k in s["arms"]}
    for k in s["arms"]:
        same(k, spread(scores[k]), j["arms"][k]["score"], 1e-12)
        same("free "+k, spread([score(r, k) for r in f]), s["free"]["arms"][k]["all"], 1e-12)
    h = math.sqrt(2*math.log(40)/n)
    main_ = spread(scores["predict"])
    print(f"主指標 {main_['mean']:+.6f} ± {main_['sd']:.6f}  [{main_['mean']-h:+.6f}, {main_['mean']+h:+.6f}]",
          main_["positive"], main_["tied"], main_["negative"])
    assert abs(main_["mean"]-h-j["primary"]["lower"]) < 1e-12
    h4 = math.sqrt(8*math.log(80)/n)
    for k in ("update", "recent", "against", "cut"):
        d = spread([x-y for x, y in zip(scores["predict"], scores[k])])
        same("rival "+k, d, j["rivals"][k], 1e-12)
        print(f"予測−{k} {d['mean']:+.6f} ± {d['sd']:.6f}  下限 {d['mean']-h4:+.6f}", d["positive"], d["tied"], d["negative"])
    for k in ("predict", "update", "recent"):
        gain = [sum(sum(c)/2-c[1-r["choice"][w][k]] for w, c in enumerate(r["cost"]))/2 for r in g]
        got, want = spread(gain), j["arms"][k]["gain"]
        assert abs(got["mean"]-want["mean"]) < 1e-9 and abs(got["sd"]-want["sd"]) < 1e-9
        print(f"利益 {k} {got['mean']:+.8f} ± {got['sd']:.8f}", got["positive"], got["tied"], got["negative"])
    err = [sum((x-y)**2 for x, y in zip(r["guess"], r["p_on"]))/6 for r in g]
    none = [sum((x-y)**2 for x, y in zip(r["p_off"], r["p_on"]))/6 for r in g]
    print("予測誤差", math.fsum(err)/n, "点なし", math.fsum(none)/n, "比", math.fsum(err)/math.fsum(none))
    assert abs(math.fsum(err)/n-j["error"]["model"]["mean"]) < 1e-10
    assert abs(math.fsum(none)/n-j["error"]["plain"]["mean"]) < 1e-10
    ready = [r for r in f if r]
    assert len(ready) == s["free"]["ready"]
    # Post hoc: how close to zero are the pairs on which the two rules differ?
    for name, group in (("指定", g), ("自然", ready)):
        apart = [abs(r["delta"]) for r in group if any(r["choice"][w]["predict"] != r["choice"][w]["update"] for w in (0, 1))]
        print(f"{name}経路で予測と更新量が違う組", len(apart), "/", len(group), "|Δ|の最大", max(apart, default=0.),
              "0.001以上", sum(v >= .001 for v in apart))
    print("自然経路 検査できる組", len(ready), "得点", sum(score(r, "predict") for r in ready)/n,
          "機会ありの平均", sum(score(r, "predict") for r in ready)/len(ready))
    near = min(abs(abs(r["delta"])-.001) for r in g)
    print("同点近傍で記録に合わせた行動", sum(r["log"]["near"] for r in lives),
          "提案", sum(r["log"]["rounded"] for r in lives), "重みの最大差", max(r["log"]["weights"] for r in lives),
          "閾値に最も近い組との距離", near, "集計の最大差", worst)
    print("全照合 一致")


if __name__ == "__main__":
    main()
