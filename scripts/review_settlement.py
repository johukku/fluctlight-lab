"""Post-hoc audit of experiment 26. Reuse the archived choices, never draw new ones."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(root, k):
    with np.load(root / (k + ".npz"), allow_pickle=False) as f:
        return dict(f)


def stat(name, x):
    print(
        name,
        "mean, SD, positive, ties, negative",
        x.mean(),
        x.std(ddof=1),
        (x > 0).sum(),
        (x == 0).sum(),
        (x < 0).sum(),
    )


def drive(b):
    return (1.0 - b / 10.0) ** 2


def mass(w):
    return np.exp(w[:, :, ::2]).sum(2)


def replay(u, g, dry_run):
    """Float64 arithmetic, with the archived rule direction normalized to +1."""
    n, k, steps = g.shape

    def streams(purpose, length):
        return np.array(
            [
                np.where(np.random.default_rng([int(i), purpose]).random(length) < 0.1, -1.0, 1.0)
                for i in u["seed"][:n]
            ]
        )

    # Flip forecasts and examples together to make the rule positive.
    pre = streams(1, 8)
    y = streams(3, steps)
    v = streams(2, steps)
    x = np.zeros((n, k))
    for z in pre.T:
        x = (3 * x + z[:, None]) / 4
    x[:, 5] = 0.0
    w = np.zeros((n, k, 3))
    tr = np.zeros_like(w)
    base = np.zeros_like(x)
    debt = np.zeros_like(x)
    body = np.full_like(x, 6.0)
    beta = np.array([0.5, 0.5, 0.5, 0, 0, 0.5])
    carry = np.array([True, True, False, True, True, False])
    mx = np.zeros(k)
    mx_alt = 0.0
    e = np.empty_like(g, dtype=float)
    old = np.zeros((n, 2, steps))
    old_x = np.zeros_like(old)
    pp = np.zeros_like(old)
    point_gap = 0.0
    prior = np.zeros(n)  # Component of baseline attributable to payments on the recorded path.
    base_part = []
    piece = []
    aggregate = []

    for t, move in enumerate(g.transpose(2, 0, 1)):
        P, X = move == 0, move == 1
        prob = np.exp(w)
        prob[:, 5, 1] = 0
        prob /= prob.sum(-1, keepdims=True)
        pp[:, :, t] = prob[:, :2, 0]
        tr = 0.8 * tr + np.eye(3)[move] - prob
        if t:
            last = u["q"][:n, 1, t - 1].astype(float)
            take = last < 0
            # Contributions from the last q alone, and from all previous q's.
            piece.append(-0.075 * last[take, None] * tr[take, 1])
            aggregate.append(-1.5 * prior[take, None] * tr[take, 1])
        half = body - 0.5625
        mod = drive(body) - drive(half) - base
        w += 1.5 * mod[..., None] * tr
        mx = np.maximum(mx, abs(w).max((0, 2)))
        base += 0.1 * mod
        old[:, :, t] = (x[:, :2] - 0.8) ** 2
        old_x[:, :, t] = x[:, :2]
        after = np.where(P, (3 * x + y[:, t, None]) / 4, np.where(X, 0, x))
        test = v[:, t, None]
        fall = X * x * (x - 2 * test) / 3
        debt += carry * fall
        q = P * debt
        debt[P] = 0
        gain = P * ((x - test) ** 2 - (after - test) ** 2) / 3
        points = gain + q + (~carry) * fall
        point_gap = max(point_gap, abs(points - u["points"][:n, :, t]).max(), abs(q - u["q"][:n, :, t]).max())
        body -= (P | X) / 64
        tr *= 0.8
        mod = drive(half) - drive(body) - base + beta * points
        b = w[:, :2] + 1.5 * (mod[:, :2] - 0.5 * q[:, :2])[..., None] * tr[:, :2]
        w += 1.5 * mod[..., None] * tr
        # Both candidates at the same history, before any clipping.
        alt = b.copy()
        alt[:, :, ::2] += np.log(mass(w[:, :2]) / mass(b))[:, :, None]
        alt[:, :, 1] = w[:, :2, 1]
        mx_alt = max(mx_alt, abs(alt).max(), abs(w[:, :2]).max(), abs(b).max())
        pay = q[:, 1] != 0
        w[pay, 1] = alt[pay, 1]
        mx = np.maximum(mx, abs(w).max((0, 2)))
        base += 0.1 * mod
        prior = 0.81 * prior + 0.05 * q[:, 1]
        base_part.append(prior.copy())
        x = after
        e[:, :, t] = (x - 0.8) ** 2

    if dry_run:
        assert point_gap < 4e-5 and max(mx.max(), mx_alt) < 16
        print("Two archived slots; shape", g.shape, "CPU NumPy, peak VRAM 0 MiB", "max delta", point_gap)
        return None
    print("max both moves per way", mx, "L/Lp second move candidates", mx_alt, "clips", u["clips"].sum())
    print(
        "max gaps in points/payments, pP and E",
        point_gap,
        abs(pp - u["chance"]).max(),
        abs(e.mean(2) - u["E"]).max(),
    )
    assert not u["clips"].any() and max(mx.max(), mx_alt) < 16 and point_gap < 4e-5
    assert abs(pp - u["chance"]).max() < 4e-5 and abs(e.mean(2) - u["E"]).max() < 4e-5
    assert np.array_equal(8.0 - (g != 2).sum(-1) / 64, u["stock"])
    print("base signed component after slot, mean/min", np.mean(base_part), np.min(base_part))
    for label, items in [("last q", piece), ("all past q", aggregate)]:
        a = np.concatenate(items)
        gap = a[:, 0] - a[:, 2]
        print(
            "Lp next half move on previous negative q",
            label,
            len(a),
            "mean d(P-R), fraction +, mean dX",
            gap.mean(),
            (gap > 0).mean(),
            a[:, 1].mean(),
        )
    P = g[:, 1] == 0
    q = u["q"][:, 1].astype(float)
    gain = u["points"][:, 1].astype(float) - q
    for label, ix in [("with payment", P & (q != 0)), ("without", P & (q == 0))]:
        print("Lp gain", label, ix.sum(), gain[ix].mean(), 0.5 * gain[ix].mean(), q[ix].mean())
    print("extra charge at 6", drive(6) - drive(6 - 1 / 64))
    return old, old_x


def payments(u, ev, old_x):
    """Candidate probabilities share a single history within each payment."""
    g = u["g"]
    n, _, steps = g.shape
    P = g[:, 1] == 0
    q = u["q"][:, 1].astype(float)
    # Require a unique, chronological row for each nonzero settlement on each path.
    for j in (0, 1):
        on = ev["way"] == j
        np.testing.assert_array_equal(np.stack([ev["unit"][on], ev["slot"][on]], axis=1),
                                      np.argwhere(u["q"][:, j] != 0))
    np.testing.assert_array_equal(ev["q"], u["q"][ev["unit"], ev["way"], ev["slot"]])
    o, adj, d = [ev[key].astype(float) for key in ("ordinary", "adjusted", "direct")]
    pb = o * np.exp(-d)
    pb /= pb.sum(1, keepdims=True)
    dx = o[:, 1] - pb[:, 1]
    tv = abs(adj - pb).sum(1) / 2
    np.testing.assert_allclose(abs(dx), tv, atol=4e-7, rtol=0)
    np.testing.assert_allclose(o[:, 1], adj[:, 1], atol=5e-6, rtol=0)
    print("max saved X and odds gaps", ev["px_gap"].max(), ev["odds_gap"].max())
    for j in [0, 1]:
        on = ev["way"] == j
        print(
            "adjusted pP lower, positive/negative payments",
            *[np.sum(on & (ev["q"] * sign > 0) & (adj[:, 0] < o[:, 0])) for sign in (1, -1)],
        )
        first = np.flatnonzero(on)[np.unique(ev["unit"][on], return_index=True)[1]]
        for label, mask in [("all", on), ("negative", on & (ev["q"] < 0)), ("positive", on & (ev["q"] > 0))]:
            v0, v1, v2 = pb[mask], o[mask], adj[mask]
            print(
                "history",
                j,
                label,
                mask.sum(),
                "no q, ordinary, adjusted means",
                v0.mean(0),
                v1.mean(0),
                v2.mean(0),
            )
            print(
                "signed X, fraction +, TV of means, mean TV, P50/95/max, # TV>.01",
                dx[mask].mean(),
                (dx[mask] > 0).mean(),
                abs((v2 - v0).mean(0)).sum() / 2,
                tv[mask].mean(),
                np.quantile(tv[mask], [0.5, 0.95, 1]),
                (tv[mask] > 0.01).sum(),
            )
        print("first q counts + and -", (ev["q"][first] > 0).sum(), (ev["q"][first] < 0).sum())
        print(
            "first positive q and P down, first negative q and P down",
            *[((ev["q"][first] * sign > 0) & (adj[first, 0] < o[first, 0])).sum() for sign in (1, -1)],
        )
        print(
            "mean absolute direct effect on X vs reallocation P",
            abs(dx[on]).mean(),
            abs(adj[on, 0] - o[on, 0]).mean(),
        )
        if j == 1:
            print("positive q: erased theta sign negative, positive", end=" ")
            prior_theta = np.zeros(n)
            wrong = right = 0
            for t, move in enumerate(g[:, 1].T):
                x = (move == 1) & (old_x[:, 1, t] != 0)
                prior_theta[x] = old_x[x, 1, t]
                wrong += np.count_nonzero((q[:, t] > 0) & (prior_theta < 0))
                right += np.count_nonzero((q[:, t] > 0) & (prior_theta > 0))
            print(wrong, right)
            assert wrong + right == int((q > 0).sum())
            when = np.arange(steps)[None, :]
            last_x = np.maximum.accumulate(np.where(g[:, 1] == 1, when, -1), axis=1)
            count = (g[:, 1] == 1).cumsum(1)
            num = count - np.maximum.accumulate(np.where(P, count, 0), axis=1)
            i, t = ev["unit"].astype(int), ev["slot"].astype(int)
            wait = t - last_x[i, t]
            for label, span in [
                ("single immediate", (wait == 1) & (num[i, t - 1] == 1)),
                ("two", wait == 2),
                ("three", wait == 3),
                ("four+", wait >= 4),
            ]:
                mask = on & (ev["q"] < 0) & span
                print(
                    label,
                    mask.sum(),
                    dx[mask].mean(),
                    (dx[mask] > 0).mean(),
                    "dX>0",
                    (d[mask, 1] > 0).mean(),
                    "dX/P",
                    d[mask, 1].mean(),
                    d[mask, 0].mean(),
                )


def worlds(u, old):
    """Paired world differences. Subgroups and opportunity rates are descriptive."""
    g = u["g"]
    steps = g.shape[-1]

    x = u["x"]
    print("mean E, lessons and late probabilities", u["E"].mean(0), u["lessons"].mean(0), u["late"].mean(0))
    stat("E Lp-I", u["E"][:, 1] - u["E"][:, 2])

    def delta(key):
        return u[key][:, 1].astype(float) - u[key][:, 0]

    for j, key in enumerate(("E", "lessons", "middle", "blank")):
        assert np.allclose(x[:, j], delta(key) * (1 if j == 1 else -1))
        stat("abcd"[j], x[:, j])
    for key in ("erases", "rounds", "lost", "stock", "nonblank", "terminal", "n_paid"):
        print(key, u[key].mean(0))
        stat("Lp-L " + key, delta(key))
    print(
        "blank contribution, nonblank contribution, sum",
        x[:, 3].mean() * 0.64 / steps,
        -delta("nonblank").mean(),
        x[:, 0].mean(),
    )
    print("26a/rounds correlation", np.corrcoef(x[:, 0], delta("rounds"))[0, 1])
    print("correlations", np.corrcoef(x.T))
    print(
        "PCA eigenvalues, share",
        np.linalg.eigvalsh(np.corrcoef(x.T))[::-1],
        np.linalg.eigvalsh(np.corrcoef(x.T))[-1] / 4,
    )
    dn = delta("erases")
    for j in (2, 3):
        predictors = np.column_stack([np.ones(len(x)), x[:, 1], dn])[:, :j]
        coef = np.linalg.lstsq(predictors, x[:, 0], rcond=None)[0]
        print("OLS intercept, slopes, R2", coef, 1 - (x[:, 0] - predictors @ coef).var() / x[:, 0].var())
    joint = (x[:, 0] > 0.02) & (delta("rounds") > 0) & (delta("lost") > 0) & (delta("stock") < 0)
    for label, ix in [
        ("joint", joint),
        ("practice similar", abs(x[:, 1]) <= 2),
        ("both closed", ~u["open"][:, :2].any(1)),
        ("same X", dn == 0),
        ("more X", dn > 0),
        ("many more X", dn >= 10),
        ("busy L", u["lessons"][:, 0] >= 85),
    ]:
        print(label, ix.sum(), x[ix].mean(0), x[ix].std(0, ddof=1), "a>.02", np.count_nonzero(x[ix, 0] > 0.02))
    print(
        "unit 265",
        u["seed"][265],
        {key: u[key][265, :2].tolist() for key in ("E", "lessons", "erases", "rounds", "lost", "stock")},
    )
    for tau in (0.045, 0.05, 0.085, 0.1, 0.15, 0.205, 0.35, 0.639):
        risk = old <= tau
        nX = (risk & (g[:, :2] == 1)).sum(2)
        K = np.maximum(nX - 1, 0)
        print(
            "cutoff",
            tau,
            "K",
            K.mean(0),
            "diff",
            np.diff(K, axis=1).mean(),
            "known erasures diff",
            np.diff(nX, axis=1).mean(),
        )
        if tau == 0.1:
            np.testing.assert_array_equal(K, u["rounds"][:, :2])
            opp = risk.sum(2)
            ok = (opp > 0).all(1)
            print(
                "opportunities, X counts, pooled X rates, matched n",
                opp.mean(0),
                nX.mean(0),
                nX.sum(0) / opp.sum(0),
                ok.sum(),
            )
            rate = nX[ok] / opp[ok]
            print("rates per unit", rate.mean(0))
            stat("X rate Lp-L given prior error <= .1", rate[:, 1] - rate[:, 0])
    size = steps - u["blank"][:, :2]
    good = (size > 0).all(1)
    num = steps * u["nonblank"][:, :2]
    print("pooled nonblank E", num.sum(0) / size.sum(0), good.sum())
    rates = num[good] / size[good]
    print("nonblank mean of rates", rates.mean(0))
    stat("per-unit nonblank E Lp-L", rates[:, 1] - rates[:, 0])
    jumps = (0.64 - old) * (g[:, :2] == 1)
    np.testing.assert_allclose(jumps.sum(2), u["lost"][:, :2], atol=3e-5)
    print("gross worse, better", np.maximum(0, jumps).sum(2).mean(0), np.minimum(0, jumps).sum(2).mean(0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("docs/results/settlement/confirm"))
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()

    u = read(args.root, "units")
    ev = read(args.root, "payments")
    s = json.loads((args.root / "summary.json").read_text(encoding="utf8"))
    assert tuple(u["names"]) == ("L", "Lp", "I", "L0", "Lp0", "plain")
    assert s["git_commit"] == "b8194acbc94029cc509e84779b69de4b8702daa5"
    g = u["g"]
    n, k, steps = g.shape
    assert (n, k, steps) == (8192, 6, 192)
    np.set_printoptions(precision=8, suppress=True)
    if args.dry_run:
        g = g[:2, :, :2]

    print("archived run", s["exp_id"], s["git_commit"])
    values = replay(u, g, args.dry_run)
    if values is None:
        return
    old, old_x = values
    payments(u, ev, old_x)
    worlds(u, old)
    print("PASS")


if __name__ == "__main__":
    main()
