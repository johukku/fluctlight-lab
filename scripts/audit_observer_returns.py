"""Post-hoc audit of Exp 08. Score stored snapshots only. No updates or action sampling."""

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "docs/results/observer/confirm"
PRIOR = np.r_[np.full(9, 0.2), np.zeros(11)]


def load(name):
    with np.load(ROOT / (name + ".npz"), allow_pickle=False) as z:
        return dict(z)


def unit(x):
    a = np.column_stack([np.ones(len(x)), x])
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def describe(label, values):
    if not len(values):
        print(label, "no exposure")
        return
    print(
        label,
        "n",
        len(values),
        "mean",
        round(values.mean(), 9),
        "sd",
        round(values.std(ddof=1), 9) if len(values) > 1 else None,
        "+/0/-",
        *(int(f.sum()) for f in (values > 0, values == 0, values < 0)),
    )


def returns(path, t):
    """A->B->A->B ending on action t. path[0] is the initial position."""
    return t >= 2 and np.array_equal(path[t - 2 : t], path[t : t + 2]) and np.any(path[t] != path[t + 1])


def audit(tr, aux, snapshots, probes, dry):
    n, steps = (2, 2) if dry else tr["action"].shape
    active = tr["action"] >= 0  # Includes the action on which the organism dies.
    train = active & ~tr["split"]
    rows, times = np.nonzero(train)
    np.testing.assert_array_equal(rows, snapshots["rows"])
    np.testing.assert_array_equal(times, snapshots["times"])
    index = np.full_like(train, -1, dtype=int)
    index[rows, times] = np.arange(len(rows))
    names = ("C", "first", "fresh", "gap", "adjusted", "overlap", "walls", "body_reserve", "pair", "pair_fresh")
    out = {name: np.zeros((n, steps)) for name in names}
    loops = np.zeros((n, steps), bool)
    crossings = loops.copy()
    saved_first = loops.copy()
    attended = loops.copy()
    first_pair = loops.copy()
    external = np.zeros((n, 4))
    for i in range(n):
        a = tr["action"][i]
        path = np.vstack(([8, 8], np.column_stack((tr["x"][i], tr["y"][i]))))
        w = np.zeros((5, 21, 20))
        u = unit(tr["obs"][i])
        labels = tr["target"][i].astype(float)
        hold = []
        for t in range(steps):
            if not active[i, t]:
                assert not active[i, t:].any()
                break
            crossings[i, t] = returns(path, t)
            if tr["split"][i, t]:
                hold.append(t)
                continue
            # A->B->A->B, including the same directed edge at t-2 and t.
            if crossings[i, t]:
                assert a[t] == a[t - 2] and a[t] < 4
                loops[i, t] = True
                saved_first[i, t] = tr["split"][i, t - 2]
            act = a[t]
            new = snapshots["values"][index[i, t]].astype(float)
            if hold:
                # Other action heads cannot contribute, but stay in the denominator.
                attend = [j for j in hold if a[j] == act]
                den = 20 * len(hold)
                assert len(hold) == aux["valid_eval"][i, t]
                if attend:
                    attended[i, t] = True
                    p = PRIOR + u[attend] @ w[act]
                    q = PRIOR + u[attend] @ new
                    y = labels[attend]
                    change = (p - y) ** 2 - (q - y) ** 2
                    # Same-action error alignment minus a nonnegative quadratic cost.
                    movement = 0.4 * (u[attend] @ u[t])[:, None] * (labels[t] - PRIOR - u[t] @ w[act])
                    aligned = 2 * (y - p) * movement - movement**2
                    np.testing.assert_allclose(change, aligned, atol=5e-6, rtol=0)
                    first = aux["kinds"][i, attend] == 3
                    overlap = aux["kinds"][i, attend] == 1
                    actual = change[:, :9]
                    # E[(p-Y')^2 - (q-Y')^2] for independent Y' ~ Bernoulli(.2).
                    fresh = (p[:, :9] - 0.2) ** 2 - (q[:, :9] - 0.2) ** 2
                    np.testing.assert_allclose(
                        actual - fresh, 2 * (y[:, :9] - 0.2) * (q[:, :9] - p[:, :9]), atol=1e-12
                    )
                    out["C"][i, t] = change.sum() / den
                    out["first"][i, t] = actual[first].sum() / den
                    out["fresh"][i, t] = fresh[first].sum() / den
                    out["overlap"][i, t] = actual[overlap].sum() / den
                    out["walls"][i, t] = change[:, 9:18].sum() / den
                    out["body_reserve"][i, t] = change[:, 18:].sum() / den
                    if saved_first[i, t]:
                        j = attend.index(t - 2)
                        np.testing.assert_array_equal(aux["target_ids"][i, t - 2], aux["target_ids"][i, t])
                        np.testing.assert_array_equal(labels[t - 2, :9], labels[t, :9])
                        if first[j].any():
                            first_pair[i, t] = True
                            out["pair"][i, t] = actual[j, first[j]].sum() / den
                            out["pair_fresh"][i, t] = fresh[j, first[j]].sum() / den
            w[act] = new
        if not dry:
            assert active[i, 13]
            # Use the snapshots at exactly 14 actions, even for longer lives.
            for k, act in enumerate(probes["actions"][i]):
                prev = np.flatnonzero(train[i, :14] & (a[:14] == act))
                x = unit(probes["x"][i])[k]
                external[i, k] = 0.2 + (
                    x @ snapshots["values"][index[i, prev[-1]], :, 4] if len(prev) else 0.0
                )
    out["gap"] = out["first"] - out["fresh"]
    out["adjusted"] = out["C"] - out["gap"]
    err = np.abs(out["C"] - aux["progress"][:n, :steps])
    assert err.max() < 5e-7
    ref = aux["delta_sum"][:n, :steps, 3] / (20 * np.maximum(1, aux["valid_eval"][:n, :steps]))
    np.testing.assert_allclose(out["first"], ref, atol=5e-7)
    body = aux["delta_sum"][:n, :steps, 6:].sum(-1) / (20 * np.maximum(1, aux["valid_eval"][:n, :steps]))
    np.testing.assert_allclose(out["body_reserve"], body, atol=5e-7)
    print("shape", (n, steps), "peak VRAM 0 MiB (CPU)", "max C error", err.max())
    if dry:
        return
    np.testing.assert_allclose(external, probes["observer"], atol=5e-6)
    rr, rl, lr, ll = external.T
    both = (rr > rl) & (ll > lr)
    four = both & (rr > lr) & (ll > rl)
    mirror = (rr + ll) > (rl + lr)
    print(
        "probe both, four, mirrored; max error",
        both.sum(),
        four.sum(),
        mirror.sum(),
        abs(external - probes["observer"]).max(),
    )
    for limit in (14, steps):
        print("through", limit, "slots")

        def totals(key, limit=limit):
            return out[key][:, :limit].sum(1)

        for key in names:
            describe(key, totals(key))
        visual = totals("C") - totals("body_reserve")
        describe("food and walls only", visual)
        describe("food only", visual - totals("walls"))
        describe("ABAB including held steps", crossings[:, :limit].sum(1))
        print("ABAB count", crossings[:, :limit].sum())
        print(
            "body fraction of mean signed progress",
            totals("body_reserve").mean() / totals("C").mean(),
            "C positive, food and walls nonpositive",
            ((totals("C") > 0) & (visual <= 0)).sum(),
        )
        if limit == steps:
            for key in ("C", "body_reserve", "first"):
                describe(key + " after 14, including zero exposure", out[key][:, 14:].sum(1))
        print(
            "updates",
            train[:n, :limit].sum(),
            "same-action history",
            attended[:, :limit].sum(),
            "positive C and nonpositive adjusted",
            ((totals("C") > 0) & (totals("adjusted") <= 0)).sum(),
        )
        if limit == 14:
            print(
                "positive C, also both, also four",
                *[(mask & (totals("C") > 0)).sum() for mask in (np.ones_like(both), both, four)],
            )
        for name, flag in [
            ("return", loops),
            ("held return", saved_first),
            ("held first-edge return", first_pair),
        ]:
            mask = flag[:, :limit]
            has = mask.any(1)
            print(name, "events", mask.sum(), "worlds", has.sum(), "without", n - has.sum())
            describe(name + " C present only", (out["C"][:, :limit] * mask).sum(1)[has])
        if first_pair[:, :limit].any():
            has = first_pair[:, :limit].any(1)
            for key in ("pair", "pair_fresh"):
                describe(key + " present only", totals(key)[has])
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    audit(load("traces"), load("audit"), load("snapshots"), load("probes"), args.dry_run)
