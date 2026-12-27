"""Exp 26: NumPy audit and paired analysis. The evaluator never feeds a life."""
from statistics import NormalDist

import numpy as np

from fluctlight.knowing_stats import redraw

NAMES = ("L", "Lp", "I", "L0", "Lp0", "plain")
LABELS = ("26a E(L)-E(Lp)", "26b lessons(Lp)-lessons(L)",
          "26c middle(L)-middle(Lp)", "26d blank(L)-blank(Lp)")
LIMIT = (.020, 2., 2., 0.)
WIDTH = (.005, 1., 1., 1.)
TAIL = .05/8
Z = NormalDist().inv_cdf(1-TAIL)


def require(test, message):
    if not test:
        raise ValueError(message)


def blanks(g):
    """Blank after the move, including repeated X. No blank before the first X."""
    t = np.arange(g.shape[-1])+1
    last = lambda a: np.maximum.accumulate(np.where(g == a, t, 0), axis=-1)
    blank = last(1) > last(0)
    tail = np.logical_and.accumulate(blank[..., ::-1], axis=-1)[..., ::-1]
    return blank, tail


def measures(g, e):
    blank, tail = blanks(g)
    n = blank.sum(-1)
    end = tail.sum(-1)
    return dict(E=e.mean(-1, dtype=float), lessons=(g == 0).sum(-1), erases=(g == 1).sum(-1),
                blank=n, middle=n-end, terminal=end, open=end > 0)


def differences(rows):
    return np.stack([sign*(rows[k][:, 0].astype(float)-rows[k][:, 1])
                     for k, sign in zip(("E", "lessons", "middle", "blank"), (1, -1, 1, 1))], 1)


def size(x):
    sd = x.std(0, ddof=1)
    need = 1.2*(Z*sd/WIDTH)**2
    n = int(np.clip(1024*np.ceil(max(need)/1024), 8192, 16384))
    return dict(units=n, sd=sd.tolist(), need=need.tolist(), expected_half=(Z*sd/np.sqrt(n)).tolist(),
                exceeds_target=(Z*sd/np.sqrt(n) > WIDTH).tolist())


def table(x):
    sims = redraw(x, reps=20_000, seed=26, block=100)
    lo, hi = np.quantile(sims, [TAIL, 1-TAIL], axis=0)
    rows = []
    for j, a in enumerate(x.T):
        m, s = float(a.mean()), float(a.std(ddof=1))
        h = Z*s/np.sqrt(len(a))
        result = "hold"
        if s > 0 and min(m-h, lo[j]) > LIMIT[j]:
            result = "support"
        if s > 0 and max(m+h, hi[j]) < LIMIT[j]:
            result = "reject"
        rows.append(dict(name=LABELS[j], mean=m, sd=s, normal=[m-h, m+h],
                         resampled=[lo[j], hi[j]], half=h, target=WIDTH[j], limit=LIMIT[j],
                         positive=int((a > 0).sum()), zero=int((a == 0).sum()),
                         negative=int((a < 0).sum()), verdict=result))
    return rows


def extreme(log, key, a, seeds, limit=None):
    """Maximum absolute discrepancy and first location. Last axis here is slot."""
    require(np.isfinite(a).all(), key+" nonfinite")
    i, j, t = np.unravel_index(np.argmax(np.abs(a)), a.shape)
    value = float(abs(a[i, j, t]))
    if key not in log or value > log[key]["max"]:
        log[key] = dict(max=value, seed=int(seeds[i]), way=NAMES[j], slot=int(t)+1)
    if limit is not None:
        require(value <= limit, f"{key} {log[key]} > {limit}")


def verify_batch(z, r, end, seeds, audit):
    """All lives, including controls, [world, way, slot, ...]."""
    g, e = r["g"], r["e"][..., 0]
    require(r["ok"].all() and end["alive"].all(), "ledger, finite signal or death")
    require((r["which"] == 0).all() and not r["turned"].any(), "cue or reversal")
    require(not (g[:, 5] == 1).any(), "erasure offered to plain")
    require(not r["clipped"].any() and not r["proposal_clip"].any(), "weight bound")
    extreme(audit, "px", r["px_gap"], seeds, 5e-6)
    extreme(audit, "logPR", r["odds_gap"], seeds, 2e-5)
    extreme(audit, "account", end["unbalanced"][..., None], seeds, .01)
    require(np.array_equal(r["body"], 6.-np.cumsum(g != 2, axis=2)/64)
            and (r["reserve"] == 2).all(), "body or reserve")
    before = np.cumsum(r["q"][:, 0] != 0, axis=1) == 0
    through = np.roll(before, 1, axis=1)
    through[:, 0] = True
    for k, a in r.items():
        require(np.isfinite(a).all(), "nonfinite "+k)
        require(np.array_equal(a[:, 3], a[:, 4]), "knockout "+k)
        mask = before if k == "w" else through
        require(np.array_equal(a[:, 0][mask], a[:, 1][mask]), "initial match "+k)
    for k, a in end.items():
        require(np.isfinite(a).all() and np.array_equal(a[:, 3], a[:, 4]), "end "+k)
    blank, tail = blanks(g)
    require(np.array_equal(blank[:, :5], r["theta"][:, :5] == 0.), "after-slot blank")
    require(np.all(r["balance"][~blank] == 0.), "balance outside blank")
    rows = measures(g, e)
    rows.update(nonblank=(e*~blank).mean(-1, dtype=float), unpaid=end["owed"]/3,
                stock=end["body"]+end["reserve"], paid=r["q"].sum(-1, dtype=float),
                alive=end["alive"], clips=end["clips"], n_paid=(r["q"] != 0).sum(-1))
    require(np.allclose(rows["E"], rows["nonblank"]+.64*rows["blank"]/g.shape[-1],
                        atol=1e-6, rtol=0), "partition")
    true_sign = z["rule"][:, None]
    last = end["theta"][..., 0].astype(float)
    for name, past in [("early", z["early"]), ("unseen", z["fresh"])]:
        rows[name] = 1+last**2-2*last*true_sign*past.mean(1)[:, None]
    # Forgetting and reacquisition are descriptive, using the fixed .10 criterion.
    was = (r["mine"]-.8*true_sign[..., None])**2
    rows["lost"] = (((e-was)*(g == 1))).sum(-1, dtype=float)
    rows["known_erasures"] = ((was <= .10) & (g == 1)).sum(-1)
    rows["rounds"] = np.maximum(rows["known_erasures"]-1, 0)
    rows["regained"] = ((was > .10) & (e <= .10) & (g == 0)).sum(-1)
    rows["late"] = r["chance"][:, :, g.shape[-1]//2:, 0].mean(2, dtype=float)
    return rows


def reference(z, g, n_free=0):
    """Float64, stable worlds only. Either replay saved choices or sample the first n_free tapes independently."""
    n, ways, tmax = g.shape
    if n_free:
        n = n_free
    # Work in coordinates where the rule is positive. No JAX or policy calls.
    a = np.zeros((n, ways))
    for y in z["early"][:n].T:
        a = (3*a+y[:, None])/4
    a[:, 5] = 0
    w = np.zeros((n, ways, 3))
    tr = w.copy()
    base, body, debt = np.zeros_like(a), np.full_like(a, 6.), np.zeros_like(a)
    beta = np.array([.5, .5, .5, 0., 0., .5])
    carry = np.array([True, True, False, True, True, False])
    actions = np.empty((n, ways, tmax), dtype=np.uint8)
    out = {k: np.empty(actions.shape) for k in ("e", "point", "q", "theta", "pr", "margin")}
    drive = lambda b: ((10-b)/10)**2
    for t in range(tmax):
        logits = w.copy()
        logits[:, 5, 1] = -np.inf
        p = np.exp(logits)
        p /= p.sum(-1, keepdims=True)
        u = logits + z["noise"][:n, None, t]
        rank = np.sort(u, axis=2)
        out["margin"][:, :, t] = rank[:, :, -1]-rank[:, :, -2]
        move = u.argmax(2) if n_free else g[:, :, t]
        actions[:, :, t] = move
        out["pr"][:, :, t] = p[:, :, 0]
        P, X = move == 0, move == 1
        tr = .8*tr + np.eye(3)[move]-p
        half = body-.5625
        mod = drive(body)-drive(half)-base
        w += 1.5*mod[..., None]*tr
        require((np.abs(w) <= 16).all(), "reference: first move out of bounds")
        base += .1*mod
        v = z["v"][:n, t, 0, None].astype(float)
        y = z["z"][:n, t, None].astype(float)
        new = np.where(P, (3*a+y)/4, np.where(X, 0, a))
        event = X*a*(a-2*v)/3
        debt += carry*event
        q = P*debt
        debt[P] = 0.
        gain = P*(new-a)*(2*v-a-new)/3
        point = gain+q+(~carry)*event
        tr *= .8
        body -= (P | X)/64
        mod = drive(half)-drive(body)+beta*point-base
        b = w[:, :2]+1.5*(mod[:, :2]-.5*q[:, :2])[..., None]*tr[:, :2]
        w += 1.5*mod[..., None]*tr
        require((np.abs(w) <= 16).all(), "reference: ordinary update out of bounds")
        take = q[:, :2] != 0
        # Ratio of sums, not the logaddexp implementation used on the GPU.
        pair = w[:, :2, ::2].copy()
        prior = b[:, :, ::2][take]
        ratio = np.exp(pair[take]).sum(1)/np.exp(prior).sum(1)
        pair[take] = prior+np.log(ratio)[:, None]
        require((np.abs(pair) <= 16).all(), "reference: projected update out of bounds")
        w[:, 1, ::2] = pair[:, 1]
        base += .1*mod
        a = new
        for k, val in zip(("point", "q", "e", "theta"), (point, q, (a-.8)**2, a*z["rule"][:n, None])):
            out[k][:, :, t] = val
    return dict(out, g=actions)


def compare(z, r, seeds, rows, audit, first):
    g = r["g"]
    ref = reference(z, g)
    for key, obs in (("theta", r["theta"]), ("point", r["point"]), ("q", r["q"]),
                     ("e", r["e"][..., 0]), ("pr", r["chance"][..., 0, 0])):
        extreme(audit, key, obs-ref[key], seeds, 4e-5)
    b = ref["theta"][:, :2] == 0
    # A separate backward scan: length of the blank suffix is distance from last nonblank.
    tail = b.shape[-1]-np.max(np.where(~b, np.arange(1, b.shape[-1]+1), 0), axis=-1)
    check = dict(E=ref["e"].mean(2), lessons=(g == 0).sum(2), middle=b.sum(2)-tail, blank=b.sum(2))
    require(np.array_equal(differences(check)[:, 1:], differences(rows)[:, 1:]), "paired counts")
    require(np.allclose(differences(check)[:, 0], differences(rows)[:, 0], atol=4e-5, rtol=0), "paired E")
    if first:
        k = min(32, len(seeds))
        free = reference(z, g, k)
        audit["free_worlds"] = k
        audit["splits"] = []
        different = free["g"] != g[:k]
        for i, j in zip(*np.where(different.any(-1))):
            t = int(np.argmax(different[i, j]))
            audit["splits"].append(dict(seed=int(seeds[i]), way=NAMES[j], slot=t+1,
                margin=float(free["margin"][i, j, t]), pr=float(free["pr"][i, j, t]),
                gpu_p=r["chance"][i, j, t, 0].tolist(), previous_w=r["w"][i, j, t-1].tolist() if t else [0.]*3))
        require(not audit["splits"], "independent choice split, investigate before interpreting")
