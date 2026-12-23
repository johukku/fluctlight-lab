"""Float64 NumPy reconstruction of experiment 19 from its inputs. No JAX, no recorded state.

Traces and baselines are explicit sums over the past, not the recursions used by the model.
Recorded choices are consulted only when this calculation is within a stated distance of a tie.
"""
import numpy as np

TIE_ACTION, TIE_LOSS, TIE_STEP, TOL = 2e-5, 1e-7, 1e-6, 2e-5


def softmax(w):
    e = np.exp(w - w.max(-1, keepdims=True))
    return e/e.sum(-1, keepdims=True)


def deficit(body):
    return np.maximum(0., 1. - body/10.)**2


def move(body, reserve, meal):
    """One eating or empty move: fill the body, pay .5625, then lift the body towards 1."""
    taken = np.minimum(meal, 10. - body)
    body, reserve = body + taken - .5625, reserve + meal - taken
    lift = np.clip(1. - body, 0., reserve)
    if (body + reserve <= 0).any():
        raise AssertionError("unexpected death in reference")
    return body + lift, reserve - lift


class Audit:
    def __init__(self):
        self.error, self.ties = 0., {}

    def close(self, name, got, want):
        gap = float(np.max(np.abs(np.asarray(got, float) - want))) if np.size(want) else 0.
        if not gap <= TOL:
            raise AssertionError(f"{name}: max difference {gap:.3g}")
        self.error = max(self.error, gap)

    def same(self, name, got, want):
        if not np.array_equal(got, want):
            raise AssertionError(f"{name}: {np.sum(np.asarray(got) != want)} mismatches")

    def pick(self, name, got, want, margin, width):
        """Return the recorded choice, allowing a mismatch only next to a tie."""
        off = np.asarray(got) != want
        if (off & (np.abs(margin) > width)).any():
            raise AssertionError(f"{name}: {np.sum(off & (np.abs(margin) > width))} wrong choices")
        self.ties[name] = self.ties.get(name, 0) + int(off.sum())
        return np.asarray(got)


class Mind:
    """Weights, every past score, every past reward, predictor, body."""
    def __init__(self, n):
        self.w, self.scores, self.rewards = np.zeros((n, 6)), [], []
        self.body, self.reserve = np.full(n, 6.), np.full(n, 2.)
        self.theta, self.held, self.count = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3), int)

    def copy(self, rows=slice(None)):
        o = Mind(0)
        for k in ("w", "body", "reserve", "theta", "held", "count"):
            setattr(o, k, getattr(self, k)[rows].copy())
        o.scores, o.rewards = [a[rows] for a in self.scores], [a[rows] for a in self.rewards]
        return o

    def trace(self):
        m = len(self.scores)
        return sum(.8**(m-1-k)*s for k, s in enumerate(self.scores))

    def base(self):
        m = len(self.rewards)
        return sum((.1*.9**(m-1-k)*r for k, r in enumerate(self.rewards)), np.zeros(len(self.w)))

    def learn(self, reward):
        step = 1.5*(reward - self.base())
        self.w = np.clip(self.w + step[:, None]*self.trace(), -16, 16)
        self.rewards.append(reward)


def room(mind, audit, tag, forced, x, y3, draws, meals, rec):
    """Live through one room up to the last update; return that update's ingredients."""
    n = len(x)
    i = np.arange(n)
    prob = softmax(mind.w[:, :3])
    if forced is None:
        z = mind.w[:, :3] + draws[:, :3]
        top = np.sort(z, 1)
        g = audit.pick(tag+" gate", rec["gate"], z.argmax(1), top[:, 2]-top[:, 1], TIE_ACTION)
    else:
        g = forced
        audit.same(tag+" forced gate", rec["gate"], g)
    audit.close(tag+" probs", rec["probs"], prob)
    s = np.zeros((n, 6))
    s[:, :3] = -prob
    s[i, g] += 1
    mind.scores.append(s)
    was = deficit(mind.body)
    mind.body, mind.reserve = move(mind.body, mind.reserve, np.zeros(n))
    mind.learn(was - deficit(mind.body))
    z = mind.w[i, 3+g]*x
    side = audit.pick(tag+" side", rec["side"], (z + draws[:, 3] > 0).astype(int), z + draws[:, 3], TIE_ACTION)
    s = np.zeros((n, 6))
    s[i, 3+g] = (side - 1/(1+np.exp(-z)))*x
    mind.scores.append(s)
    y = y3[i, g]
    audit.same(tag+" seen", rec["seen"], y)
    was = deficit(mind.body)
    mind.body, mind.reserve = move(mind.body, mind.reserve, meals[i, g])
    audit.same(tag+" eaten", rec["eaten"], meals[i, g])
    audit.same(tag+" body", rec["body"], mind.body)
    audit.same(tag+" reserve", rec["reserve"], mind.reserve)
    audit.same(tag+" spent", rec["spent"], np.full(n, 1.125))
    audit.same(tag+" food left", rec["left"], 2*meals.sum(1) - meals[i, g])
    # Odd visits store an example, even visits train and are scored on the stored one.
    seen = np.maximum(1, (mind.count > 0).sum(1))
    old, v, train = mind.theta[i, g], mind.held[i, g], mind.count[i, g] % 2 == 1
    new = np.where(train, .75*old + .25*x*y, old)
    point = np.where(train, ((v-old)**2 - (v-new)**2)/seen, 0.)
    mind.theta[i, g] = new
    mind.held[i, g] = np.where(train, v, x*y)
    mind.count[i, g] += 1
    audit.close(tag+" progress", rec["progress"], point)
    return dict(gate=g, phys=was - deficit(mind.body), point=point)


def check(z, r):
    """Rebuild both paths, the proposals, the forks and the test rooms. Raises on any disagreement."""
    audit, n = Audit(), len(z["seed"])
    i = np.arange(n)
    x, y3, draws = z["marks"].astype(int), z["labels"].astype(int), z["noise"].astype(float)
    u = z["place"][:, 0]
    out = {}
    for name in ("given", "free"):
        rec, mind, past = r[name], Mind(n), []
        for t in range(12):
            seen = {k: v[:, t] for k, v in rec["seen"].items()}
            forced = z["path"][:, t] if name == "given" else None
            now = room(mind, audit, name, forced, x[:, t], y3[:, t], draws[:, t], np.full((n, 3), 1.125), seen)
            count = mind.count.copy()
            count[i, now["gate"]] -= 1
            past.append(dict(now, count=count, mind=mind.copy()))
            mind.learn(now["phys"] + .5*now["point"])
            for key, want in (("weights", mind.w), ("trace", mind.trace()), ("base", mind.base()),
                              ("theta", mind.theta), ("held", mind.held)):
                audit.close(f"{name} {key}", rec["after"][key][:, t], want)
            audit.same(name+" visits", rec["after"]["visits"][:, t], mind.count)
        gates = np.stack([q["gate"] for q in past], 1)
        second = np.stack([(q["gate"] == u) & (q["count"][i, u] == 1) for q in past], 1)
        ready = second & np.stack([(q["count"] > 0).all(1) for q in past], 1)
        audit.same(name+" second", rec["second"], np.where(second.any(1), second.argmax(1), -1))
        audit.same(name+" ready", rec["ready"], ready.any(1))
        if name == "given" and not ready[:, 11].all():
            raise AssertionError("assigned path lacks its opportunity")
        out[name] = dict(ready=ready.any(1), at=ready.argmax(1), gates=gates)
        for t in np.unique(ready.argmax(1)[ready.any(1)]):
            rows = np.flatnonzero(ready.any(1) & (ready.argmax(1) == t))
            audit.same(name+" time", rec["at"][rows], np.full(len(rows), t))
            q = past[t]
            last = np.array([next(g for g in gates[j, :t][::-1] if g != u[j]) for j in rows])
            audit.same(name+" last", rec["last"][rows], last)
            sub = jaxless(rec["fork"], rows)
            fork(audit, name, {k: v[rows] for k, v in z.items()}, q["mind"].copy(rows),
                 q["phys"][rows], q["point"][rows], last, sub)
    return dict(max_error=audit.error, ties=audit.ties, paths=out)


def jaxless(tree, rows):
    return {k: jaxless(v, rows) if isinstance(v, dict) else v[rows] for k, v in tree.items()}


def fork(audit, tag, z, mind, phys, point, last, rec):
    n = len(phys)
    i = np.arange(n)
    e, b, coin = mind.trace(), mind.base(), z["coin"]
    audit.close(tag+" point 7/48", point, 7/48)
    audit.same(tag+" own last", rec["own"]["last"], last)
    audit.same(tag+" own gate", rec["own"]["gate"], z["place"][:, 0])
    for key, want in dict(weights=mind.w, trace=e, base=b, phys=phys, point=point,
                          body=mind.body, reserve=mind.reserve).items():
        audit.close(f"{tag} own {key}", rec["own"][key], want)
    off = np.clip(mind.w + (1.5*(phys-b))[:, None]*e, -16, 16)
    on = np.clip(mind.w + (1.5*(phys+.5*point-b))[:, None]*e, -16, 16)
    d, plain = (on-off)[:, :3], softmax(off[:, :3])
    guess = plain*(1 + d - (plain*d).sum(1, keepdims=True))
    if (guess < 0).any():
        guess = np.maximum(guess, 0)
        guess /= guess.sum(1, keepdims=True)
    half = move(mind.body, mind.reserve, np.zeros(n))
    rich, poor = (deficit(move(*half, np.full(n, m))[0]) for m in (1.25, 1.))
    names = ("predict", "cut", "swap", "update", "recent", "against", "point", "place", "on", "off")
    for w, sign in enumerate((1, -1)):
        cue = sign*z["cue"]
        view = {k: v[:, w] for k, v in rec["view"].items()}
        cost = np.where(cue > 0, rich[:, None], np.where(cue < 0, poor[:, None], (rich+poor)[:, None]/2))
        gain = ((guess - plain)*cost).sum(1)      # negative: passing the point looks better
        for key, want in dict(plain=plain, guess=guess, d=d, need_rich=rich, need_poor=poor,
                              loss_on=(guess*cost).sum(1), loss_off=(plain*cost).sum(1)).items():
            audit.close(f"{tag} view {key}", view[key], want)
        good, bad = cue.argmax(1), cue.argmin(1)
        lead = d[i, good] - d[i, bad]
        got = dict(zip(names, rec["choice"][:, w].T, strict=True))

        def rule(m):
            return np.where(m > 0, 1, np.where(m < 0, 0, coin))
        audit.pick(tag+" predict", got["predict"], rule(-gain), gain, TIE_LOSS)
        audit.pick(tag+" swap", got["swap"], rule(gain), gain, TIE_LOSS)
        audit.pick(tag+" update", got["update"], rule(lead), lead, TIE_STEP)
        for key, want in dict(cut=coin, recent=(cue[i, last] > 0).astype(int),
                              against=(cue[i, last] < 0).astype(int), point=np.ones(n),
                              place=coin, on=np.ones(n), off=np.zeros(n)).items():
            audit.same(f"{tag} {key}", got[key], want)
    for kind, passed in (("real", (1, 0)), ("fake", (1, 1))):
        for a, use in enumerate(passed):
            after = mind.copy()
            after.learn(phys + .5*point*use)
            branch = jaxless(rec[kind], (slice(None), a))
            audit.close(tag+" branch weights", branch["life"]["weights"], on if use else off)
            audit.close(tag+" branch base", branch["life"]["base"], after.base())
            for j, m in enumerate((1.25, 1.)):
                b1, s1 = move(*half, np.full(n, m))
                audit.same(tag+" end body", branch["end_body"][:, :, j], np.repeat(b1[:, None], 3, 1))
                audit.same(tag+" end reserve", branch["end_reserve"][:, :, j], np.repeat(s1[:, None], 3, 1))
            for w, sign in enumerate((1, -1)):
                cue = sign*z["cue"]
                meals = np.where(cue > 0, 1.25, np.where(cue < 0, 1., np.where(z["lot"] == 1, 1.25, 1.)[:, None]))
                nxt = after.copy()
                seen = {k: v[:, w] for k, v in branch["room"].items()}
                last_step = room(nxt, audit, tag+" test", None, z["marks"][:, 12].astype(int),
                                 z["labels"][:, 12].astype(int), z["noise"][:, 12].astype(float), meals, seen)
                nxt.learn(last_step["phys"] + .5*last_step["point"])
                audit.close(tag+" test weights", seen["end_weights"], nxt.w)
                audit.close(tag+" test base", seen["end_base"], nxt.base())
