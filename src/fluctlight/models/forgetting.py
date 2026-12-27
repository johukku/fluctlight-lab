"""Can one be paid twice for learning the same thing? (experiments 25 and 25B to 25H)

One number is forecast. A lesson brings two independent examples of its rule: one is kept to test the forecast, the other changes it, and how
much better the forecast then does is the point. The individual may also put its forecast back to zero. Whether that becomes a habit
depends on what the point counts, and on when it arrives.
"""
import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.models import checking, forager as f
from fluctlight.models.foresight import CLIP
from fluctlight.models.knowing import learn, learn_with_raw
from fluctlight.models.paid_cue import drive

T, PERIOD, DRILL = 192, 8, 8
MEAL, PRICE = 1.125, 1/64                                   # of one lesson, and of erasing, sham or not
RATE, TRUE, SLIPS = .25, .8, .1                             # step of the forecast; size of the true mean; share of exceptions
FAVOUR, CLEAR, AFTER = .05, .5, 16                          # point of the control; forecast that feels certain; slots looked at after a turn
KNOWN = (.05, .10, .20)                                     # reducible error at which it counts as learned; the middle one is judged
LESSON, ERASE, REST = range(3)                              # choices. Where life has periods: 0 keeps, 1 erases, and the lesson follows anyway
PERIODS, FREE = range(2)                                    # tasks
GAIN, BALANCE, DEBT, AT_ONCE, OLD_TEST, FIXED, LATER, DELAYED = range(8)      # the point: G, B, D, I, J; a control; the loss of I, but with the next lesson (L), or WAIT slots later whatever is done then (W)
WAIT, HABIT = 3, (2., -2., 0.)                              # of W; weights at birth of one who practises much and hardly ever erases
REAL, SHAM, NONE = range(3)                                 # erasing works, only costs, is not on offer
ALONE, MATCH, COIN, SURE = range(4)                         # which of two sets of weights chooses: always the first; does the hint fit; a coin; am I certain
LEARNED, NEVER, ALWAYS, RULE = range(4)                     # who decides at the opening of a period: the weights, or a fixed answer
STILL, BY_PERIOD, BY_SLOT = range(3)                        # when the rule may turn round
WAY = dict(task=PERIODS, points=GAIN, beta=.5, alpha=0., erase=REAL, cue=ALONE, mind=LEARNED, world=STILL, h=0., taught=1, first=-1, tests=1, favoured=0, reset=0, habit=0,
           left=f.TRACE_DECAY, pace=1.)                      # share of the trace left after one move; learning rate, as a multiple of the usual one
WHOLE = tuple(k for k in WAY if k not in ("beta", "alpha", "h", "left", "pace"))
SHARE = (RATE*(1-RATE)**np.arange(DRILL-1, -1, -1)).astype(np.float32)


def way(**change):
    if set(change)-set(WAY):
        raise ValueError(f"unknown setting: {sorted(set(change)-set(WAY))}")
    return dict(WAY, **change)


def stack(ways):
    return {k: np.array([w[k] for w in ways], np.int32 if k in WHOLE else np.float32) for k in WAY}


def taught(theta, y):
    """The forecast after one more example."""
    return theta+RATE*(y-theta)


def reach(left):
    """How strongly a point changes the weight of its own slot's answer, the usual value included, per unit of the learning rate."""
    return left*(1-f.BASELINE_LR*left/(1-(1-f.BASELINE_LR)*left))


def decide(w_, off, coin, sure):
    """Which set of weights, and the answer of a fixed rule at an opening."""
    which = jnp.select([w_["cue"] == MATCH, w_["cue"] == COIN, w_["cue"] == SURE], [off, coin, sure], False).astype(jnp.int32)
    return which, jnp.select([w_["mind"] == ALWAYS, w_["mind"] == RULE], [1, off.astype(jnp.int32)], 0)


def settlement_update(actual, before, active, corrected):
    """Experiment 26, row order P, X, R. 'before' excludes only the amount carried.

    Project from raw logits. Compare the two policies after enforcing bounds.
    The caller counts ordinary clips. A clip on either side invalidates the audit.
    """
    mass = lambda w: jnp.logaddexp(w[LESSON], w[REST])
    candidate = (before + (mass(actual) - mass(before))).at[ERASE].set(actual[ERASE])
    other = jnp.where(active, candidate, actual)
    ordinary = jnp.clip(actual, -CLIP, CLIP)
    adjusted = jnp.clip(other, -CLIP, CLIP)
    p, q = jax.nn.softmax(ordinary), jax.nn.softmax(adjusted)
    return jnp.where(corrected, adjusted, ordinary), dict(
        px_gap=jnp.abs(p[ERASE] - q[ERASE]),
        odds_gap=jnp.where(active, jnp.abs((adjusted[0]-adjusted[2]) - (before[0]-before[2])), 0.),
        proposal_clip=(jnp.abs(other) > CLIP).any(), ordinary=p, adjusted=q,
        direct=jnp.where(active, actual-before, 0.))


def life(z, w_, settlement=None):
    """z: draws made before birth. Returns the end and every slot, [T, ...].

    Two forecasts run side by side through the same choices and examples: in the first erasing works, in the second it does not.
    The individual owns one of them. The other shows what the same schedule would have left."""
    use = (jnp.arange(z["v"].shape[1]) < w_["tests"])/w_["tests"]
    loss = lambda v, x: (use*(v-x)**2).sum()
    free_task, own = w_["task"] == FREE, jnp.where(w_["erase"] == REAL, 0, 1)
    offered = jnp.array([True, w_["erase"] != NONE, free_task])

    def step(m, t):
        body, reserve = (jnp.where(w_["reset"] > 0, b, m[k]) for k, b in (("body", 6.), ("reserve", 2.)))
        k, opening = t//PERIOD, t % PERIOD == 0
        turned = ((w_["world"] == BY_SLOT) | ((w_["world"] == BY_PERIOD) & opening)) & (z["turn"][t] < w_["h"])
        rule = jnp.where(turned, -m["rule"], m["rule"])
        mean, mine = TRUE*rule, m["theta"][own]
        # what the individual can tell, and the choice
        side = jnp.where(mine == 0, 2*z["coin"][k, 0]-1, jnp.sign(mine))
        which, answer = decide(w_, rule*z["hint"][k] != side, z["coin"][k, 1] == 1, jnp.abs(mine) >= CLEAR)
        level = jnp.where(offered, m["w"], -jnp.inf)
        chance = jax.nn.softmax(level, -1)
        free = (free_task | opening) & (w_["mind"] == LEARNED) & (offered.sum() > 1)
        g = jnp.where(free, jnp.argmax(level[which]+z["noise"][t]), answer*opening)
        g = jnp.where((t == 0) & (w_["first"] >= 0), w_["first"], g)
        # the first move finds nothing
        ok1, b1, s1, _, _, fine1 = checking.eat(m["alive"], body, reserve, jnp.float32(0.), 0.)
        trace = (w_["left"]*m["trace"]).at[which].add(jnp.where(free, jax.nn.one_hot(g, 3)-chance[which], 0.))
        w, base, c1, sound1 = learn(m["w"], w_["pace"]*trace, m["base"], drive(body)-drive(b1), w_["alpha"])
        w, base, trace = (jnp.where(m["alive"], a, m[k_]) for a, k_ in ((w, "w"), (base, "base"), (trace, "trace")))
        # erasing, the lesson, and the point
        erased, lesson = ok1 & (g == ERASE), ok1 & (~free_task | (g == LESSON))
        old = m["theta"]
        left = old.at[0].set(jnp.where(erased, 0., old[0]))
        v, y = (rule*z["v"][t]).astype(jnp.float32), (rule*z["z"][t]).astype(jnp.float32)
        new = jnp.where(lesson, taught(left, y), left)
        a, b, u, exam = m["kept"], left[own], new[own], m["exam"]
        gain = loss(v, b)-loss(v, u)
        fall = jnp.where(erased, loss(v, mine)-loss(v, b), 0.)
        owed = m["owed"]+jnp.where(w_["points"] == LATER, fall, 0.)
        due = jnp.append(m["due"][1:], jnp.where(w_["points"] == DELAYED, fall, 0.))
        after_lesson = jnp.select([w_["points"] == BALANCE, w_["points"] == DEBT, w_["points"] == FIXED],
                                  [loss(exam, a)-loss(v, u), loss(v, a)-loss(v, u), jnp.where(opening, 3*FAVOUR*(g == w_["favoured"]), gain)], gain+owed)
        at_erasing = jnp.select([w_["points"] == AT_ONCE, w_["points"] == OLD_TEST], [loss(v, mine)-loss(v, b), loss(exam, mine)-loss(exam, b)], 0.)
        point = (jnp.where(lesson, after_lesson, 0.)+jnp.where(erased, at_erasing, 0.)+jnp.where(ok1, m["due"][0], 0.))/3
        # the second move: the same meal for everyone
        ok2, b2, s2, _, _, fine2 = checking.eat(ok1, b1, s1, jnp.float32(MEAL), PRICE*(lesson.astype(jnp.float32)+erased))
        trace2 = w_["left"]*trace
        w2, base2, c2, sound2, raw2 = learn_with_raw(
            w, w_["pace"]*trace2, base, drive(b1)-drive(b2)+w_["beta"]*point, w_["alpha"])
        extra = {}
        if settlement is not None:  # 26 uses the single, always selected row 0.
            q = jnp.where(lesson, owed/3, 0.)
            active = (q != 0) & (w_["beta"] != 0)
            signal = drive(b1)-drive(b2) + w_["beta"]*gain/3
            without = (1-w_["alpha"])*w[0] + f.WEIGHT_LR*(signal-base)*w_["pace"]*trace2[0]
            row, extra = settlement_update(raw2[0], without, active, settlement)
            w2 = w2.at[0].set(row)
            extra.update(q=q, theta=new[own], body=b2, reserve=s2, w=w2[0], base=base2,
                         trace=trace2[0], balance=jnp.where(lesson, 0., owed/3), clipped=c1+c2)
        w2, base2, trace2 = (jnp.where(ok1, a_, b_) for a_, b_ in ((w2, w), (base2, base), (trace2, trace)))
        # for the researcher only
        e = lambda x: (x-mean)**2
        since = jnp.where(erased, 0, m["since"]+1)          # slots since the last erasing
        kind = jnp.where(lesson, jnp.where(m["blank"] | erased, 0, 1), 2)              # first lesson after erasing, other lesson, erasing alone or rest
        here = jnp.zeros(3).at[kind].set(1.)
        tested, asked = (use*v).sum(), (use*exam).sum()
        books = m["books"]+jnp.array([
            3*point, jnp.where(lesson, e(a)-m["was"], 0.), jnp.where(lesson, e(b)-e(a), 0.), jnp.where(lesson, 2*(tested-mean)*(u-b), 0.), jnp.where(lesson, 2*(tested-mean)*(u-a), 0.),
            jnp.where(erased, b-mine, 0.)*jnp.where(w_["points"] == OLD_TEST, 2*asked-mine-b, 2*tested-mine-b)])
        now = dict(alive=ok2, body=b2, reserve=s2, w=w2, base=base2, trace=trace2, theta=new, rule=rule,
                   kept=jnp.where(lesson, u, a), exam=jnp.where(lesson, v, exam), owed=jnp.where(lesson, 0., owed), due=due, was=jnp.where(lesson, e(u), m["was"]), books=books, since=since,
                   blank=jnp.where(lesson, False, m["blank"] | erased),
                   fell=m["fell"]+(erased & (e(old)[:, None] <= jnp.array(KNOWN))), lost=m["lost"]+jnp.where(erased, e(0.)-e(old), 0.),
                   push=m["push"]+here[:, None]*f.WEIGHT_LR*w_["pace"]*w_["beta"]*point*trace2.sum(0), points=m["points"]+here*point,
                   counts=m["counts"]+here*(lesson | erased), clips=m["clips"]+c1+c2)
        return now, dict(g=g.astype(jnp.uint8), chance=chance, which=which.astype(jnp.uint8), e=e(new), point=point, mine=mine, rule=m["rule"], turned=turned,
                         ok=fine1 & fine2 & sound1 & sound2, **extra)
    theta = jnp.where(w_["taught"] > 0, (z["early"]*z["rule"]) @ SHARE, 0.)
    exam = (z["rule"]*z["exam"]).astype(jnp.float32)
    zero, first = jnp.zeros((2, 3)), (theta-TRUE*z["rule"])**2
    birth = jnp.where(w_["habit"] > 0, jnp.array([HABIT, HABIT]), zero)
    start = dict(alive=jnp.bool_(True), body=jnp.float32(6.), reserve=jnp.float32(2.), w=birth, base=jnp.float32(0.), trace=zero, theta=jnp.stack([theta, theta]), rule=z["rule"].astype(jnp.int32),
                 kept=theta, exam=exam, owed=jnp.float32(0.), due=jnp.zeros(WAIT), was=first, books=jnp.zeros(6), since=jnp.int32(10**6), blank=jnp.bool_(False), fell=jnp.zeros((2, 3), jnp.int32), lost=jnp.zeros(2),
                 push=jnp.zeros((3, 3)), points=jnp.zeros(3), counts=jnp.zeros(3), clips=jnp.int32(0))
    end, r = jax.lax.scan(step, start, jnp.arange(z["v"].shape[0]))
    # the ledger: the points again, from errors under the true rule and the slips of the test examples
    c = end["books"]
    from_errors = jnp.select([w_["points"] == BALANCE, w_["points"] == DEBT, (w_["points"] == AT_ONCE) | (w_["points"] == OLD_TEST) | (w_["points"] == LATER) | (w_["points"] == DELAYED)],
                             [loss(exam, theta)-loss(end["exam"], end["kept"]), first-end["was"]+c[1]+c[4], first-end["was"]+c[1]+c[2]+c[3]+c[5]-end["owed"]-end["due"].sum()], first-end["was"]+c[1]+c[2]+c[3])
    return dict(end, unbalanced=jnp.where(w_["points"] == FIXED, 0., c[0]-from_errors)), r


def branches(w_, mine, rule, chance):
    """At an opening, before the turn and the hint: what if the rule stays, what if it turns round? Every hint, coin and example is played out on copies.

    mine: own forecast, rule: of the last period, chance: [set, choice], all [opening]. Returns for (stays, turns): chance of erasing, error after the
    first lesson; the same error if the chance of erasing were the mean of the two in both; then error by whether the hint was an exception."""
    works, out = w_["erase"] == REAL, {}
    end, plain, by_hint = [], [], []
    for turn in (1, -1):
        new = rule*turn
        p_hint = []
        for follows in (1, -1):
            total = 0.
            for face in (0, 1):
                for coin in (0, 1):
                    side = jnp.where(mine == 0, 2*face-1, jnp.sign(mine))
                    which, answer = decide(w_, new*follows != side, jnp.full(mine.shape, coin == 1), jnp.abs(mine) >= CLEAR)
                    total = total+.25*jnp.where(w_["mind"] == LEARNED, jnp.take_along_axis(chance[:, :, ERASE], which[:, None], 1)[:, 0], answer)
            p_hint.append(total)
        after = [sum((1-SLIPS if y > 0 else SLIPS)*(taught(jnp.where(works & (choice == ERASE), 0., mine), new*y)-TRUE*new)**2 for y in (1, -1)) for choice in (LESSON, ERASE)]
        with_hint = [p*after[ERASE]+(1-p)*after[LESSON] for p in p_hint]
        end.append((1-SLIPS)*p_hint[0]+SLIPS*p_hint[1])
        plain.append((1-SLIPS)*with_hint[0]+SLIPS*with_hint[1])
        by_hint.append(jnp.stack(with_hint, -1))
        out.setdefault("after", []).append(after)
    q = (end[0]+end[1])/2
    mixed = [q*a[ERASE]+(1-q)*a[LESSON] for a in out["after"]]
    return dict(p=jnp.stack(end, -1), error=jnp.stack(plain, -1), mixed=jnp.stack(mixed, -1), by_hint=jnp.stack(by_hint, -2), worth=mine*rule)


def summary(z, w_, end, r):
    """What is kept of a life. Late: the second half; where life has periods, only their openings for chances."""
    slots = r["g"].shape[0]
    late, opening = jnp.arange(slots) >= slots//2, jnp.arange(slots) % PERIOD == 0
    asked = (w_["task"] == FREE) | opening
    mean = lambda x, on: jnp.tensordot(on.astype(jnp.float32), x, 1)/on.sum()
    turned = jnp.cumsum(r["turned"])
    last = jax.lax.cummax(jnp.where(r["turned"], jnp.arange(slots), -10**6))
    near = (turned > 0) & (jnp.arange(slots)-last < AFTER)
    own = jnp.where(w_["erase"] == REAL, 0, 1)
    mine = r["e"][:, own]
    log_odds = lambda t: jnp.log(r["chance"][t, 0, ERASE])-jnp.log(r["chance"][t, 0, LESSON])
    out = dict(g=r["g"], late=mean(r["chance"], late & asked), early=mean(r["chance"], ~late & asked), end=r["chance"][-1], e=r["e"].mean(0), e_late=mean(r["e"], late), e_end=r["e"][-1],
               known=jnp.stack([(r["e"] <= KNOWN[1]).mean(0), mean(r["e"] <= KNOWN[1], late)]), blank_share=(r["mine"] == 0).mean(),
               e_turned=jnp.where(near.any(), (mine*near).sum()/jnp.maximum(near.sum(), 1), jnp.nan), turns=r["turned"].sum(), odds=jnp.stack([log_odds(1), log_odds(PERIOD)]),
               first=r["point"][0], e_first=mine[jnp.array([0, PERIOD-1])], fell=end["fell"], lost=end["lost"], push=end["push"], points=end["points"], counts=end["counts"],
               clips=end["clips"], w=end["w"], base=end["base"], stock=end["body"]+end["reserve"], alive=end["alive"], ok=r["ok"].all(), unbalanced=end["unbalanced"], since=end["since"], blank=end["blank"])
    at = slots//2+PERIOD*jnp.arange(slots//2//PERIOD)
    b = branches(w_, r["mine"][at], r["rule"][at], r["chance"][at])
    right = (b["worth"] > 0).astype(jnp.float32)
    out.update({"branch_"+k: b[k].mean(0) for k in ("p", "error", "mixed", "by_hint")}, branch_gap_check=(9/16*b["worth"]*TRUE*(b["p"][:, 1]-b["p"][:, 0])-(b["mixed"]-b["error"]).mean(1)),
               branch_right=right.mean(), branch_split=jnp.stack([((b["p"][:, 1]-b["p"][:, 0])*on).sum()/jnp.maximum(on.sum(), 1) for on in (right, 1-right)]))
    return out
