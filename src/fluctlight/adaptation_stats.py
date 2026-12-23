"""Paired contrasts and predeclared decision rules. One independent row per world set."""
import math
import numpy as np

from fluctlight.nutrient_stats import stats

CELLS = {
    "a": ("flip", "stay", "stop", "hold", "late", "flat"),
    "b": tuple(w+"_"+m for w in ("rule","same") for m in
               ("save_on","save_off","train_on","train_off")),
}
KEYS = {"a": ("induction","adaptation","reversal"), "b": ("save","train","order")}
TARGET = {"a": .45, "b": .20}
SEED = {"a": 170001, "b": 170002}
UNIT = 100/128


def contrasts(study, cols):
    def rate(name, role="K", blocks=(2,3)):
        return 100*sum(cols[f"{name}_{role}{j}"] for j in blocks)/(64*len(blocks))

    if study == "a":
        def old(name):
            return rate(name,"U",(1,))-rate(name,"K",(1,))

        diff = rate("flip")-rate("stop")
        return dict(induction=old("flip")-old("flat"), adaptation=diff,
                    reversal=rate("flip","K",(3,))-rate("flip","U",(3,)),
                    pre=old("flip"), interaction=diff-rate("stay")+rate("hold"),
                    versus_stay=rate("flip")-rate("stay"),
                    neutral=rate("late")-rate("flat"),
                    post_gap=rate("flip")-rate("flip","U"),
                    late_gap=rate("late","K",(3,))-rate("late","U",(3,)))
    s = rate("rule_save_on")-rate("rule_save_off")
    t = rate("rule_train_on")-rate("rule_train_off")
    base = rate("same_save_on")-rate("same_save_off")
    return dict(save=s, train=t, order=s-t, unchanged=base,
                save_specific=s-base, train_specific=t-base,
                save_gap=rate("rule_save_on")-rate("rule_save_on","U"),
                train_gap=rate("rule_train_on")-rate("rule_train_on","U"))


def sizing(study, cols):
    sds = [float(np.std(cols[k],ddof=1)) for k in KEYS[study]]
    raw = 512*math.ceil((2.4*max(sds)/TARGET[study])**2/512)
    n = min(8192, max(4096,raw))
    widths = [2.4*s/math.sqrt(n) for s in sds]
    return dict(n=n, raw=raw, sds=sds, widths=widths, target=TARGET[study],
                shortfall=max(widths)>TARGET[study])


def judge(study, values):
    x = np.column_stack([values[k] for k in KEYS[study]]).astype(float)
    rng = np.random.default_rng(SEED[study])
    n = len(x)
    resampled = np.empty((20000,3))
    for i in range(0,20000,100):
        resampled[i:i+100] = x[rng.integers(n,size=(100,n))].mean(1)
    bounds = np.quantile(resampled,[1/120,119/120],axis=0,method="linear")
    primary = {}
    for j,k in enumerate(KEYS[study]):
        s = stats(x[:,j])
        width = 2.394*s["sd"]/math.sqrt(n)
        normal = [s["mean"]-width,s["mean"]+width]
        lo,hi = bounds[:,j].tolist()
        verdict = "inconclusive"
        if np.ptp(x[:,j]) > 0:
            if min(lo,normal[0]) > 0:
                verdict = "positive"
            elif max(hi,normal[1]) < 0:
                verdict = "negative"
        primary[k] = dict(**s, ci=[lo,hi], normal=normal, verdict=verdict,
                          direction_met=s["mean"]>0)
    other = {k:stats(v) for k,v in values.items() if k not in primary}
    if study == "a":
        passed = (all(p["verdict"]=="positive" for p in primary.values())
                  and other["pre"]["mean"]>0 and other["interaction"]["mean"]>0)
    else:
        passed = (min(primary[k]["ci"][0] for k in ("save","train")) > UNIT
                  and max(map(abs,primary["order"]["ci"])) < UNIT)
    return dict(primary=primary, auxiliary=other, criterion_met=passed)
