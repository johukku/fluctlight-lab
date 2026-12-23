"""Prespecified paired contrasts and uncertainty for experiment 18."""
import math

import numpy as np

from fluctlight.nutrient_stats import require, stats

SEED = 180001
UNIT = 100 / 128
KEYS = ("A", "B", "D", "G")
MODES = ("save", "old", "train")
CELLS = tuple(f"{world}_{mode}_{use}" for world in ("rule", "same")
              for use in ("on", "off") for mode in MODES)


def contrasts(cols):
    def rate(name):
        return (cols[name+"_K2"] + cols[name+"_K3"]) * UNIT

    p, q, r = [rate(f"rule_{mode}_on") for mode in MODES]
    a, b = p-q, q-r
    values = dict(A=a, B=b, D=a-b, G=p-r)
    require(np.array_equal(a+b, p-r), "decomposition")
    for mode in MODES:
        on = rate(f"rule_{mode}_on")
        values[mode+"_bonus"] = on - rate(f"rule_{mode}_off")
        values[mode+"_specific"] = on - rate(f"same_{mode}_on")
    return values


def sizing(values):
    sd = [float(np.std(values[k], ddof=1)) for k in KEYS]
    raw = 512 * math.ceil((2.5 * max(sd) / .10)**2 / 512)
    n = max(8192, min(18432, raw))
    return dict(n=n, raw=raw, target=.10, sds=sd, widths=[2.5*s/math.sqrt(n) for s in sd])


def classify(lo, hi, normal, constant):
    # Both methods must agree. A point mass in the observed sample does not
    # establish either a nonzero effect or population equivalence.
    if constant:
        return "inconclusive", "inconclusive"
    left, right = min(lo, normal[0]), max(hi, normal[1])
    sign = "positive" if left > 0 else "negative" if right < 0 else "inconclusive"
    if left > UNIT:
        band = "above"
    elif right < -UNIT:
        band = "below"
    elif left > -UNIT and right < UNIT:
        band = "inside"
    else:
        band = "inconclusive"
    return sign, band


def judge(values):
    x = np.column_stack([values[k] for k in KEYS]).astype(float)
    n = len(x)
    rng = np.random.default_rng(SEED)
    draws = np.empty((20000, len(KEYS)))
    for i in range(0, len(draws), 50):
        draws[i:i+50] = x[rng.integers(n, size=(50,n))].mean(1)
    bounds = np.quantile(draws, [.00625, .99375], axis=0, method="linear")
    primary = {}
    for j,k in enumerate(KEYS):
        s = stats(x[:,j])
        half = 2.498 * s["sd"] / math.sqrt(n)
        normal = [s["mean"] - half, s["mean"] + half]
        ci = bounds[:,j].tolist()
        constant = bool(np.ptp(x[:,j]) == 0)
        sign, band = classify(*ci, normal, constant)
        primary[k] = dict(**s, ci=ci, normal=normal, constant=constant, verdict=sign)
        if k != "D":
            primary[k]["band"] = band
    other = {k:stats(v) for k,v in values.items() if k not in primary}
    passed = all(primary[k]["verdict"] == "positive" for k in ("A","D","G"))
    return dict(primary=primary, auxiliary=other, criterion_met=passed)
