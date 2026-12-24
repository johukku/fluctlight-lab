"""How near do correct runs come to the limits of the audit? All development units of a part, not only the first ones that a run follows.

PART [first last]     every unit once more in float64. Told: how many units go beyond each limit on the growth of rounding (a run only writes these down), and how
                      near the numbers that do stop a run come to their limits. Seeds of the development only.
--explain PART SEED LIFE   is a difference no more than rounding? The life sixteen times more, all in float64, with the learning rate, the weight of the points,
                      the share of the trace that is left and (a thirtieth of that, at every move) the weights themselves larger or smaller by about a ten-millionth. Rounding explains the record if, at the slot in question, one of these
                      is at least a tenth as far from the plain float64 life as the record is.
--try PART            does this procedure know rounding when it sees it? The slots of the first 128 units where a difference above 0.00001 grew most in one step, and slots drawn by lot."""
import json
import sys
from pathlib import Path

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
import exp25 as e                                                                    # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")


def survey(part, first, last):
    ways, step = e.WAYS[part](), 128
    listed, names, slots, out = list(ways.values()), list(ways), e.SLOTS[part], {}
    for i in range(first, last, step):
        z = e.draw(e.BASE[part][1]*10**6+np.arange(i, i+step), part)
        r, _, full = e.go(z, e.m.stack(listed), True)
        want, d = e.compare(z, r, full, listed, step)
        by = lambda v: v.reshape(step, len(ways))
        got = dict(jump=by(d["jump"]), most=by(d["most"]), lead=by(d["lead"]), above=by(d["lead"] > d["allowed"]), apart=by(d["apart"]),
                   **{"near "+k: by(np.where(d["apart"], 0., v/e.slack(k, d["most"], slots))) for k, v in d["off"].items()})
        if slots > 192:
            pair = [{k: e.whole_parts(k, v) for k, v in side.items()} for side in ({k: r[k] for k in e.KEEP[part] if k in want}, {k: want[k].reshape(step, len(ways), *want[k].shape[1:]) for k in e.KEEP[part] if k in want})]
            if set(pair[0]) == set(e.KEEP[part]):
                x, y = (e.st.COLUMNS[part](e.st.Kept(dict(v, **{"names_"+k: names for k in v}))) for v in pair)
                got["columns"] = x-y
        for k, v in got.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}, names


def tell(part, got, names, first):
    n, group = len(got["jump"]), e.CHECKED[part]
    beyond = dict(jump=got["jump"] >= 1e-5, lead=got["above"])
    if e.SLOTS[part] <= 192:
        beyond["most"] = got["most"] >= 1e-4
    any_ = np.logical_or.reduce(list(beyond.values())).any(1)
    say = dict(part=part, units=n, lives=len(names), lives_apart=int(got["apart"].sum()), units_beyond={k: int(v.any(1).sum()) for k, v in beyond.items()}, lives_beyond={names[j]: int(c) for j, c in enumerate(sum(v.astype(int) for v in beyond.values()).sum(0)) if c},
               which=[(int(e.BASE[part][1]*10**6+first+i), names[j]) for i, j in np.argwhere(np.logical_or.reduce(list(beyond.values())))],
               runs_that_would_have_stopped=f"{sum(any_[i:i+group].any() for i in range(0, n, group))} of {n//group} groups of {group}", largest=dict(jump=float(got["jump"].max()), most=float(got["most"].max()), lead=float(got["lead"].max())),
               share_of_the_limit_that_stops={k[5:]: round(float(v.max()), 3) for k, v in got.items() if k.startswith("near ") and v.max() > .001})
    if "columns" in got:
        x = got["columns"]
        ratios = [np.abs(x[i:i+group].mean(0))/(4*x[i:i+group].std(0, ddof=1)/group**.5+1e-4) for i in range(0, n, group)]
        say["columns: share of the limit that stops"] = [round(float(v), 2) for v in np.max(ratios, 0)]
        say["columns: float32 - float64, all units"] = [f"{m:+.5f}+-{1.96*s/n**.5:.5f}" for m, s in zip(x.mean(0), x.std(0, ddof=1))]
    print(json.dumps(say), flush=True)


def apart(q, chance):
    """Largest difference of log chances at every slot, of one life or of many."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(np.abs(np.log(q)-np.log(chance.astype(float))), posinf=0.).max((-1, -2))


def explain(part, seed, life, slot=None):
    """At the slot where the record grew most beyond its limit, else where it is farthest away, or at a given one."""
    way, z = e.WAYS[part]()[life], e.draw(np.array([seed]), part)
    r, _, full = e.go(z, e.m.stack([way]), True)
    _, d = e.compare(z, r, full, [way], 1)
    how, rng = {k: np.repeat(v, 17).astype(float if k not in e.m.WHOLE else int) for k, v in e.m.stack([way]).items()}, np.random.default_rng(25)
    for k in ("pace", "beta", "left"):
        how[k] = how[k]*(1+1e-7*np.concatenate([[0], rng.normal(size=16)]))
    how["alpha"] = how["alpha"]+3e-9*np.concatenate([[0], rng.normal(size=16)])
    q = e.ref.lives({k: np.repeat(v, 17, 0) for k, v in z.items()}, how)
    record, others = apart(q["chance"][0], full["chance"][0, 0]), apart(q["chance"][1:], q["chance"][0])
    end = min(int(d["at"][0]), e.SLOTS[part]-1)             # as long as both made the same choices
    if slot is None:
        beyond = record[1:end+1]-(2. if way["left"] < .9 else 6.)*np.maximum.accumulate(record)[:end]
        slot = 1+int(beyond.argmax()) if beyond.max() >= 1e-5 else int(record[:end+1].argmax())
    same = (q["g"][1:, :slot] == q["g"][0, :slot]).all(1)    # after another choice a copy lives another life
    sizes = np.where(same, others[:, slot], np.inf)
    return dict(seed=int(seed), life=life, slot=slot, record=float(record[slot]), copies=[float(f"{v:.1e}") for v in np.sort(sizes)], explained=bool((sizes >= record[slot]/10).any()))


def attempt(part):
    ways, n, rng = e.WAYS[part](), 128, np.random.default_rng(25)
    names, base = list(ways), e.BASE[part][1]*10**6
    z = e.draw(base+np.arange(n), part)
    r, _, full = e.go(z, e.m.stack(list(ways.values())), True)
    q = e.follow(z, list(ways.values()), n)
    flat = lambda v: np.asarray(v).reshape(n*len(ways), *v.shape[2:])
    gap, differ = apart(q["chance"], flat(full["chance"])), q["g"] != flat(r["g"])
    together = np.cumsum(differ, 1)-differ == 0
    growth = np.where(together[:, 1:] & (gap[:, 1:] >= 1e-5), gap[:, 1:]/np.maximum(np.maximum.accumulate(gap, 1)[:, :-1], 1e-12), 0.)
    steep = [(int(i), 1+int(growth[i].argmax())) for i in np.argsort(-growth.max(1))[:16] if growth[i].max() > 0]
    where = np.argwhere(growth > 0)
    lot = [(int(i), 1+int(t)) for i, t in where[rng.choice(len(where), min(16, len(where)), replace=False)]] if len(where) else []
    for kind, those in (("steepest", steep), ("by lot", lot)):
        got = [explain(part, base+i//len(ways), names[i % len(ways)], t) for i, t in those]
        ratio = [g["copies"][-1]/g["record"] for g in got]
        print(json.dumps(dict(part=part, kind=kind, explained=f"{sum(g['explained'] for g in got)} of {len(got)}", largest_growth_in_one_step=round(float(growth.max()), 2),
                              farthest_copy_over_record=[float(f"{min(v, 1e9):.2g}") for v in sorted(ratio)])), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--explain":
        print(explain(sys.argv[2], int(sys.argv[3]), sys.argv[4]))
    elif sys.argv[1] == "--try":
        attempt(sys.argv[2])
    else:
        where = [int(v) for v in sys.argv[2:4]] or [0, 1024]
        tell(sys.argv[1], *survey(sys.argv[1], *where), where[0])
