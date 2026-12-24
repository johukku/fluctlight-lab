"""Second calculation of experiments 23, 23B, 23C and of the price test in float64 NumPy. Imports no model code."""
import numpy as np

from fluctlight.checking_reference import Payers
from fluctlight.depth_reference import COST

PER, LOCK, DAYS = 16, 12, 256
PLAIN = ("price", "mode", "table", "limit", "beta", "surprise", "progress", "night_gate", "night_pay", "gain", "useful", "own_cue", "late", "stock")


class Keeper(Payers):
    """Counts what was really burnt for the fee, and decides about paying for all lives at once."""

    def __init__(self, n, way):
        super().__init__(n, {k: way[k] for k in PLAIN})
        self.fee, self.apart = np.zeros(n), np.zeros(n)

    def tie(self, ok, gap, near):
        super().tie(ok, gap, near)
        self.apart += ~ok

    def act(self, meal, extra=0.):
        total, on = self.b+self.s+meal, self.alive.copy()
        out = super().act(meal, extra)
        self.fee += np.where(on, total-self.b-self.s-np.minimum(total, COST), 0.)
        return out

    def wish(self, kind, lean):
        c, mode = self.way["table"][self.i, kind], self.way["mode"]
        assert np.isin(mode, (0, 1)).all()
        with np.errstate(divide="ignore"):
            rule = np.clip(np.log(c)-np.log(1-c), -1e9, 1e9)
        return np.where(mode == 0, self.way["gain"]*self.w[self.i, 11+kind], rule)


def lives(z, cues, signs, way, seen, reload=True, near=1e-3):
    """Follow recorded lives, all arrays [life, ...]. reload: take the recorded state over at every evening."""
    way = {k: np.asarray(v, float) for k, v in way.items()}
    n = len(signs)
    me, i, tally, gift = Keeper(n, way), np.arange(n), np.zeros(n), np.zeros(n)
    counts = way["tally"] > 0
    me.w[:, 11:] = way["born"][:, None]
    out = {k: np.zeros((n, DAYS)) for k in ("food", "alive", "fee", "gift", "body", "pay", "gap", "apart")}
    for d in range(DAYS):
        late = d >= 48
        kind = np.where(late & (way["later"] >= 0), way["later"], way["kind"]).astype(int)
        said, sign, lean = cues[i, kind, d], signs[:, d], z["leans"][:, d]
        rate = way["rate"][:, 0 if d < 48 else 1 if d < 96 else 2]
        me.way["mode"] = np.where(rate >= 0, 1, way["mode"])
        me.way["table"] = np.where(rate[:, None] >= 0, rate[:, None], way["table"])
        back = me.alive & (((way["hungry"] > 0) & late) | ((way["shock"] > 0) & (d == 48)))
        gift = np.where(back, 8-me.b-me.s, 0.)
        me.b, me.s = np.where(back, 6., me.b), np.where(back, 2., me.s)
        me.w[:, 10] = np.where(me.alive & (way["read"] > 0) & (d == 48), way["read"], me.w[:, 10])
        still, mine = counts | ((way["hold"] > 0) & late), me.w[:, 11:].copy()
        me.e[still, 11:] = 0
        fee, apart, at = me.fee.copy(), me.apart.copy(), slice(d*PER, (d+1)*PER)
        gate, side, paid = seen["gate"][:, d], seen["side"][:, d], seen["paid"][:, d]
        gap = np.zeros(n)

        def sync(t):
            nonlocal tally
            me.w[still, 11:], me.e[still, 11:] = mine[still], 0
            if t < PER-1:
                return
            tasted = ((side[:, 1:] >= 0) & (np.take_along_axis(lean, np.maximum(gate[:, 1:], 0).astype(int), 1) != 0)).any(1)
            right = np.where(way["sham"] > 0, cues[:, 0, d], said*sign)*(tasted & paid)
            tally = np.where(counts & me.alive, way["keep"]*tally+np.where(right > 0, way["hit"], np.where(right < 0, way["miss"], 0)), tally)
            me.w[:, 11:] = np.where(counts[:, None], np.clip(way["born"]+tally/2, -16, 16)[:, None], me.w[:, 11:])
            gap[:] = np.where(me.alive, np.abs(me.state()-seen["state"][:, d]).max(1), 0)
            if reload:
                me.load(seen["state"][:, d])
        food = me.day(z["marks"][:, at], z["labels"][:, at], z["noise"][:, at].astype(float), z["pay"][:, d].astype(float), said, lean, sign,
                      gate, side, paid, PER, LOCK, near, sync=sync)
        for k, v in dict(food=food.sum(1), alive=me.alive, fee=me.fee-fee, gift=gift, body=me.b, pay=me.w[:, 11:].sum(1), gap=gap, apart=me.apart-apart).items():
            out[k][:, d] = v
    return dict(out, near=me.near, me=me, tally=tally)


def evenings(kept, z, way, seen, near=1e-3):
    """Follow recorded days of copies in the common body. kept: weights and forecasts, z: the draws, all [copy, ...]."""
    n = len(z["sign"])
    me = Keeper(n, {k: np.broadcast_to(np.asarray(v, float), (n, *np.shape(v)[1:])).copy() for k, v in way.items()})
    me.w, me.th, me.v, me.k = (kept[k].astype(t) for k, t in (("w", float), ("theta", float), ("held", float), ("visits", int)))
    me.says, me.kept, me.heard, me.usual = (kept[k].astype(t) for k, t in (("says", float), ("kept", float), ("heard", int), ("usual", float)))
    me.w[:, 11:], me.past = 0, kept["past"].astype(int)
    food = me.day(z["marks"], z["labels"], z["noise"].astype(float), z["push"], z["said"], z["lean"], z["sign"], seen["gate"], seen["side"], seen["paid"], PER, LOCK, near)
    return dict(locked=food[:, 1:LOCK+1].sum(1), later=food[:, LOCK+1:].sum(1)+food[:, 0], body=me.b, w=me.w, near=me.near, fee=me.fee)
