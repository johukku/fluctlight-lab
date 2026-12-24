"""Replay two lives of one archived unit of experiment 21C: the same draws, one life in world A and one in world C.

The unit is fixed by rule: in saved order, the first whose learner lived all 64 periods in A and in C and ended with
a negative weight for one anomaly in A and a positive one in C. "loss": the first of them that ate less than the
individual using only the latest period in both worlds. "win": the first of them that is not a loss.
Lives are made again from the seed (JAX, GPU) and must equal the archived food and weights.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from replay_forager import font, S
from replay_paid_cue import BG, CARD, INSET, TEXT, MUTED, GOLD, RED

W, H = 1080, 700
GREEN, VIOLET = "#5ae2bf", "#b89cff"
A, C = 0, 2


def choose(u, names, kind):
    own, latest = (u["total"][:, :, names.index(k)].astype(int) for k in ("own", "latest"))
    full = (u["last"][:, :, names.index("own")] == 64)[:, [A, C]].all(1)
    ok = full & (u["own_weights"][:, A, 1] < 0) & (u["own_weights"][:, C, 1] > 0)
    lost = ok & (own < latest)[:, [A, C]].all(1)
    hit = lost if kind == "loss" else ok & ~lost
    counts = dict(units=len(ok), lived=int(full.sum()), eligible=int(ok.sum()), loss=int(lost.sum()),
                  more_in_both=int((ok & (own > latest)[:, [A, C]].all(1)).sum()))
    return (int(np.argmax(hit)) if hit.any() else None), counts


def scene(u, s, i):
    import jax
    import exp21 as e
    from fluctlight.models import anomaly as m
    jax.config.update("jax_default_matmul_precision", "highest")
    names = list(s["lives"])
    z, signs, other = e.lives_of(u["seed"][i:i+1])
    uses, waits = (v[[e.LIVES.index((k, 1)) for k in ("own", "latest")]] for v in e.ways())
    r = jax.device_get(e.run_shown(*e.grown(z, signs, other), uses, waits))
    food = r["food"][0].reshape(3, 2, 64, 64).astype(int)
    kept = r["state"][0, :, 0, 64//e.STEP-1::64//e.STEP][..., [6+m.SOURCES.index(k) for k in m.SHAPED]]
    assert np.array_equal(food[:, 0].sum(-1), u["own_food"][i]) and np.array_equal(kept[:, -1], u["own_weights"][i])
    assert np.array_equal(food.sum((-1, -2))[:, 1], u["total"][i, :, names.index("latest")])
    lean = np.repeat(z["leans"][0, :64], 64, 0)
    gate = r["gate"][0].reshape(3, 2, -1)
    at = np.take_along_axis(np.broadcast_to(lean, (3, 2, *lean.shape)), np.maximum(gate, 0)[..., None].astype(int), -1)[..., 0]
    later = np.tile(np.arange(64) > 0, 64)
    tasted = np.where((food.reshape(3, 2, -1) > 0) & later, at, 0).reshape(3, 2, 64, 64)
    sign = signs[0, :, :64]
    seen = np.where((tasted != 0).any(-1), sign[:, None], 0)             # what each of them could know at the period's end
    pay = at.reshape(3, 2, 64, 64)*np.where(np.arange(64) == 0, 1, sign[:, None, :, None])
    rich = ((food > 0) & (pay > 0)).mean(-1)
    return dict(unit=i, seed=int(u["seed"][i]), sign=sign, seen=seen, food=food.sum(-1)/8, weights=kept, rich=rich,
                died=[[int((food[w, k].sum(-1) > 0).sum()) for k in (0, 1)] for w in range(3)])


def shape(s, q):
    """The form of the last periods, as the individual meets it at the start of period q."""
    a, b, c, d = np.concatenate([np.zeros(4, int), s])[q:q+4]
    if b and b == c == -d:
        return 1
    return 2 if a and a == b == -c and c == d else 0


def frame(x, q):
    im = Image.new("RGB", (W*S, H*S), BG)
    d = ImageDraw.Draw(im)

    def label(a, b, s, size=15, color=TEXT, anchor="lm"):
        d.text((a*S, b*S), s, font=font(size), fill=color, anchor=anchor)

    def box(a, b, w, t, color, r=8):
        d.rounded_rectangle([a*S, b*S, (a+w)*S, (b+t)*S], r*S, fill=color)
    label(24, 32, "実験21C　同じ異変でも、育った世界で意味が変わる", 21)
    label(W-24, 32, f"{q:02d} / 64 期", 18, GOLD, "rm")
    label(24, 66, f"組 {x['unit']}（乱数は二つの世界で共通）。異変の意味は教えていない。食べて変わる身体と、予測の上達の点から、重みを自分で学ぶ", 14, MUTED)
    for c, (w, name) in enumerate(((A, "世界A　例外は、たいてい一期で元へ戻る"), (C, "世界C　変わったら、必ずもう一期は続く"))):
        a = 24+522*c
        box(a, 88, 510, 576, CARD, 10)
        label(a+18, 112, name, 17)
        form = shape(x["seen"][w, 0], q-1)
        label(a+18, 138, "この期の始まり：" + ("いつもどおり", "直前に一度の異変", "直前に二度続けて異変")[form], 13, (MUTED, GOLD, VIOLET)[form])
        for row, (values, title) in enumerate(((x["sign"][w], "世界の真相（配置が続く＝緑、入れ替わる＝赤）"), (x["seen"][w, 0], "本人が食べて知ったこと"))):
            y = 160+44*row
            label(a+18, y+4, title, 12, MUTED)
            for t in range(64):
                v = values[t] if t < q else None
                left = a+18+7.4*t
                d.rectangle([left*S, (y+14)*S, (left+6.2)*S, (y+30)*S], fill=INSET if not v else GREEN if v > 0 else RED)
                if row and t < q and shape(x["seen"][w, 0], t):
                    d.rectangle([left*S, (y+32)*S, (left+6.2)*S, (y+35)*S], fill=(GOLD, VIOLET)[shape(x["seen"][w, 0], t)-1])
        one, two = x["weights"][w, q-1, 1:]
        label(a+18, 262, "学んだ重み（上＝新しいほうを信じる、下＝古い判断を保つ）", 12, MUTED)
        top = max(1., float(np.abs(x["weights"][[A, C]][..., 1:]).max()))*1.08

        def at(t, v, low, high, y0, y1):
            return (a+18+474*t/64)*S, (y1-(y1-y0)*(v-low)/(high-low))*S
        d.line([at(0, 0, -top, top, 276, 416), at(64, 0, -top, top, 276, 416)], fill="#4c647b", width=S)
        for k, color in ((1, GOLD), (2, VIOLET)):
            pts = [at(0, 0, -top, top, 276, 416)]+[at(t+1, x["weights"][w, t, k], -top, top, 276, 416) for t in range(q)]
            d.line(pts, fill=color, width=3*S, joint="curve")
        label(a+18, 434, f"一度の異変 {one:+.2f}".replace("-", "−"), 14, GOLD)
        label(a+190, 434, f"二度の異変 {two:+.2f}".replace("-", "−"), 14, VIOLET)
        gap = np.concatenate([[0], np.cumsum(x["food"][w, 0]-x["food"][w, 1])])
        every = np.concatenate([np.cumsum(x["food"][v, 0]-x["food"][v, 1]) for v in (A, C)]+[[0]])
        pad = max(4., .08*np.ptp(every))
        low, high = every.min()-pad, every.max()+pad
        label(a+18, 468, "食べた量の差（直近の期だけを信じる個体との差の累計）", 12, MUTED)
        d.line([at(0, 0, low, high, 482, 610), at(64, 0, low, high, 482, 610)], fill="#4c647b", width=S)
        d.line([at(t, gap[t], low, high, 482, 610) for t in range(q+1)], fill=GREEN, width=4*S, joint="curve")
        mine, theirs = (x["food"][w, k, :q].sum() for k in (0, 1))
        label(a+18, 640, f"学ぶ個体 {mine:,.0f}　直近だけ {theirs:,.0f}", 13)
        if x["died"][w][1] < q:
            label(a+330, 640, f"（第{x['died'][w][1]}期に死亡）", 12, RED, "mm")
        label(a+492, 640, f"差 {gap[q]:+,.0f}".replace("-", "−"), 16, GREEN if gap[q] > 0 else RED if gap[q] < 0 else MUTED, "rm")
    label(24, 682, "帯の下の線：橙＝一度の異変の後の期、紫＝二度続いた後の期。1期＝64室。本人が知るのは二段目だけで、一段目は見えない。", 12, MUTED)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--example", choices=("win", "loss"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--still", action="store_true", help="save the last frame only")
    o = parser.parse_args()
    with np.load(o.root/"units.npz") as z:
        u = {k: z[k] for k in z.files}
    s = json.loads((o.root/"summary.json").read_text())
    i, counts = choose(u, list(s["lives"]), o.example)
    print("counts", counts)
    if i is None:
        raise SystemExit("no such unit in this record")
    x = scene(u, s, i)
    print("unit", i, "seed", x["seed"], "food own, latest", x["food"][[A, C]].sum(-1).tolist(), "weights", x["weights"][[A, C], -1].round(3).tolist())
    if o.dry_run:
        import jax
        print("dry-run shape", np.asarray(frame(x, 64))[None].shape, "peak MiB", round(jax.devices()[0].memory_stats()["peak_bytes_in_use"]/2**20, 1))
    elif o.still:
        frame(x, 64).save(o.output)
    else:
        palette = frame(x, 64).quantize(96, dither=Image.Dither.NONE)         # one palette for every frame
        frames = [frame(x, q).quantize(palette=palette, dither=Image.Dither.NONE) for q in range(1, 65)]
        frames[0].save(o.output, save_all=True, append_images=frames[1:], duration=[900]+[300]*20+[170]*42+[4500], loop=0)


if __name__ == "__main__":
    main()
