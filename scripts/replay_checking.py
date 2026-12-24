"""Replay one archived unit of experiment 22B: the same body, world and draws, learning to pay in two ways.

The unit is fixed by rule: in saved order, the first that lived all 256 days in world B under both ways, with a cue that
tells the truth, and ended with a chance of paying (no odd days before) below one half when learning from the fading
trace and above one half when looking back at night. "loss": the first of them whose life brought less, after paying,
to the one who looks back. "split": the first of them that is not a loss.
Lives are made again from the seed (JAX, GPU) and must equal the archived food, payments and weights.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from replay_forager import font, S
from replay_paid_cue import BG, CARD, INSET, TEXT, MUTED, GOLD, RED

W, H = 1080, 716
GREEN, VIOLET, BLUE = "#5ae2bf", "#b89cff", "#6fb7ff"
WORLD, DAYS, WAYS = 1, 256, ("trace|1", "reflect|1")
TITLES = ("いつもの学び方　その場の感じと、薄れる記憶", "一日の終わりの振り返り　朝の選択を、一日の結果で評価")


def choose(u, kind):
    names, learners = [str(v) for v in u["names"]], [str(v) for v in u["learners"]]
    at, pay = [names.index(k) for k in WAYS], [learners.index(k) for k in WAYS]
    net = u["food"][:, WORLD][:, at]/8-.25*u["paid"][:, WORLD][:, at]
    full = (u["last"][:, WORLD][:, at] == DAYS).all(1)
    w = u["pay"][:, WORLD][:, pay, 0]
    ok = full & (w[:, 0] < 0) & (w[:, 1] > 0)
    lost = ok & (net[:, 1] < net[:, 0])
    hit = lost if kind == "loss" else ok & ~lost
    counts = dict(units=len(ok), lived=int(full.sum()), eligible=int(ok.sum()), loss=int(lost.sum()))
    return (int(np.argmax(hit)) if hit.any() else None), counts


def scene(u, i):
    import jax
    import exp22 as e
    from fluctlight.models import checking as m
    jax.config.update("jax_default_matmul_precision", "highest")
    names, learners = [str(v) for v in u["names"]], [str(v) for v in u["learners"]]
    ways = [e.EXTEND["trace", 1], e.EXTEND["reflect", 1]]
    z, signs, r = e.live(u["seed"][i:i+1], "extend", ways, True, {})
    food, paid = r["food"][0, WORLD].astype(int), r["paid"][0, WORLD]
    pay = r["state"][0, WORLD][..., m.PAY:m.PAY+3]
    for k, name in enumerate(WAYS):
        assert food[k].sum() == u["food"][i, WORLD, names.index(name)] and paid[k].sum() == u["paid"][i, WORLD, names.index(name)]
        assert np.abs(pay[k, -1]-u["pay"][i, WORLD, learners.index(name)]).max() < 1e-4
    gate, lean = r["all_gate"][0, WORLD].reshape(2, DAYS, 16)[:, :, 1], z["leans"][0]
    went = np.take_along_axis(np.broadcast_to(lean, (2, DAYS, 3)), gate[..., None].astype(int), -1)[..., 0]*signs[0, WORLD]
    return dict(unit=i, seed=int(u["seed"][i]), sign=signs[0, WORLD], paid=paid, went=went, net=food/8-.25*paid, chance=1/(1+np.exp(-2*pay.astype(float))))


def frame(x, q):
    im = Image.new("RGB", (W*S, H*S), BG)
    d = ImageDraw.Draw(im)

    def label(a, b, s, size=15, color=TEXT, anchor="lm"):
        d.text((a*S, b*S), s, font=font(size), fill=color, anchor=anchor)
    label(24, 32, "実験22B　確かめる値打ちを、何から学ぶか", 21)
    label(W-24, 32, f"{q:03d} / {DAYS} 日", 18, GOLD, "rm")
    label(24, 66, f"組 {x['unit']}・世界B。体も世界も乱数も同じ。違うのは「朝に払ってよかったか」の学び方だけ。確認料は 0.25", 14, MUTED)
    step = 474/DAYS
    for c in (0, 1):
        a, color = 24+522*c, (GOLD, GREEN)[c]
        d.rounded_rectangle([a*S, 88*S, (a+510)*S, 678*S], 10*S, fill=CARD)
        label(a+18, 112, TITLES[c], 15, color)
        rows = ((np.where(x["sign"] > 0, GREEN, RED), "世界の真相（研究者だけが見る。色の変わり目＝世界が変わった日）"),
                (np.where(x["paid"][c], color, INSET), "朝に確認料を払った日"),
                (np.where(x["went"][c] > 0, GREEN, np.where(x["went"][c] < 0, RED, "#8a97a6")), "その日に12室を過ごした入口（緑＝豊富、灰＝普通、赤＝乏しい）"))
        for k, (values, title) in enumerate(rows):
            y = 138+48*k
            label(a+18, y, title, 12, MUTED)
            d.rectangle([(a+18)*S, (y+12)*S, (a+492)*S, (y+30)*S], fill=INSET)
            for t in range(q):
                d.rectangle([(a+18+step*t)*S, (y+12)*S, (a+18+step*(t+1))*S-1, (y+30)*S], fill=str(values[t]))

        def at(t, v, low, high, y0, y1):
            return (a+18+474*t/DAYS)*S, (y1-(y1-y0)*(v-low)/(high-low))*S
        label(a+18, 290, "本人が払う確率", 12, MUTED)
        for v in (0, .5, 1):
            d.line([at(0, v, 0, 1, 304, 434), at(DAYS, v, 0, 1, 304, 434)], fill="#4c647b" if v == .5 else INSET, width=S)
        for k, tone in ((2, VIOLET), (1, BLUE), (0, TEXT)):
            pts = [at(0, .5, 0, 1, 304, 434)]+[at(t+1, x["chance"][c, t, k], 0, 1, 304, 434) for t in range(q)]
            d.line(pts, fill=tone, width=3*S, joint="curve")
        for k, (name, tone) in enumerate((("いつもどおり", TEXT), ("一度の異変の後", BLUE), ("二度続いた後", VIOLET))):
            label(a+18+160*k, 452, f"{name} {100*x['chance'][c, q-1, k]:.0f}%", 12, tone)
        gap = np.concatenate([[0], np.cumsum(x["net"][1]-x["net"][0])])*(1 if c else -1)
        both = np.concatenate([gap, -gap])
        pad = max(3., .08*np.ptp(both))
        low, high = both.min()-pad, both.max()+pad
        label(a+18, 482, "手取り（食べた量 − 確認料）の、もう一方との差の累計", 12, MUTED)
        d.line([at(0, 0, low, high, 498, 618), at(DAYS, 0, low, high, 498, 618)], fill="#4c647b", width=S)
        d.line([at(t, gap[t], low, high, 498, 618) for t in range(q+1)], fill=color, width=4*S, joint="curve")
        label(a+18, 650, f"手取り {x['net'][c, :q].sum():,.0f}　払った日 {int(x['paid'][c, :q].sum())}", 14)
        label(a+492, 650, f"差 {gap[q]:+,.1f}".replace("-", "−"), 16, GREEN if gap[q] > 0 else RED if gap[q] < 0 else MUTED, "rm")
    label(24, 698, "1日＝16室。1室目は毎日同じ配置で、そこで払うかどうかを決め、2〜13室目は同じ入口に進む。合図の意味も、本人が食べながら学ぶ。", 12, MUTED)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--example", choices=("split", "loss"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--still", action="store_true", help="save the last frame only")
    o = parser.parse_args()
    with np.load(o.root/"units.npz") as z:
        u = {k: z[k] for k in z.files}
    assert json.loads((o.root/"summary.json").read_text())["status"] == "ok"
    i, counts = choose(u, o.example)
    print("counts", counts)
    if i is None:
        raise SystemExit("no such unit in this record")
    x = scene(u, i)
    print("unit", i, "seed", x["seed"], "net trace, reflect", x["net"].sum(1).tolist(), "paid", x["paid"].sum(1).tolist(), "chance", x["chance"][:, -1].round(3).tolist())
    if o.dry_run:
        import jax
        print("dry-run shape", np.asarray(frame(x, DAYS))[None].shape, "peak MiB", round(jax.devices()[0].memory_stats()["peak_bytes_in_use"]/2**20, 1))
    elif o.still:
        frame(x, DAYS).save(o.output)
    else:
        days = [*range(2, 33, 2), *range(36, DAYS+1, 4)]
        palette = frame(x, DAYS).quantize(96, dither=Image.Dither.NONE)      # one palette for every frame
        frames = [frame(x, q).quantize(palette=palette, dither=Image.Dither.NONE) for q in days]
        frames[0].save(o.output, save_all=True, append_images=frames[1:], duration=[900]+[260]*15+[150]*(len(days)-17)+[4500], loop=0)


if __name__ == "__main__":
    main()
