"""Replay one archived pair of worlds E and L from experiment 20. Runs no policy; reads the saved record.

The example is fixed by rule: the first (pair, future) in saved order whose two worlds start alike and end alike
(both turned, E by room 17, L after room 49), with |delta| >= .01 and at least one room in each world where the
chosen branch and its opposite entered different places. "win": the chosen branch ate no less in both worlds and
more in one. "loss": it ate less in at least one.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from replay_forager import font, S
from replay_paid_cue import BG, CARD, INSET, TEXT, MUTED, GOLD, RED

W, H = 1080, 700
GREEN, GRAY = "#5ae2bf", "#8b9bb0"
ROOMS = list(range(1, 25))+list(range(26, 65, 2))
MARKS = [1, 2, 4, 8, 16, 32, 64]
E, L, LONG, SHORT = 2, 3, 2, 0


def load(root):
    with np.load(root/"units.npz") as z:
        u = {k: z[k] for k in ("seed", "ready", "lean", "see_delta", "see_long", "choice", "food")}
    with np.load(root/"checked.npz") as z:
        c = {k: z[k] for k in ("signs", "gate")}
    return u, c, json.loads((root/"summary.json").read_text())


def eaten(u, c):
    """Food of every saved path in eighths above 1.125 per room: +1, 0, -1. [unit, future, arm, world, room]"""
    n = len(c["gate"])
    lean = np.broadcast_to(u["lean"][:n, None, None, None], (*c["gate"].shape[:4], 3))
    return np.take_along_axis(lean, np.maximum(c["gate"], 0).astype(int), -1)*c["signs"][:, :, None]*(c["gate"] >= 0)


def pairs(u, c):
    """Totals of chosen minus opposite, and which pairs meet the conditions. [unit, future, (E, L)]"""
    n, food = len(c["gate"]), eaten(u, c)
    total = food.sum(-1)[..., [E, L]]
    keep = np.where(u["choice"][:n, None, [E, L], LONG] == 1, 1, -1)
    turn = [(c["signs"][:, :, w] == 1).sum(-1) for w in (E, L)]              # rooms before the change
    moved = (c["gate"][:, :, 0] != c["gate"][:, :, 1]).any(-1)[..., [E, L]].all(-1)
    ok = (turn[0] <= 16) & (turn[1] >= 49) & (turn[1] < 64) & moved & (np.abs(u["see_delta"][:n, None]) >= .01) & u["ready"][:n, None]
    return keep*(total[:, :, 0]-total[:, :, 1]), ok


def choose(u, c, kind):
    d, ok = pairs(u, c)
    hit = ok & ((d.min(-1) >= 0) & (d.max(-1) > 0) if kind == "win" else d.min(-1) < 0)
    counts = dict(eligible=int(ok.sum()), win=int((ok & (d.min(-1) >= 0) & (d.max(-1) > 0)).sum()), loss=int((ok & (d.min(-1) < 0)).sum()),
                  same=int((ok & (d == 0).all(-1)).sum()), of=ok.size)
    return (*np.unravel_index(np.argmax(hit), hit.shape), counts) if hit.any() else (None, None, counts)


def group(u, futures):
    """Mean over all pairs and futures: chosen minus opposite, and the short plan minus its opposite, in food."""
    f = u["food"].astype(float)/8/futures
    d = f[:, 0]-f[:, 1]
    long, short = (np.where(u["choice"][:, :, r, None] == 1, d, -d).mean(0)[[E, L]] for r in (LONG, SHORT))
    return long, short


def frame(x, h):
    im = Image.new("RGB", (W*S, H*S), BG)
    d = ImageDraw.Draw(im)

    def label(a, b, s, size=15, color=TEXT, anchor="lm"):
        d.text((a*S, b*S), s, font=font(size), fill=color, anchor=anchor)

    def box(a, b, w, t, color, r=8):
        d.rounded_rectangle([a*S, b*S, (a+w)*S, (b+t)*S], r*S, fill=color)
    label(24, 32, "実験20　始まりも終わりも同じ。違うのは、いつ変わるか", 21)
    label(W-24, 32, f"{h:02d} / 64 室", 18, GOLD, "rm")
    box(24, 60, W-48, 62, CARD, 10)
    near = "豊富だった入口へ近づく" if x["delta"] > 0 else "豊富だった入口から離れる"
    label(42, 80, f"この個体（組 {x['unit']}・未来 {x['future']}）は、点を通すと、1室目に{near}（次の一室の差 δ={x['delta']:+.4f}）", 14)
    label(42, 104, "過去64期の記録と、自分の学びの薄れ方から、世界ごとに「通す・止める」を先に決めた", 13, MUTED)
    low, high = x["range"]
    for c, name in enumerate(("E　早めに変わりやすい世界", "L　遅くに変わりやすい世界")):
        a = 24+522*c
        box(a, 134, 510, 530, CARD, 10)
        label(a+18, 158, name, 17)
        label(a+492, 158, f"選んだ操作：{'通す' if x['on'][c] else '止める'}", 15, GOLD, "rm")
        same = x["signs"][c, h-1] == 1
        label(a+18, 184, "餌場：1室目と同じ" if same else "餌場：豊富と乏しいが入れ替わった", 13, GREEN if same else RED)
        for row, (key, title) in enumerate((("signs", "餌場"), ("mine", "選んだ操作"), ("other", "逆の操作"))):
            y = 204+44*row
            label(a+18, y+6, title, 12, MUTED)
            for t in range(64):
                v = x[key][c, t] if t < h else None
                color = INSET if v is None else GREEN if v > 0 else RED if v < 0 else GRAY
                left = a+18+7.4*t
                d.rectangle([left*S, (y+16)*S, (left+6.2)*S, (y+32)*S], fill=color)
                if row and v is not None and x["apart"][c, t]:
                    d.rectangle([left*S, (y+34)*S, (left+6.2)*S, (y+36)*S], fill=GOLD)
        got = [x[k][c, :h].sum()/8+1.125*h for k in ("mine", "other")]
        gap = got[0]-got[1]
        label(a+18, 350, f"食べた量　選んだ操作 {got[0]:.3f}　逆の操作 {got[1]:.3f}", 13)
        label(a+492, 350, f"差 {gap:+.3f}", 16, GREEN if gap > 0 else RED if gap < 0 else MUTED, "rm")
        d.line([(a+18)*S, 370*S, (a+492)*S, 370*S], fill=INSET, width=S)
        label(a+18, 388, f"全{x['units']:,}組×{x['futures']}未来の平均（逆の操作との差の累計）", 13)

        def at(room, v):
            return (a+28+454*(room-1)/63)*S, (626-206*(v-low)/(high-low))*S
        d.line([at(1, 0), at(64, 0)], fill="#4c647b", width=S)
        for key, color, width in (("short", GOLD, 2), ("long", GREEN, 4)):
            pts = [at(r, x[key][c][i]) for i, r in enumerate(MARKS) if r <= h]
            if len(pts) > 1:
                d.line(pts, fill=color, width=width*S, joint="curve")
            for px, py in pts:
                d.ellipse([px-width*S, py-width*S, px+width*S, py+width*S], fill=color)
        shown = max(i for i, r in enumerate(MARKS) if r <= h)
        label(a+18, 412, f"長い見積もり {x['long'][c][shown]:+.4f}", 13, GREEN)
        label(a+190, 412, f"一室だけの見積もり {x['short'][c][shown]:+.4f}", 13, GOLD)
        label(a+18, 646, "1室", 11, MUTED)
        label(a+492, 646, "64室", 11, MUTED, "rm")
    label(24, 682, "緑＝豊富・赤＝乏しい・灰＝中間。下の金線は、二つの操作で行き先が分かれた室。上段は一つの未来、下段は全体の平均。", 12, MUTED)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def scene(u, c, s, i, j):
    food, on = eaten(u, c)[i, j][:, [E, L]], u["choice"][i, [E, L], LONG] == 1
    mine = np.where(on[:, None], food[0], food[1])
    long, short = group(u, s["futures"])
    both = np.concatenate([long.ravel(), short.ravel(), [0]])
    pad = .08*np.ptp(both)
    return dict(unit=i, future=j, delta=float(u["see_delta"][i]), on=on, signs=c["signs"][i, j][[E, L]], mine=mine, other=food.sum(0)-mine,
                apart=(c["gate"][i, j, 0] != c["gate"][i, j, 1])[[E, L]], long=long, short=short, units=len(u["seed"]),
                futures=s["futures"], range=(both.min()-pad, both.max()+pad))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--example", choices=("win", "loss"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--still", action="store_true", help="save the last frame only")
    a = parser.parse_args()
    u, c, s = load(a.root)
    i, j, counts = choose(u, c, a.example)
    print("counts", counts)
    if i is None:
        raise SystemExit("no such pair in this record")
    x = scene(u, c, s, int(i), int(j))
    print("pair", i, "future", j, "seed", int(u["seed"][i]))
    if a.dry_run:
        print("dry-run shape", np.asarray(frame(x, 64))[None].shape, "VRAM=0 MiB (CPU)")
    elif a.still:
        frame(x, 64).save(a.output)
    else:
        palette = frame(x, 64).quantize(96, dither=Image.Dither.NONE)         # one palette for every frame
        frames = [frame(x, h).quantize(palette=palette, dither=Image.Dither.NONE) for h in ROOMS]
        times = [1500]+[330]*23+[150]*(len(ROOMS)-25)+[4000]
        frames[0].save(a.output, save_all=True, append_images=frames[1:], duration=times, loop=0)


if __name__ == "__main__":
    main()
