"""Replay the mean future of one archived 19C state. Runs no policy; reads the saved record."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from replay_forager import font, S
from replay_paid_cue import BG, CARD, INSET, TEXT, MUTED, GOLD, RED

W, H = 1080, 620
GREEN = "#5ae2bf"
ROOMS = list(range(1, 17))+list(range(18, 65, 2))


def load(root):
    with np.load(root/"lasting.npz") as z:
        return {k: z[k] for k in ("seed", "ready", "hold/weights", "hold/rich", "swap/rich")}


def examples(z):
    """First state with a real one-room difference, and the first whose answer still pays after the swap."""
    side = np.sign(z["hold/rich"][:, 0])
    total = side*z["swap/rich"][:, :16].sum(1)
    ok = z["ready"] & (np.abs(z["hold/rich"][:, 0]) >= .001)
    odd = ok & (total > 0)
    return dict(first=int(np.argmax(ok)), exception=int(np.argmax(odd)) if odd.any() else None)


def state(z, i):
    rng = np.random.default_rng(int(z["seed"][i]))     # the cue is drawn before any room
    rng.permutation(3), rng.integers(0, 2)
    cue = rng.permutation(3)
    side = np.sign(float(z["hold/rich"][i, 0]))
    tilt = z["hold/weights"][i][:, cue]*side            # rich, poor, between in room 1
    return dict(use=side > 0, tilt=tilt, hold=side*z["hold/rich"][i]*1000, swap=side*z["swap/rich"][i]*1000)


def frame(x, i, h):
    im = Image.new("RGB", (W*S, H*S), BG)
    d = ImageDraw.Draw(im)

    def label(a, b, s, size=15, color=TEXT, anchor="lm"):
        d.text((a*S, b*S), s, font=font(size), fill=color, anchor=anchor)

    def box(a, b, w, t, color, r=8):
        d.rounded_rectangle([a*S, b*S, (a+w)*S, (b+t)*S], r*S, fill=color)
    label(24, 32, "実験19C　一度の選択は、その後どうなるか", 21)
    label(W-24, 32, f"状態 {i}　｜　{h:02d} / 64 室", 16, GOLD, "rm")
    box(24, 62, W-48, 150, CARD, 10)
    label(42, 84, f"最初の一室で得になる方（点を{'通す' if x['use'] else '止める'}）を選んだ。選ばなかった場合との、重みの差", 15, MUTED)
    top = 1.15*np.abs(x["tilt"]).max()
    for k, (name, color) in enumerate((("1室目に豊富だった入口", GREEN), ("1室目に乏しかった入口", RED), ("中間の入口", MUTED))):
        y, v = 112+32*k, x["tilt"][h-1, k]
        label(42, y+10, name, 14)
        box(260, y, 600, 20, INSET, 4)
        a, b = sorted((560, 560+300*v/top))
        d.rectangle([a*S, y*S, b*S, (y+20)*S], fill=color)
        d.line([560*S, y*S, 560*S, (y+20)*S], fill=TEXT, width=S)
        label(1034, y+10, f"{v:+.3f}", 14, anchor="rm")
    both = np.concatenate([np.cumsum(x["hold"]), np.cumsum(x["swap"]), [0]])
    low, high = both.min(), both.max()
    pad = .08*(high-low)
    low, high = low-pad, high+pad
    for c, (key, title) in enumerate((("hold", "世界が続く"), ("swap", "2室目から豊富と乏しいが入れ替わる"))):
        a, total = 24+522*c, np.cumsum(x[key])
        box(a, 226, 510, 340, CARD, 10)
        label(a+18, 250, title, 17)
        now = "いまの豊富な入口：" + ("1室目と同じ" if key == "hold" or h == 1 else "1室目に乏しかった方")
        label(a+18, 276, now, 13, MUTED)

        def at(room, v):
            return (a+28+454*(room-1)/63)*S, (536-226*(v-low)/(high-low))*S
        d.line([at(1, 0), at(64, 0)], fill="#4c647b", width=S)
        pts = [at(r+1, total[r]) for r in range(h)]
        color = GREEN if total[h-1] >= 0 else RED
        if len(pts) > 1:
            d.line(pts, fill=color, width=3*S, joint="curve")
        px, py = pts[-1]
        d.ellipse([px-5*S, py-5*S, px+5*S, py+5*S], fill=color)
        label(a+492, 250, f"合計 {total[h-1]:+.0f}", 18, color, "rm")
        label(a+18, 551, "豊富な餌に当たる回数の差（1,000回あたり、ここまでの合計）", 12, MUTED)
    label(24, 592, "64通りの未来の平均。選んだ理由が消えた後も、重みの差は残る。", 14, MUTED)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--example", choices=("first", "exception"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--still", action="store_true", help="save the last frame only")
    a = parser.parse_args()
    z = load(a.root)
    i = examples(z)[a.example]
    if i is None:
        raise SystemExit("no such state in this record")
    x = state(z, i)
    print("state", i, "seed", int(z["seed"][i]))
    if a.dry_run:
        print("dry-run shape", np.asarray(frame(x, i, 64))[None].shape, "VRAM=0 MiB (CPU)")
    elif a.still:
        frame(x, i, 64).save(a.output)
    else:
        palette = frame(x, i, 64).quantize(64, dither=Image.Dither.NONE)      # one palette for every frame
        frames = [frame(x, i, h).quantize(palette=palette, dither=Image.Dither.NONE) for h in ROOMS]
        times = [1500]+[380]*15+[130]*(len(ROOMS)-17)+[3500]
        frames[0].save(a.output, save_all=True, append_images=frames[1:], duration=times, loop=0)


if __name__ == "__main__":
    main()
