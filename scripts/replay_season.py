"""Compare full versus held weights after the archived A to B switch."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import replay_forager as r


from replay_nutrient import history


def load(root, i):
    info = json.loads((root / "summary.json").read_text())
    if info["stage"] != "confirm" or info["status"] != "ok" or not 0 <= i < info["n"]:
        raise ValueError("expected valid confirmation index")
    with np.load(root / "inputs.npz") as inputs:
        if inputs["seed"][i] != 29_000_000+i:
            raise ValueError("index/seed mismatch")
        labels = inputs["labels"][i]
    with (root / "paired.csv").open() as stream:
        record = list(csv.DictReader(stream))[i]
    if int(record["index"]) != i:
        raise ValueError("row mismatch")
    histories = []
    fields = "action y x body reserve alive food_total consumed eaten here".split()
    with np.load(root / "traces_flip_A.npz") as z:
        for xy in ("full", "hold"):
            states = history(labels, {k: z[f"{xy}_{k}"][i] for k in fields}, season=True)
            if states[-1][0]["cum_eaten"] - states[14][0]["cum_eaten"] != float(record["flip_A_"+xy]):
                raise ValueError("total mismatch")
            histories.append(states)
    pairs = []
    for pair in zip(*histories, strict=True):
        pairs.append(pair)
        if not any(state[0]["alive"] for state in pair):
            break
    return pairs


def render(pair, i, scale, first):
    t = pair[0][0]["t"]
    im = Image.new("RGB", (r.W*r.S, r.H*r.S), r.BG)
    d = ImageDraw.Draw(im)

    def text(x, y, s, size, color, anchor="lm"):
        d.text((x*r.S, y*r.S), s, font=r.font(size), fill=color, anchor=anchor)

    after = t > 14
    title = "反転後　B に栄養" if after else "反転前　A に栄養"
    text(27, 30, "実験13　｜　"+title, 20, r.TEXT)
    text(840, 30, f"組 {i}　　{t:02} / 96 手", 17, r.MINT, "rm")
    text(27, 58, "15手目に見た目が入れ替わる　／　累積は開始から", 14, r.MUTED)
    event = "最後まで同じ行動" if first is None else f"初めて行動が分かれるのは {first} 手目"
    text(840, 58, event, 14, r.GOLD if t == first else r.MUTED, "rm")
    for state, gx, title, color in zip(pair, [r.GX_LEFT, r.GX_RIGHT],
                                      ["全更新", "14手後に更新停止"], [r.MINT, r.SKY], strict=True):
        c = state[0]["consumed"]
        label = " AB"[c]+"を食べる" if c else r._action_label(state)
        r.draw_panel(d, gx, title, label, color, state, bar_scale=scale, sub_size=15)
    text(28, 618, "黄の丸　A（0）" if after else "黄の丸　A（+3）", 14, r.GOLD)
    text(220, 618, "紫の四角　B（+3）" if after else "紫の四角　B（0）", 14, "#d5b7ff")
    text(839, 618, "緑の個体　／　青枠は視野　／　線は歩いた道", 14, r.MUTED, "rm")
    return im.resize((r.W, r.H), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    pairs = load(args.root, args.index)
    scale = r.energy_bar_scale(pairs)
    first = next((t for t, (a,b) in enumerate(pairs) if a[0]["action"] != b[0]["action"]), None)
    frames = [render(p, args.index, scale, first) for p in (pairs[:2] if args.dry_run else pairs)]
    if args.dry_run:
        print("dry-run", len(frames), "shape", (r.H, r.W, 3), "VRAM=0 MiB (CPU)")
        return
    times = r.frame_durations(len(frames))
    if first is not None:
        times[first-1] = max(640, times[first-1])
        times[first] = 1800
    times[14] = 1250
    times[15] = 1800
    times[-1] = 2200
    args.output.parent.mkdir(exist_ok=True, parents=True)
    frames[0].save(args.output, save_all=True, append_images=frames[1:], duration=times, loop=0)


if __name__ == "__main__":
    main()
