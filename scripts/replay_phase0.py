"""Render a pre-recorded 2x2, stationary Phase 0 world. No simulation or GPU."""
import argparse
import csv
import math
import os
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
S = 2
MINT, GOLD, SKY = "#64f5d3", "#ffd078", "#87bcff"
TEXT, MUTED = "#f2fbff", "#a2bdcf"


@lru_cache
def font(size):
    return ImageFont.truetype(os.environ["LAB_JP_FONT"], size * S)


def render(row, seed):
    t, alive = int(row["t"]), int(row["alive"])
    b, reserve, meal = row["body_low"], row["reserve_low"], int(row["food_eaten"])
    im = Image.new("RGB", (840*S, 520*S), "#08141f")
    d = ImageDraw.Draw(im)

    def label(x, y, value, size=17, color=TEXT, anchor="lm"):
        d.text((x*S, y*S), value, font=font(size), fill=color, anchor=anchor)

    def rect(x, y, w, h, color, r=0):
        d.rounded_rectangle((x*S, y*S, (x+w)*S, (y+h)*S), r*S, fill=color)

    def circle(x, y, r, color, border=None):
        d.ellipse(((x-r)*S, (y-r)*S, (x+r)*S, (y+r)*S),
                  fill=color, outline=border, width=S)

    label(30, 35, "FLUCTLIGHT   /   PHASE 0", 17, MINT)
    label(812, 35, f"SEED  {seed:02}      /      STEP  {t:02}  of  40", 17, MUTED, "rm")
    # Slot 0 is the upper-left cell for every live sample in this protocol.
    rect(30, 74, 384, 384, "#204152", 17)
    for i in range(4):
        x, y = 126 + 192*(i % 2), 170 + 192*(i // 2)
        rect(x-95, y-95, 190, 190, "#0f2936" if i == 0 and alive else "#0c202e", 15)
        for a in range(-72, 73, 24):
            for c in range(-72, 73, 24):
                circle(x+a, y+c, 1, "#234051")
        if i or not alive:
            rect(x-5, y, 10, 0.5, "#396075")
            rect(x, y-5, 0.5, 10, "#396075")
    if alive:
        # A constant membrane denotes presence. Core area encodes body energy.
        for r, shade in [(77, "#10323d"), (70, "#113e45"), (63, "#135457")]:
            circle(126, 170, r, shade)
        circle(126, 170, 60, "#0d3e46", MINT)
        circle(126, 170, 55, "#12343e", "#2c777a")
        radius = 51 * math.sqrt(b/10)
        circle(126, 170, radius, "#22b9a5", MINT)
        circle(126-radius*.1, 170-radius*.1, radius*.79, "#51e6c2")
        circle(126-radius*.31, 170-radius*.33, radius*.23, "#a0ffe4")
        # Amber marks show an event within this tick, not leftover food.
        for i in range(meal):
            a = 2*math.pi*i/meal
            circle(126+71*math.cos(a), 170+71*math.sin(a), 6, GOLD)
    state = (f"餌を {meal} 取り込んだ" if meal else "エネルギーが尽きた" if not alive
             else "観察開始" if not t else "蓄えから補給中" if row["refill"] else "代謝中")
    label(452, 95, state, 28, GOLD if meal else MINT if alive else MUTED)
    label(452, 140, f"個体 01    /    {'生存' if alive else '消滅'}      左上のマスに固定", 16, MUTED)
    label(452, 195, "身体", 20, MINT)
    label(812, 195, f"{b:.1f}   /   10", 20, TEXT, "rm")
    rect(452, 220, 360, 11, "#203947", 5)
    if b:
        rect(452, 220, 36*b, 11, MINT, 5)
    label(452, 270, "蓄え", 20, SKY)
    label(812, 270, f"{reserve:.1f}", 20, TEXT, "rm")
    rect(452, 310, 360, 1, "#294453")
    label(452, 347, "同じ身体を別の基準で評価", 18)
    for y, name, key in [(394, "満腹の基準   5", "drive_low"), (434, "満腹の基準 10", "drive_high")]:
        label(452, y, name, 17, MUTED)
        label(812, y, f"空腹度   {row[key]:.3f}" if alive else "空腹度   —", 17, TEXT, "rm")
    label(30, 489, "緑の面積は身体の残量　・　黄色の粒はその時に食べた量　・　移動と学習は未実装", 16, MUTED)
    return im.resize((840, 520), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0, choices=range(10))
    parser.add_argument("--trace", type=Path, default=ROOT/"docs/results/phase0/trace.csv")
    args = parser.parse_args()
    with args.trace.open(newline="") as f:
        rows = [{k: float(v) if v else None for k, v in row.items()}
                for row in csv.DictReader(f) if int(row["seed"]) == args.seed]
    if [r["t"] for r in rows] != list(range(41)) or any(
        r["body_low"] != r["body_high"] or r["reserve_low"] != r["reserve_high"]
        for r in rows
    ):
        raise ValueError("Expected a complete pair with identical physical histories.")
    frames = [render(r, args.seed) for r in rows]
    times = [1300 if r["food_eaten"] or r["t"] in (0, 40) else 350 for r in rows]
    frames[0].save(args.output, save_all=True, append_images=frames[1:],
                   duration=times, loop=0, optimize=True)


if __name__ == "__main__":
    main()
