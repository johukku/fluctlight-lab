"""Render a pre-recorded 16x16 Phase 1 trace as an animated GIF. CPU only."""
import argparse
import csv
import math
import os
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

S = 2
W, H = 880, 560
GRID = 16
CELL = 28
GX, GY = 28, 68
MINT, GOLD, SKY = "#64f5d3", "#ffd078", "#87bcff"
TEXT, MUTED = "#f2fbff", "#a2bdcf"
INIT_FOOD = {(8, 8): 1.0, (8, 10): 3.0, (5, 10): 2.0, (5, 7): 4.0}


@lru_cache
def font(size):
    return ImageFont.truetype(os.environ["LAB_JP_FONT"], size * S)


def parse_alive(value):
    s = value.strip().lower()
    if s in ("true", "false"):
        return s == "true"
    return bool(int(float(s)))


def load_trace(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = [
            {
                "t": int(r["t"]),
                "action": r["action"].strip(),
                "y": int(r["y"]),
                "x": int(r["x"]),
                "alive": parse_alive(r["alive"]),
                "body": float(r["body"]),
                "reserve": float(r["reserve"]),
                "eaten": float(r["eaten"]),
                "spent": float(r["spent"]),
                "local_food": float(r["local_food"]),
                "food_total": float(r["food_total"]),
            }
            for r in csv.DictReader(f)
        ]
    if [r["t"] for r in rows] != list(range(37)):
        raise ValueError("Expected 37 rows for t=0..36.")

    food = dict(INIT_FOOD)
    trail = []
    states = []
    for r in rows:
        pos = (r["y"], r["x"])
        if r["eaten"] > 0:
            rem = food.get(pos, 0.0) - r["eaten"]
            if rem < 0:
                raise ValueError(f"Negative food at t={r['t']} pos={pos}: {rem}")
            if rem == 0:
                food.pop(pos, None)
            else:
                food[pos] = rem
        if sum(food.values()) != r["food_total"]:
            raise ValueError(
                f"Food total mismatch at t={r['t']}: "
                f"{sum(food.values())} != {r['food_total']}"
            )
        if r["alive"] and (not trail or trail[-1] != pos):
            trail.append(pos)
        states.append((r, dict(food), list(trail)))
    return states


def cell_center(y, x):
    return GX + (x + 0.5) * CELL, GY + (y + 0.5) * CELL


def render(row, food, trail):
    t, alive = row["t"], row["alive"]
    y, x = row["y"], row["x"]
    b, reserve, eaten = row["body"], row["reserve"], row["eaten"]
    im = Image.new("RGB", (W * S, H * S), "#08141f")
    d = ImageDraw.Draw(im)

    def label(px, py, text, size=16, color=TEXT, anchor="lm"):
        d.text((px * S, py * S), text, font=font(size), fill=color, anchor=anchor)

    def rect(px, py, rw, rh, fill=None, outline=None, r=0, width=1):
        d.rounded_rectangle(
            (px * S, py * S, (px + rw) * S, (py + rh) * S),
            r * S, fill=fill, outline=outline, width=width * S,
        )

    def circle(cx, cy, rad, fill, outline=None):
        d.ellipse(
            ((cx - rad) * S, (cy - rad) * S, (cx + rad) * S, (cy + rad) * S),
            fill=fill, outline=outline, width=S,
        )

    label(28, 34, "FLUCTLIGHT   /   PHASE 1", 17, MINT)
    label(W - 28, 34, f"STEP  {t:02}  /  36", 17, MUTED, "rm")

    # 16x16 world grid
    gw = GRID * CELL
    rect(GX - 6, GY - 6, gw + 12, gw + 12, fill="#0c202e", outline="#204152", r=10, width=2)

    # 3x3 vision field highlight (when alive)
    if alive:
        vx0, vx1 = max(0, x - 1), min(GRID - 1, x + 1)
        vy0, vy1 = max(0, y - 1), min(GRID - 1, y + 1)
        rect(
            GX + vx0 * CELL, GY + vy0 * CELL,
            (vx1 - vx0 + 1) * CELL, (vy1 - vy0 + 1) * CELL,
            fill="#123040",
        )

    for i in range(1, GRID):
        d.line(((GX + i * CELL) * S, GY * S, (GX + i * CELL) * S, (GY + gw) * S), fill="#173242", width=S)
        d.line((GX * S, (GY + i * CELL) * S, (GX + gw) * S, (GY + i * CELL) * S), fill="#173242", width=S)

    # Trajectory
    if len(trail) >= 2:
        pts = [(cx * S, cy * S) for cx, cy in (cell_center(py, px) for py, px in trail)]
        d.line(pts, fill="#2e7c82", width=2 * S, joint="curve")
    for py, px in trail:
        cx, cy = cell_center(py, px)
        circle(cx, cy, 2.5, "#3a9aa0")

    # Remaining food dots
    for (fy, fx), amt in food.items():
        cx, cy = cell_center(fy, fx)
        rad = 4.2 + 2.0 * math.sqrt(amt)
        circle(cx, cy, rad + 2.2, "#3a3522")
        circle(cx, cy, rad, GOLD, "#fff0b8")

    # 3x3 vision frame outline + living agent
    if alive:
        rect(
            GX + vx0 * CELL, GY + vy0 * CELL,
            (vx1 - vx0 + 1) * CELL, (vy1 - vy0 + 1) * CELL,
            outline=SKY, r=3, width=2,
        )
        cx, cy = cell_center(y, x)
        if eaten > 0:
            circle(cx, cy, 13.0, "#3b3a24", GOLD)
        circle(cx, cy, 10.5, "#0d3e46", MINT)
        if b > 0:
            core = 8.5 * math.sqrt(min(b / 10.0, 1.0))
            circle(cx, cy, core, "#22b9a5", MINT)
            circle(cx - core * 0.15, cy - core * 0.15, core * 0.45, "#a0ffe4")

    # Right info panel
    px, pw = 504, W - 532
    rx = px + pw
    if eaten > 0:
        headline, hcolor = f"餌を {eaten:g} 摂取", GOLD
    elif not alive:
        headline, hcolor = "エネルギー枯渇", MUTED
    elif t == 0:
        headline, hcolor = "初期配置", MINT
    elif len(trail) >= 2 and trail[-1] == (y, x) and row["action"] in ("0", "1", "2", "3"):
        headline, hcolor = "移動・代謝", MINT
    else:
        headline, hcolor = "餌なし・代謝", MINT

    label(px, 96, headline, 26, hcolor)
    pos_str = f"({y}, {x})" if alive else "—"
    label(px, 138, f"STEP {t:02} / 36    {'生存' if alive else '消滅'}    位置 {pos_str}", 15, MUTED)

    label(px, 192, "B  身体", 18, MINT)
    label(rx, 192, f"{b:.1f}", 18, TEXT, "rm")
    rect(px, 214, pw, 10, fill="#203947", r=5)
    if b > 0:
        rect(px, 214, pw * min(b / 10.0, 1.0), 10, fill=MINT, r=5)

    label(px, 262, "S  貯蔵", 18, SKY)
    label(rx, 262, f"{reserve:.1f}", 18, TEXT, "rm")
    rect(px, 284, pw, 10, fill="#203947", r=5)
    if reserve > 0:
        rect(px, 284, pw * min(reserve / 10.0, 1.0), 10, fill=SKY, r=5)

    rect(px, 326, pw, 1, fill="#294453")
    label(px, 358, "摂取イベント", 16, MUTED)
    ev_txt = f"+{eaten:g}  @ ({y},{x})" if eaten > 0 else "なし"
    label(rx, 358, ev_txt, 16, GOLD if eaten > 0 else MUTED, "rm")
    label(px, 396, "残存餌の合計", 16, MUTED)
    label(rx, 396, f"{row['food_total']:.1f}", 16, TEXT, "rm")
    label(px, 434, "行動", 16, MUTED)
    action_name = {"": "—", "0": "上", "1": "右", "2": "下", "3": "左", "4": "摂食要求"}
    label(rx, 434, action_name[row["action"]] if alive or row["spent"] else "—", 16, TEXT, "rm")

    rect(px, 470, pw, 42, fill="#102534", outline="#244659", r=8, width=1)
    label(px + pw / 2, 491, "指定経路・学習なし", 17, TEXT, "mm")

    label(28, 538, "黄は餌　・　緑は個体　・　青枠は 3×3 の視野　・　線は通った道", 15, MUTED)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def frame_durations(states):
    death_t = next((r["t"] for r, _, _ in states if not r["alive"]), None)
    times = []
    for i, (r, _, _) in enumerate(states):
        t = r["t"]
        moved = i > 0 and (r["y"], r["x"]) != (states[i - 1][0]["y"], states[i - 1][0]["x"])
        if t == 0 or t == death_t or t == 36:
            times.append(1200)
        elif r["eaten"] > 0:
            times.append(1000)
        elif moved:
            times.append(400)
        else:
            times.append(180)
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Render first 2 frames only.")
    args = parser.parse_args()

    states = load_trace(args.trace)
    if args.dry_run:
        frames = [render(*s) for s in states[:2]]
        w, h = frames[0].size
        print(f"dry-run: frames={len(frames)} shape=({h}, {w}, 3) VRAM=未使用(CPU)")
        return

    frames = [render(*s) for s in states]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.output, save_all=True, append_images=frames[1:],
        duration=frame_durations(states), loop=0, optimize=True,
    )


if __name__ == "__main__":
    main()
