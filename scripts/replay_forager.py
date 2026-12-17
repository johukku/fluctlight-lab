"""Render a side-by-side 16x16 reflex vs. three-factor learning replay GIF. CPU only."""
import argparse
import csv
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

S = 2
W, H = 868, 640
GRID = 16
CELL = 24
GW = GRID * CELL
GY = 122
GX_LEFT = 32
GX_RIGHT = GX_LEFT + GW + 36
SEED_OFFSETS = {10: 0, 30: 10}
N_STEPS = 96
INIT_POS = (8, 8)
INIT_BODY = 6.0
INIT_RESERVE = 2.0
GAIN_CHOICES = ("0.25", "1", "2", "4")
GAIN_CONFIRM_SEED_BASE = 20_000_000
REQUIRED_COLS = (
    "seed", "arm", "t", "y", "x", "alive",
    "body", "reserve", "food_total", "action", "eaten", "spent",
)

BG = "#08141f"
MINT, GOLD, SKY = "#64f5d3", "#ffd078", "#87bcff"
TEXT, MUTED, DEAD = "#f2fbff", "#a2bdcf", "#ff8a8a"


@lru_cache
def font(size):
    return ImageFont.truetype(os.environ["LAB_JP_FONT"], size * S)


def parse_float(value, name):
    v = float(value.strip())
    if not math.isfinite(v):
        raise ValueError(f"Non-finite {name}: {value!r}")
    return v


def parse_int(value, name):
    v = parse_float(value, name)
    if not v.is_integer():
        raise ValueError(f"Expected integer for {name}: {value!r}")
    return int(v)


def parse_alive(value):
    s = value.strip().lower()
    if s in ("true", "false"):
        return s == "true"
    v = parse_int(s, "alive")
    if v not in (0, 1):
        raise ValueError(f"Invalid alive value: {value!r}")
    return bool(v)


def load_initial_food(food_path, seed):
    arr = np.load(food_path)
    if arr.ndim != 3 or arr.shape[1:] != (GRID, GRID) or arr.shape[0] not in SEED_OFFSETS:
        raise ValueError(
            f"Expected food.npy shape (10|30, {GRID}, {GRID}), got {arr.shape}"
        )
    n_seeds = arr.shape[0]
    offset = SEED_OFFSETS[n_seeds]
    if not (offset <= seed < offset + n_seeds):
        raise ValueError(
            f"Seed {seed} out of range {offset}..{offset + n_seeds - 1} for shape {arr.shape}"
        )
    grid = np.asarray(arr[seed - offset], dtype=np.float64)
    if not np.all(np.isfinite(grid)):
        raise ValueError(f"Non-finite values in food.npy for seed={seed}")
    valid = np.isclose(grid, 0.0, atol=1e-5) | np.isclose(grid, 3.0, atol=1e-5)
    if not np.all(valid):
        raise ValueError(f"Expected food values to be 0 or 3 for seed={seed}")
    return grid


def build_arm_states(rows, init_grid, arm):
    rows = sorted(rows, key=lambda r: r["t"])
    expected_t = list(range(1, N_STEPS + 1))
    if [r["t"] for r in rows] != expected_t:
        raise ValueError(f"arm={arm}: expected unique t=1..{N_STEPS}, got {len(rows)} rows")

    grid = init_grid.copy()
    init_row = {
        "t": 0, "y": INIT_POS[0], "x": INIT_POS[1], "alive": True,
        "body": INIT_BODY, "reserve": INIT_RESERVE,
        "food_total": float(grid.sum()), "action": "",
        "eaten": 0.0, "spent": 0.0, "cum_eaten": 0.0,
    }
    trail = [INIT_POS]
    states = [(init_row, grid.copy(), list(trail))]
    cum_eaten = 0.0
    prev_alive = True

    for r in rows:
        y, x = r["y"], r["x"]
        if not (0 <= y < GRID and 0 <= x < GRID):
            raise ValueError(f"arm={arm} t={r['t']}: out-of-bounds coord ({y}, {x})")
        eaten = r["eaten"]
        if eaten < -1e-6:
            raise ValueError(f"arm={arm} t={r['t']}: negative eaten {eaten}")
        if eaten > 0.0:
            rem = grid[y, x] - eaten
            if rem < -1e-4:
                raise ValueError(f"arm={arm} t={r['t']} pos=({y},{x}): negative food {rem}")
            grid[y, x] = 0.0 if abs(rem) <= 1e-4 else rem
            cum_eaten += eaten
        total = float(grid.sum())
        if not math.isclose(total, r["food_total"], rel_tol=0.0, abs_tol=1e-3):
            raise ValueError(
                f"arm={arm} t={r['t']}: food_total mismatch {total:.4f} != {r['food_total']:.4f}"
            )
        pos = (y, x)
        if (r["alive"] or prev_alive) and (not trail or trail[-1] != pos):
            trail.append(pos)
        prev_alive = r["alive"]
        row_out = dict(r, cum_eaten=cum_eaten)
        states.append((row_out, grid.copy(), list(trail)))
    return states


def load_run(run_dir, seed):
    init_grid = load_initial_food(run_dir / "food.npy", seed)
    trace_path = run_dir / "trace.csv"
    by_arm = {"reflex": [], "learn": []}
    with trace_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or any(c not in reader.fieldnames for c in REQUIRED_COLS):
            raise ValueError(f"trace.csv missing required columns: {REQUIRED_COLS}")
        for raw in reader:
            if parse_int(raw["seed"], "seed") != seed:
                continue
            arm = raw["arm"].strip()
            if arm not in by_arm:
                continue
            by_arm[arm].append({
                "t": parse_int(raw["t"], "t"),
                "y": parse_int(raw["y"], "y"),
                "x": parse_int(raw["x"], "x"),
                "alive": parse_alive(raw["alive"]),
                "body": parse_float(raw["body"], "body"),
                "reserve": parse_float(raw["reserve"], "reserve"),
                "food_total": parse_float(raw["food_total"], "food_total"),
                "action": raw["action"].strip(),
                "eaten": parse_float(raw["eaten"], "eaten"),
                "spent": parse_float(raw["spent"], "spent"),
            })

    reflex = build_arm_states(by_arm["reflex"], init_grid, "reflex")
    learn = build_arm_states(by_arm["learn"], init_grid, "learn")
    pairs = list(zip(reflex, learn))
    for i, ((rr, _, _), (lr, _, _)) in enumerate(pairs):
        if not rr["alive"] and not lr["alive"]:
            return pairs[: i + 1]
    return pairs


def load_readout(run_dir, seed, arms=("learn", "learn_cut")):
    i = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["seeds"].index(seed)
    return load_npz_states(run_dir, i, arms)


def load_npz_states(run_dir, i, arms, food_key="foods"):
    with np.load(run_dir / "inputs.npz", allow_pickle=False) as inp:
        init_grid = inp[food_key][i].copy()
    casts = {
        "y": int, "x": int, "alive": bool,
        "body": float, "reserve": float, "food_total": float,
        "eaten": float, "spent": float, "action": lambda v: str(int(v)),
    }
    series = []
    with np.load(run_dir / "traces.npz", allow_pickle=False) as tr:
        for arm in arms:
            cols = {f: tr[f"{arm}_{f}"][i] for f in casts}
            rows = [
                {"t": t + 1, **{f: fn(cols[f][t]) for f, fn in casts.items()}}
                for t in range(N_STEPS)
            ]
            series.append(build_arm_states(rows, init_grid, arm))
    pairs = []
    for pair in zip(*series, strict=True):
        pairs.append(pair)
        if not any(state[0]["alive"] for state in pair):
            break
    return pairs


def energy_bar_scale(pairs):
    peak = max(
        (
            max(state[0]["body"], 0.0) + max(state[0]["reserve"], 0.0)
            for pair in pairs
            for state in pair
        ),
        default=0.0,
    )
    return max(16.0, peak)


def draw_panel(d, gx, title, subtitle, accent, state, bar_scale=16.0, *, sub_size=12, sub_color=MUTED):
    row, grid, trail = state
    alive, y, x = row["alive"], row["y"], row["x"]
    body, reserve, eaten = row["body"], row["reserve"], row["eaten"]
    total_e = body + reserve

    def text_fit(px, py, txt, size, color, max_w, anchor="lm"):
        sz = size
        while sz > 9 and d.textlength(txt, font=font(sz)) > max_w * S:
            sz -= 1
        d.text((px * S, py * S), txt, font=font(sz), fill=color, anchor=anchor)

    def rect(px, py, rw, rh, fill=None, outline=None, r=0, width=1):
        d.rounded_rectangle(
            (px * S, py * S, (px + rw) * S, (py + rh) * S),
            r * S, fill=fill, outline=outline, width=width * S,
        )

    def circle(cx, cy, rad, fill=None, outline=None, width=1):
        d.ellipse(
            ((cx - rad) * S, (cy - rad) * S, (cx + rad) * S, (cy + rad) * S),
            fill=fill, outline=outline, width=width * S,
        )

    def cell_center(cy, cx):
        return gx + (cx + 0.5) * CELL, GY + (cy + 0.5) * CELL

    text_fit(gx, 98, title, 18, accent, 150, "lm")
    text_fit(gx + GW, 98, subtitle, sub_size, sub_color, 224, "rm")

    rect(gx - 6, GY - 6, GW + 12, GW + 12, fill="#0c202e", outline="#204152", r=10, width=2)

    if alive:
        vx0, vx1 = max(0, x - 1), min(GRID - 1, x + 1)
        vy0, vy1 = max(0, y - 1), min(GRID - 1, y + 1)
        rect(
            gx + vx0 * CELL, GY + vy0 * CELL,
            (vx1 - vx0 + 1) * CELL, (vy1 - vy0 + 1) * CELL,
            fill="#123040",
        )

    for i in range(1, GRID):
        d.line(((gx + i * CELL) * S, GY * S, (gx + i * CELL) * S, (GY + GW) * S), fill="#173242", width=S)
        d.line((gx * S, (GY + i * CELL) * S, (gx + GW) * S, (GY + i * CELL) * S), fill="#173242", width=S)

    if len(trail) >= 2:
        pts = [(cx * S, cy * S) for cx, cy in (cell_center(py, px) for py, px in trail)]
        d.line(pts, fill="#2e7c82", width=2 * S, joint="curve")
    for py, px in trail:
        cx, cy = cell_center(py, px)
        circle(cx, cy, 2.2, fill="#3a9aa0")

    ys, xs = np.nonzero(grid > 1e-5)
    for fy, fx in zip(ys.tolist(), xs.tolist()):
        amt = float(grid[fy, fx])
        cx, cy = cell_center(fy, fx)
        if row.get("two_labels") and amt == 2:
            rect(cx-5, cy-5, 10, 10, fill="#be94fc", outline="#eedcff", r=2)
            continue
        rad = 3.6 + 1.7 * math.sqrt(amt)
        circle(cx, cy, rad + 1.8, fill="#3a3522")
        circle(cx, cy, rad, fill=GOLD, outline="#fff0b8")

    if alive:
        rect(
            gx + vx0 * CELL, GY + vy0 * CELL,
            (vx1 - vx0 + 1) * CELL, (vy1 - vy0 + 1) * CELL,
            outline=SKY, r=3, width=2,
        )
        cx, cy = cell_center(y, x)
        if eaten > 0.0:
            circle(cx, cy, 11.5, fill="#3b3a24", outline=GOLD, width=2)
            circle(cx, cy, 14.5, fill=None, outline=GOLD, width=2)
        circle(cx, cy, 9.0, fill="#0d3e46", outline=MINT)
        if body > 0.0:
            core = 7.2 * math.sqrt(min(body / 10.0, 1.0))
            circle(cx, cy, core, fill="#22b9a5", outline=MINT)
            circle(cx - core * 0.15, cy - core * 0.15, core * 0.45, fill="#a0ffe4")
    else:
        cx, cy = cell_center(y, x)
        r_x = 5.5
        d.line(((cx - r_x) * S, (cy - r_x) * S, (cx + r_x) * S, (cy + r_x) * S), fill="#607b8c", width=2 * S)
        d.line(((cx - r_x) * S, (cy + r_x) * S, (cx + r_x) * S, (cy - r_x) * S), fill="#607b8c", width=2 * S)

    # Bottom status card
    cy0 = 524
    rect(gx - 6, cy0, GW + 12, 74, fill="#0e2230", outline="#204152", r=8, width=1)
    text_fit(gx + 6, cy0 + 21, f"残量(B+S) {total_e:.1f}  (B{body:.1f}+S{reserve:.1f})", 14, TEXT, 290, "lm")
    status_txt, status_col = ("生存", MINT) if alive else ("死亡", DEAD)
    text_fit(gx + GW - 6, cy0 + 21, status_txt, 15, status_col, 70, "rm")

    bar_x, bar_y, bar_w = gx + 6, cy0 + 38, GW - 12
    rect(bar_x, bar_y, bar_w, 6, fill="#203947", r=3)
    scale = max(16.0, bar_scale)
    bw = bar_w * min(max(body, 0.0) / scale, 1.0)
    sw = bar_w * min(max(reserve, 0.0) / scale, max(0.0, 1.0 - max(body, 0.0) / scale))
    if bw > 0.5:
        rect(bar_x, bar_y, bw, 6, fill=MINT, r=3)
    if sw > 0.5:
        rect(bar_x + bw, bar_y, sw, 6, fill=SKY, r=3)

    text_fit(gx + 6, cy0 + 58, f"累積摂取 {row['cum_eaten']:.1f}", 14, GOLD if eaten > 0 else TEXT, 190, "lm")
    if eaten > 0.0:
        ev_txt, ev_col = f"+{eaten:g} 摂取", GOLD
    elif row.get("consumed") == 2:
        ev_txt, ev_col = "Bを摂食　+0", "#be94fc"
    elif row.get("consumed") == 1:
        ev_txt, ev_col = "Aを摂食　+0", GOLD
    elif not alive:
        ev_txt, ev_col = "エネルギー枯渇", DEAD
    else:
        label = "残存栄養" if row.get("two_labels") else "残存餌"
        ev_txt, ev_col = f"{label} {row['food_total']:.0f}", MUTED
    text_fit(gx + GW - 6, cy0 + 58, ev_txt, 13, ev_col, 170, "rm")


def _action_label(state):
    row = state[0]
    a = row["action"]
    if not a:
        return "開始"
    if a == "-1":
        return "死亡後"
    if a == "4":
        return "摂食" if row["eaten"] > 0.0 else "空振り"
    return ("上へ", "右へ", "下へ", "左へ")[int(a)]


def render_frame(reflex_state, learn_state, seed, bar_scale=16.0, *, readout=False, gain=None, first_div=None, end=N_STEPS):
    if readout and gain is not None:
        raise ValueError("Cannot combine readout and gain modes")
    t = reflex_state[0]["t"]
    im = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(im)

    def text_fit(px, py, txt, size, color, max_w, anchor="lm"):
        sz = size
        while sz > 9 and d.textlength(txt, font=font(sz)) > max_w * S:
            sz -= 1
        d.text((px * S, py * S), txt, font=font(sz), fill=color, anchor=anchor)

    if gain is not None:
        is_div = first_div is not None and t == first_div
        text_fit(28, 30, f"実験11　初期反射{gain}倍", 21, TEXT, 460, "lm")
        text_fit(W - 28, 30, f"シード {seed}  ・  {t:02d} / {N_STEPS} 手", 16, MINT, 340, "rm")
        text_fit(28, 56, "同一地図・同じ乱数　／　左：固定F　右：生涯更新L", 13, MUTED, 430, "lm")
        if first_div is None:
            if t == end:
                end_note = "終了" if end == N_STEPS else "両個体死亡"
                div_msg = f"最後まで同じ行動（{end_note}）"
            else:
                div_msg = "最後まで同じ行動"
            div_col, div_sz = MUTED, 14
        elif is_div:
            div_msg = f"{first_div}手目　初めて行動が分かれた"
            div_col, div_sz = GOLD, 15
        elif t == end:
            end_note = "終了" if end == N_STEPS else "両個体死亡"
            div_msg = f"初分岐：{first_div}手目（{end_note}）"
            div_col, div_sz = MUTED, 14
        else:
            div_msg = f"初めて行動が分かれる手：{first_div}手目"
            div_col, div_sz = (MINT if t > first_div else MUTED), 14
        text_fit(W - 28, 56, div_msg, div_sz, div_col, 350, "rm")
        d.line((28 * S, 74 * S, (W - 28) * S, 74 * S), fill="#1d3847", width=S)

        left_col = GOLD if is_div else (DEAD if reflex_state[0]["action"] == "-1" else TEXT)
        right_col = GOLD if is_div else (DEAD if learn_state[0]["action"] == "-1" else TEXT)
        draw_panel(
            d, GX_LEFT, "F　固定", f"行動　{_action_label(reflex_state)}", SKY,
            reflex_state, bar_scale=bar_scale, sub_size=15, sub_color=left_col,
        )
        draw_panel(
            d, GX_RIGHT, "L　生涯更新", f"行動　{_action_label(learn_state)}", MINT,
            learn_state, bar_scale=bar_scale, sub_size=15, sub_color=right_col,
        )
    else:
        text_fit(28, 30, "同じ世界、同じ乱数で出発", 21, TEXT, 460, "lm")
        text_fit(W - 28, 30, f"シード {seed}  ・  ステップ {t:02} / {N_STEPS}", 16, MINT, 320, "rm")
        subtitle = ("両方とも学習する　／　右は足元が空のときだけ、摂食バイアスを使わない"
                    if readout else "固定反射も最初から餌に反応　／　違いは経験による局所学習のみ")
        text_fit(28, 56, subtitle, 13, MUTED, W - 56, "lm")
        d.line((28 * S, 74 * S, (W - 28) * S, 74 * S), fill="#1d3847", width=S)

        if readout:
            left = ("通常の学習", _action_label(reflex_state))
            right = ("空マスで読み出し停止", _action_label(learn_state))
        else:
            left = ("固定反射", "最初から餌に反応（学習なし）")
            right = ("三因子学習", "反射＋局所学習")
        draw_panel(d, GX_LEFT, *left, SKY, reflex_state, bar_scale=bar_scale)
        draw_panel(d, GX_RIGHT, *right, MINT, learn_state, bar_scale=bar_scale)

    text_fit(W / 2, 619, "黄：餌　・　緑：個体　・　青枠：3×3視野　・　線：軌跡　・　金輪：摂取", 13, MUTED, W - 40, "mm")
    return im.resize((W, H), Image.Resampling.LANCZOS)


def render_feedback(states, seed, bar_scale, gain):
    def act_text(row):
        a = str(row.get("action", ""))
        if a == "":
            return "初期"
        if a == "-1":
            return "死亡"
        if a == "4":
            return "摂食" if float(row.get("eaten", 0)) > 0 else "空振り"
        return {"0": "上", "1": "右", "2": "下", "3": "左"}.get(a, a)

    t = states[0][0]["t"]
    specs = [
        ("A 初期固定", f"行動　{act_text(states[0][0])}", MUTED, states[0]),
        ("B 倍率固定", f"倍率{gain:.2f} / 行動　{act_text(states[1][0])}", GOLD, states[1]),
        ("C 本人の信号", f"行動　{act_text(states[2][0])}", MINT, states[2]),
        ("D 別個体の信号", f"行動　{act_text(states[3][0])}", SKY, states[3]),
    ]
    panel_h = 600 - 81
    top_y = 76
    gap = 16
    h = top_y + panel_h * 2 + gap + 44
    img = Image.new("RGB", (W * S, h * S), BG)
    d = ImageDraw.Draw(img)
    d.text((GX_LEFT * S, 18 * S), "実験07　同じ餌配置と選択乱数での比較", fill=TEXT, font=font(22))
    d.text((GX_LEFT * S, 48 * S), f"シード {seed}　手数 {t}/96", fill=MUTED, font=font(14))
    for r in range(2):
        tmp = Image.new("RGB", (W * S, 600 * S), BG)
        td = ImageDraw.Draw(tmp)
        for gx, (title, sub, acc, st) in zip((GX_LEFT, GX_RIGHT), specs[r * 2 : r * 2 + 2]):
            color = DEAD if str(st[0].get("action", "")) == "-1" else acc
            draw_panel(td, gx, title, sub, color, st, bar_scale=bar_scale)
        crop = tmp.crop((0, 81 * S, W * S, 600 * S))
        img.paste(crop, (0, (top_y + r * (panel_h + gap)) * S))
    d.text(
        (GX_LEFT * S, (top_y + panel_h * 2 + gap + 12) * S),
        "黄：餌　緑：個体　青枠：視野　線：移動経路",
        fill=MUTED,
        font=font(13),
    )
    return img.resize((W, h), Image.Resampling.LANCZOS)


def first_divergences(states):
    """Mark the first different action for each pair while both can still act."""
    seen, events = set(), {}
    for t, frame in enumerate(states[1:], 1):
        acts = [state[0]["action"] for state in frame]
        for a, b in ((0, 1), (0, 2), (1, 2)):
            if (a, b) not in seen and acts[a] != acts[b] and "-1" not in (acts[a], acts[b]):
                seen.add((a, b))
                events.setdefault(t, set()).update((a, b))
    return events


def load_transfer(run_dir, source):
    """Select the unique confirmation map for a source, never a pilot replicate."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if summary["stage"] != "confirm" or summary["status"] != "ok" or summary["k"] != 1:
        raise ValueError("Expected successful K=1 confirmation")
    with np.load(run_dir / "inputs.npz", allow_pickle=False) as data:
        idx = np.flatnonzero(data["source"] == source)
        if len(idx) != 1:
            raise ValueError(f"Expected one map for source {source}")
        i = int(idx[0])
        seed, gain = int(data["seed"][i]), float(data["gain"][i])
    states = load_npz_states(run_dir, i, "VGW")
    with (run_dir / "paired.csv").open(encoding="utf-8", newline="") as stream:
        row = list(csv.DictReader(stream))[i]
    if (int(row["source"]) != source or int(row["seed"]) != seed or float(row["gain"]) != gain
            or any(state[0]["cum_eaten"] != float(row[a])
                   for a, state in zip("VGW", states[-1], strict=True))):
        raise ValueError("Replay and paired.csv disagree")
    return states, seed, gain, first_divergences(states)


def load_sharing(run_dir, train_seed):
    """Select the unique confirmation pair for a training seed."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if (summary.get("stage") != "confirm"
            or summary.get("status") != "ok"
            or summary.get("n_pairs") != 256):
        raise ValueError("Expected successful n_pairs=256 confirmation")
    with np.load(run_dir / "inputs.npz", allow_pickle=False) as data:
        idx = np.flatnonzero(data["train_seed"] == train_seed)
        if len(idx) != 1:
            raise ValueError(f"Expected one pair for train_seed {train_seed}")
        i = int(idx[0])
        eval_seed = int(data["eval_seed"][i])
        weights = []
        for arm in "SHD":
            w = np.asarray(data[f"snapshot_{arm}"][i], dtype=np.float64)
            if w.shape != (7,) or not np.all(np.isfinite(w)):
                raise ValueError(f"Expected 7 finite weights for snapshot_{arm}[{i}], got {w.shape}")
            weights.append((float(w[0]), float(w[6])))
    arms = ("eval_S", "eval_H", "eval_D")
    states = load_npz_states(run_dir, i, arms, food_key="eval_foods")
    with (run_dir / "paired.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if i >= len(rows):
        raise ValueError("Replay and paired.csv disagree")
    row = rows[i]
    if (parse_int(row["train_seed"], "train_seed") != train_seed
            or parse_int(row["eval_seed"], "eval_seed") != eval_seed
            or any(state[0]["cum_eaten"] != parse_float(row[col], col)
                   for col, state in zip(arms, states[-1], strict=True))):
        raise ValueError("Replay and paired.csv disagree")
    return states, eval_seed, tuple(weights), first_divergences(states)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_gain_arg(gain):
    if isinstance(gain, bool):
        raise ValueError(f"Invalid gain: {gain!r}")
    if isinstance(gain, str):
        s = gain.strip()
        if s in GAIN_CHOICES:
            return s, float(s)
        raise ValueError(f"Unsupported gain {gain!r}; expected one of {GAIN_CHOICES}")
    val = float(gain)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite gain: {gain!r}")
    for label in GAIN_CHOICES:
        if math.isclose(val, float(label), rel_tol=0.0, abs_tol=1e-9):
            return label, float(label)
    raise ValueError(f"Unsupported gain {gain!r}; expected one of {GAIN_CHOICES}")


def _parse_gain_label(label):
    if not label:
        return None
    if len(label) > 1 and label[0] == "0" and label.isdigit():
        cand = "0." + label[1:]
    else:
        cand = label.replace("p", ".").replace("_", ".")
    parts = cand.split(".")
    if not (1 <= len(parts) <= 2) or not all(p.isdigit() for p in parts):
        return None
    val = float(cand)
    return val if math.isfinite(val) else None


def _resolve_gain_label(summary, gains, gain_val, trace_keys):
    g_idx = np.flatnonzero(np.isclose(gains, gain_val, rtol=0.0, atol=1e-6))
    if len(g_idx) != 1:
        raise ValueError(f"Expected unique gain {gain_val:g} in inputs.npz gains={gains.tolist()}")
    gi = int(g_idx[0])

    trace_set = set(trace_keys)
    f_labels = [
        k[2:-len("_action")]
        for k in trace_keys
        if k.startswith("F_") and k.endswith("_action")
    ]
    if not f_labels:
        raise ValueError("traces.npz missing F_*_action keys")

    parsed_matches = [
        lbl for lbl in f_labels
        if (pv := _parse_gain_label(lbl)) is not None
        and math.isclose(pv, gain_val, rel_tol=0.0, abs_tol=1e-6)
    ]

    if "gain_labels" in summary:
        gain_labels = summary["gain_labels"]
        if (
            not isinstance(gain_labels, list)
            or len(gain_labels) != len(gains)
            or not all(isinstance(x, str) and x for x in gain_labels)
            or len(set(gain_labels)) != len(gain_labels)
        ):
            raise ValueError("Invalid gain_labels in summary.json")
        label = gain_labels[gi]
        if label not in f_labels:
            raise ValueError(f"summary.json gain_labels entry {label!r} not found in traces.npz")
        if parsed_matches and parsed_matches != [label]:
            raise ValueError(f"Ambiguous or mismatched trace label for gain {gain_val:g}: {parsed_matches} vs {label!r}")
    else:
        if len(parsed_matches) != 1:
            raise ValueError(f"Could not uniquely resolve trace label for gain {gain_val:g} from {f_labels}")
        label = parsed_matches[0]

    if f"F_{label}_action" not in trace_set or f"L_{label}_action" not in trace_set:
        raise ValueError(f"traces.npz missing F_{label}_action or L_{label}_action")
    return label


def first_pair_divergence(pairs):
    """Return the 1-based step where F and L first choose different actions while both can act."""
    for t, (left_state, right_state) in enumerate(pairs[1:], 1):
        a = left_state[0]["action"]
        b = right_state[0]["action"]
        if a != b and "-1" not in (a, b):
            return t
    return None


def load_gain(run_dir, seed, gain):
    """Select the unique experiment 11 confirmation map for a seed and initial reflex gain."""
    run_dir = Path(run_dir)
    if not _is_int(seed):
        raise ValueError(f"Expected integer seed, got {seed!r}")
    gain_display, gain_val = _normalize_gain_arg(gain)

    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise ValueError(f"Missing summary.json in {run_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("summary.json must contain a JSON object")

    exp_id = summary.get("exp_id")
    n_maps = summary.get("n_maps")
    if (
        summary.get("status") != "ok"
        or summary.get("stage") != "confirm"
        or not isinstance(exp_id, str)
        or not exp_id.strip()
        or not _is_int(n_maps)
        or not (256 <= n_maps <= 2048 and n_maps % 64 == 0)
    ):
        raise ValueError("Expected successful experiment 11 confirmation summary.json")
    if "steps" in summary and (not _is_int(summary["steps"]) or summary["steps"] != N_STEPS):
        raise ValueError(f"Expected steps={N_STEPS} in summary.json, got {summary['steps']!r}")
    if "seed_base" in summary and (
        not _is_int(summary["seed_base"]) or summary["seed_base"] != GAIN_CONFIRM_SEED_BASE
    ):
        raise ValueError(
            f"Expected seed_base={GAIN_CONFIRM_SEED_BASE} in summary.json, got {summary['seed_base']!r}"
        )

    inputs_path = run_dir / "inputs.npz"
    if not inputs_path.is_file():
        raise ValueError(f"Missing inputs.npz in {run_dir}")
    with np.load(inputs_path, allow_pickle=False) as data:
        for req_key in ("seed", "map_index", "gains", "foods"):
            if req_key not in data.files:
                raise ValueError(f"inputs.npz missing required key: {req_key}")
        seeds = np.asarray(data["seed"])
        map_index = np.asarray(data["map_index"])
        gains = np.asarray(data["gains"], dtype=np.float64)
        foods = np.asarray(data["foods"])

        if seeds.ndim != 1 or seeds.shape != (n_maps,) or not np.issubdtype(seeds.dtype, np.integer):
            raise ValueError(f"inputs.npz seed must be int1d of length {n_maps}, got {seeds.shape} ({seeds.dtype})")
        if len(np.unique(seeds)) != n_maps:
            raise ValueError("inputs.npz seed contains duplicate values")
        if (
            map_index.ndim != 1
            or map_index.shape != (n_maps,)
            or not np.issubdtype(map_index.dtype, np.integer)
            or not np.array_equal(map_index, np.arange(n_maps, dtype=np.int64))
        ):
            raise ValueError(f"inputs.npz map_index must be 0..{n_maps - 1}")
        if "seed_base" in summary:
            expected_seeds = np.arange(n_maps, dtype=np.int64) + GAIN_CONFIRM_SEED_BASE
            if not np.array_equal(seeds.astype(np.int64), expected_seeds):
                raise ValueError("inputs.npz seed does not match confirm seed_base + map_index")
        if foods.shape != (n_maps, GRID, GRID):
            raise ValueError(f"inputs.npz foods expected shape ({n_maps}, {GRID}, {GRID}), got {foods.shape}")
        if gains.ndim != 1 or gains.size == 0 or not np.all(np.isfinite(gains)):
            raise ValueError(f"inputs.npz gains must be non-empty finite 1D array, got {gains.shape}")
        if "gains" in summary:
            s_gains = np.asarray(summary["gains"], dtype=np.float64)
            if s_gains.shape != gains.shape or not np.allclose(s_gains, gains, rtol=0.0, atol=1e-6):
                raise ValueError("summary.json gains and inputs.npz gains disagree")

        idx = np.flatnonzero(seeds == seed)
        if len(idx) != 1:
            raise ValueError(f"Expected one map for seed {seed} in inputs.npz")
        i = int(idx[0])
        if int(map_index[i]) != i:
            raise ValueError(f"map_index mismatch at row {i}: {int(map_index[i])}")
        init_food = np.asarray(foods[i], dtype=np.float64)
        if not np.all(np.isfinite(init_food)) or np.any(init_food < 0.0):
            raise ValueError(f"Invalid food values in inputs.npz for seed={seed}")

    traces_path = run_dir / "traces.npz"
    if not traces_path.is_file():
        raise ValueError(f"Missing traces.npz in {run_dir}")
    with np.load(traces_path, allow_pickle=False) as tr:
        trace_label = _resolve_gain_label(summary, gains, gain_val, tr.files)
        arms = (f"F_{trace_label}", f"L_{trace_label}")
        required_fields = (
            "y", "x", "alive", "body", "reserve", "food_total", "eaten", "spent", "action",
        )
        for arm in arms:
            for field in required_fields:
                key = f"{arm}_{field}"
                if key not in tr.files:
                    raise ValueError(f"traces.npz missing required key: {key}")
                arr = tr[key]
                if arr.shape != (n_maps, N_STEPS):
                    raise ValueError(
                        f"traces.npz[{key!r}] expected shape ({n_maps}, {N_STEPS}), got {arr.shape}"
                    )

    pairs = load_npz_states(run_dir, i, arms, food_key="foods")

    paired_path = run_dir / "paired.csv"
    if paired_path.is_file():
        with paired_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != n_maps:
            raise ValueError(f"paired.csv row count {len(rows)} != n_maps {n_maps}")
        row = rows[i]
        f_col, l_col = f"F_{trace_label}_intake", f"L_{trace_label}_intake"
        if any(col not in row for col in ("map_index", "seed", f_col, l_col)):
            raise ValueError(f"paired.csv missing required columns for gain {gain_display}")
        if (
            parse_int(row["map_index"], "map_index") != i
            or parse_int(row["seed"], "seed") != seed
            or not math.isclose(
                pairs[-1][0][0]["cum_eaten"],
                parse_float(row[f_col], f_col),
                rel_tol=0.0,
                abs_tol=1e-4,
            )
            or not math.isclose(
                pairs[-1][1][0]["cum_eaten"],
                parse_float(row[l_col], l_col),
                rel_tol=0.0,
                abs_tol=1e-4,
            )
        ):
            raise ValueError("Replay and paired.csv disagree")

    return pairs, gain_display, first_pair_divergence(pairs)


def render_triple(states, header_title, header_sub, specs, codes, bar_scale, events, end):
    width, height = 2 * GX_LEFT + 3 * GW + 2 * 30, 662
    img = Image.new("RGB", (width * S, height * S), BG)
    d = ImageDraw.Draw(img)
    t = states[0][0]["t"]

    def label(x, y, s, size, color=TEXT, anchor="lm"):
        d.text((x * S, y * S), s, fill=color, font=font(size), anchor=anchor)

    label(26, 28, header_title, 23)
    label(26, 60, header_sub, 15, MUTED)
    label(width - 26, 30, f"{t:02d} / {N_STEPS} 手", 22, TEXT, "rm")
    d.rounded_rectangle((26*S, 75*S, (width-26)*S, 78*S), S, fill="#204152")
    if t:
        d.rounded_rectangle((26*S, 75*S, (26+(width-52)*t/N_STEPS)*S, 78*S), S, fill=MINT)
    for i, ((title, subtitle, accent), state) in enumerate(zip(specs, states, strict=True)):
        row = state[0]
        a = row["action"]
        if a in ("", "-1"):
            action = "開始" if not a else "死亡後"
        else:
            action = ("上へ", "右へ", "下へ", "左へ", "摂食" if row["eaten"] else "空振り")[int(a)]
        x = GX_LEFT + i * (GW + 30)
        draw_panel(d, x, title, subtitle, accent, state, bar_scale)
        label(x + GW / 2, 624, f"行動　{action}",
              18, accent if row["alive"] else DEAD, "mm")
    if t == end:
        message = "評価終了" if t == N_STEPS else "全個体が死亡　評価終了"
    elif t in events:
        group = "・".join(codes[i] for i in sorted(events[t]))
        message = f"{t}手目　{group} の行動が分かれた"
    else:
        message = "同じ餌配置と選択乱数で比較"
    label(width - 26, 59, message, 16, GOLD if t in events else MUTED, "rm")
    label(width / 2, 649, "黄の点は餌（1個で3）　緑は個体　青枠は視野　線は移動経路　金の輪は摂食成功", 13, MUTED, "mm")
    return img.resize((width, height), Image.Resampling.LANCZOS)


def render_transfer(states, source, seed, gain, bar_scale, events, end):
    specs = [
        ("V　初期反射", "", SKY),
        ("G　倍率対照", f"倍率 {gain:.4f}", GOLD),
        ("W　経験後", "", MINT),
    ]
    return render_triple(
        states,
        "実験09　14手後の重みを別の地図で試す",
        f"元の個体 {source}　／　評価地図 {seed}　　全条件で追加学習なし",
        specs,
        "VGW",
        bar_scale,
        events,
        end,
    )


def render_sharing(states, train_seed, eval_seed, weights, bar_scale, events, end):
    specs = [
        ("S　共有", f"14手後の重み 空 {weights[0][0]:.3f} ／ 餌上 {weights[0][1]:.3f}", SKY),
        ("H　共有・半速", f"14手後の重み 空 {weights[1][0]:.3f} ／ 餌上 {weights[1][1]:.3f}", GOLD),
        ("D　分離", f"14手後の重み 空 {weights[2][0]:.3f} ／ 餌上 {weights[2][1]:.3f}", MINT),
    ]
    return render_triple(
        states,
        "実験10　接近の重みを分けるとどう変わるか",
        f"学習地図 {train_seed}　／　評価地図 {eval_seed}　　評価中は更新なし",
        specs,
        "SHD",
        bar_scale,
        events,
        end,
    )


def frame_durations(n_frames):
    if n_frames <= 1:
        return [1200]
    times = [160] * n_frames
    times[0] = 1100
    times[-1] = 1400
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Render first 2 frames only.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--feedback", action="store_true", help="Replay experiment 07 A/B/C/D NPZ logs.")
    mode.add_argument("--transfer", action="store_true", help="Experiment 09 confirmation. --seed is the source seed.")
    mode.add_argument("--sharing", action="store_true", help="Experiment 10 confirmation. --seed is the train seed.")
    mode.add_argument("--gain", choices=GAIN_CHOICES, help="Experiment 11 confirmation. --seed is the map seed.")
    mode.add_argument("--readout", action="store_true", help="Replay experiment 06 paired NPZ logs.")
    args = parser.parse_args()

    if args.transfer:
        pairs, eval_seed, gain, events = load_transfer(args.run_dir, args.seed)
    elif args.sharing:
        pairs, eval_seed, weights, events = load_sharing(args.run_dir, args.seed)
    elif args.gain is not None:
        pairs, gain_display, first_div = load_gain(args.run_dir, args.seed, args.gain)
    elif args.feedback:
        pairs = load_readout(args.run_dir, args.seed, arms="ABCD")
        gain = json.loads((args.run_dir / "scale.json").read_text())["chosen"]
    else:
        pairs = (load_readout if args.readout else load_run)(args.run_dir, args.seed)
    bar_scale = energy_bar_scale(pairs)
    frames = []
    for states in (pairs[:2] if args.dry_run else pairs):
        if args.transfer:
            frames.append(render_transfer(states, args.seed, eval_seed, gain, bar_scale, events, len(pairs)-1))
        elif args.sharing:
            frames.append(render_sharing(states, args.seed, eval_seed, weights, bar_scale, events, len(pairs)-1))
        elif args.gain is not None:
            frames.append(
                render_frame(
                    *states,
                    args.seed,
                    bar_scale=bar_scale,
                    gain=gain_display,
                    first_div=first_div,
                    end=len(pairs) - 1,
                )
            )
        elif args.feedback:
            frames.append(render_feedback(states, args.seed, bar_scale, gain))
        else:
            frames.append(render_frame(*states, args.seed, bar_scale=bar_scale, readout=args.readout))
    if args.dry_run:
        w, h = frames[0].size
        print(f"dry-run: frames={len(frames)} shape=({h}, {w}, 3) VRAM=未使用(CPU)")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    durations = frame_durations(len(frames))
    if args.transfer or args.sharing:
        durations = [220] * len(frames)
        for t in events:
            durations[t - 1] = max(durations[t - 1], 750)
            durations[t] = 1900
        durations[0], durations[-1] = 1300, 2400
    if args.gain is not None and first_div is not None and 0 < first_div < len(durations):
        durations[first_div - 1] = max(durations[first_div - 1], 650)
        durations[first_div] = max(durations[first_div], 1800)
    if args.readout:
        for t, (a, b) in enumerate(pairs):
            if a[0]["action"] != b[0]["action"]:
                durations[t] = 1800
                break
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    main()
