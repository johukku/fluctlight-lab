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


def draw_panel(d, gx, title, subtitle, accent, state, bar_scale=16.0):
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
    text_fit(gx + GW, 98, subtitle, 12, MUTED, 224, "rm")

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
    elif not alive:
        ev_txt, ev_col = "エネルギー枯渇", DEAD
    else:
        ev_txt, ev_col = f"残存餌 {row['food_total']:.0f}", MUTED
    text_fit(gx + GW - 6, cy0 + 58, ev_txt, 13, ev_col, 170, "rm")


def render_frame(reflex_state, learn_state, seed, bar_scale=16.0, *, readout=False):
    t = reflex_state[0]["t"]
    im = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(im)

    def text_fit(px, py, txt, size, color, max_w, anchor="lm"):
        sz = size
        while sz > 9 and d.textlength(txt, font=font(sz)) > max_w * S:
            sz -= 1
        d.text((px * S, py * S), txt, font=font(sz), fill=color, anchor=anchor)

    text_fit(28, 30, "同じ世界、同じ乱数で出発", 21, TEXT, 460, "lm")
    text_fit(W - 28, 30, f"シード {seed}  ・  ステップ {t:02} / {N_STEPS}", 16, MINT, 320, "rm")
    subtitle = ("両方とも学習する　／　右は足元が空のときだけ、摂食バイアスを使わない"
                if readout else "固定反射も最初から餌に反応　／　違いは経験による局所学習のみ")
    text_fit(28, 56, subtitle, 13, MUTED, W - 56, "lm")
    d.line((28 * S, 74 * S, (W - 28) * S, 74 * S), fill="#1d3847", width=S)

    if readout:
        names = ("上へ", "右へ", "下へ", "左へ", "空振り")
        def action(state):
            row = state[0]
            if not row["action"]:
                return "開始"
            if row["action"] == "-1":
                return "死亡後"
            return "摂食" if row["eaten"] else names[int(row["action"])]
        left = ("通常の学習", action(reflex_state))
        right = ("空マスで読み出し停止", action(learn_state))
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
    mode.add_argument("--readout", action="store_true", help="Replay experiment 06 paired NPZ logs.")
    args = parser.parse_args()

    if args.transfer:
        pairs, eval_seed, gain, events = load_transfer(args.run_dir, args.seed)
    elif args.sharing:
        pairs, eval_seed, weights, events = load_sharing(args.run_dir, args.seed)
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
