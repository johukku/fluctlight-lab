"""Replay one archived pair of experiment 19. No policies or new draws are computed."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from replay_forager import font, S
from replay_paid_cue import BG, CARD, INSET, TEXT, MUTED, GOLD, RED

W, H = 1080, 640
ROLE = ("#5ae2bf", "#ffb46b", "#83c4ff")     # U, A, B
NAMES = ("U", "A", "B")
TIMES = [340]*11 + [1500, 1900, 2300, 2600, 3000]


def load(root, row):
    info = json.loads((root/"summary.json").read_text())
    if info["status"] != "ok" or row not in info["examples"]:
        raise ValueError("select an archived example")
    with (root/"paired.csv").open() as stream:
        line = next(r for r in csv.DictReader(stream) if int(r["index"]) == row)
    with np.load(root/"inputs.npz") as z:
        place, path, cue, lot = (z[k][row] for k in ("place", "path", "cue", "lot"))
        if int(line["seed"]) != z["seed"][row]:
            raise ValueError("seed mismatch")
    role = np.argsort(place)                 # physical gate -> 0 U, 1 A, 2 B
    with np.load(root/"paths.npz") as z:
        gates, w = z["given/gate"][row], z["given/weights"][row].astype(float)[:, :3]
        points = z["given/progress"][row].astype(float)
    np.testing.assert_array_equal(gates, path)
    with np.load(root/"fork_given.npz") as z:
        f = {k: z[k][row] for k in ("choice", "view/plain", "view/guess", "real/life/weights", "real/room/gate",
                                    "real/room/eaten", "real/room/body", "own/point")}

    def soft(v):
        v = np.exp(v-v.max(-1, keepdims=True))
        return v/v.sum(-1, keepdims=True)
    p = soft(f["real/life/weights"].astype(float)[:, :3])
    delta = ((p[0]-p[1])*(1+cue)/2).sum()
    if abs(delta-float(line["delta"])) > 1e-12:
        raise ValueError("delta mismatch")
    pick = f["choice"][:, 0]
    if [int(line["predict_plus"]), int(line["predict_minus"])] != pick.tolist():
        raise ValueError("choice mismatch")
    return dict(info=info, role=role[gates], place=place, probs=soft(w)[:, place], points=points, pick=pick,
                real=(p[0]-p[1])[place], guess=(f["view/guess"][0].astype(float)-f["view/plain"][0])[place],
                delta=delta, score=int(line["predict_score"]), update=[int(line["update_plus"]), int(line["update_minus"])],
                next=role[f["real/room/gate"]], eaten=f["real/room/eaten"], lot=lot, point=float(f["own/point"]))


def frame(x, row, k):
    """k = 0..11: rooms. 12: cues. 13: own estimate and proposal. 14: both real branches. 15: next room."""
    im = Image.new("RGB", (W*S, H*S), BG)
    d = ImageDraw.Draw(im)

    def label(a, b, s, size=15, color=TEXT, anchor="lm"):
        d.text((a*S, b*S), s, font=font(size), fill=color, anchor=anchor)

    def box(a, b, w, h, color, r=0):
        d.rounded_rectangle((a*S, b*S, (a+w)*S, (b+h)*S), radius=r*S, fill=color)

    done = min(k, 11)
    label(24, 32, "実験19　今回の点を、次の自分に通すか", 23)
    label(W-24, 32, f"組 {row}　｜　" + (f"{done+1:02} / 12 室" if k < 12 else "分岐して答え合わせ" if k > 13 else "判断"),
          19, GOLD, "rm")
    # History strip
    box(24, 62, W-48, 150, CARD, 12)
    label(42, 86, "指定された12室の履歴", 15, MUTED)
    for t in range(12):
        c = ROLE[x["role"][t]] if t <= done else INSET
        box(42+44*t, 106, 38, 38, c, 6)
        if t <= done:
            label(61+44*t, 125, NAMES[x["role"][t]], 18, BG, "mm")
    label(42, 170, "同じ過去から、12室目の点だけを通すか止める。", 14, MUTED)
    label(42, 194, f"12室目の点　C = {x['point']:+.4f}（行動には半分）" if k >= 11 else "　", 15, GOLD)
    label(610, 86, "次に選ぶ確率（この室まで）", 15, MUTED)
    for j in range(3):
        y = 116+30*j
        q = x["probs"][done, j]
        label(610, y, NAMES[j], 17, ROLE[j])
        box(640, y-9, 330, 18, INSET, 4)
        box(640, y-9, max(2, 330*q), 18, ROLE[j], 4)
        label(1036, y, f"{100*q:.1f}%", 15, TEXT, "rm")
    # Two worlds
    top = 1.15*max(np.abs(x["real"]).max(), np.abs(x["guess"]).max(), 1e-6)
    for w in range(2):
        a = 24+522*w
        box(a, 226, 510, 362, CARD, 12)
        rich = 1+w
        label(a+18, 252, f"{NAMES[rich]} が豊富な世界", 19)
        if k < 12:
            label(a+255, 410, "12室目を食べ終えるまで見えない", 15, MUTED, "mm")
            continue
        food = ["半々", "豊富" if w == 0 else "乏しい", "乏しい" if w == 0 else "豊富"]
        label(a+18, 284, "点を通すと、入口の確率がどう動くか（pt）", 14, MUTED)
        mid, half = a+300, 150
        for j in range(3):
            y = 316+38*j
            label(a+18, y, NAMES[j], 18, ROLE[j])
            label(a+44, y, food[j], 14, GOLD if food[j] == "豊富" else MUTED)
            box(mid-half, y-12, 2*half, 24, INSET, 4)
            if k >= 14:
                v = half*x["real"][j]/top
                box(min(mid, mid+v), y-9, max(abs(v), 1), 18, ROLE[j], 2)
                label(a+494, y, f"{100*x['real'][j]:+.2f}", 14, TEXT, "rm")
            box(mid-.6, y-12, 1.2, 24, "#607386")
            if k >= 13:
                v = half*x["guess"][j]/top
                box(mid+v-1.5, y-13, 3, 26, TEXT)
        label(a+18, 430, "白い線は本人の見積もり、色の帯は両枝を動かした実測", 13, MUTED)
        if k >= 13:
            use = x["pick"][w]
            label(a+18, 462, "本人の提案", 15, MUTED)
            box(a+112, 447, 86, 30, GOLD if use else "#4c647b", 6)
            label(a+155, 462, "通す" if use else "止める", 16, BG if use else TEXT, "mm")
            label(a+216, 462, f"更新量だけの方法：{'通す' if x['update'][w] else '止める'}", 14, MUTED)
        if k >= 14:
            gain = x["delta"]*(1 if w == 0 else -1)
            small = abs(gain) < .001
            good = (gain > 0) == bool(x["pick"][w])
            label(a+18, 502, f"通すと豊富な餌は1,000回あたり {1000*gain:+.1f} 回", 16)
            label(a+494, 502, "差が小さい" if small else "正解" if good else "不正解", 17,
                  MUTED if small else ROLE[0] if good else RED, "rm")
        if k >= 15:
            for b, name in enumerate(("通した枝", "止めた枝")):
                g, eat = x["next"][b, w], x["eaten"][b, w]
                label(a+18+238*b, 546, f"{name}の次室", 14, MUTED)
                box(a+122+238*b, 531, 30, 30, ROLE[g], 5)
                label(a+137+238*b, 546, NAMES[g], 16, BG, "mm")
                label(a+160+238*b, 546, f"餌 {eat:g}", 14)
            label(a+18, 572, "同じ行動乱数を両枝に使った1回の実現", 12, MUTED)
    label(24, 614, "判断の後に研究者が両枝を動かす。本線には戻さない。", 14, MUTED)
    if k >= 14:
        label(W-24, 614, f"この組の得点　{x['score']:+d}" if x["score"] else "この組の得点　0", 16, GOLD, "rm")
    return im.resize((W, H), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--still", action="store_true", help="save the last frame only")
    a = parser.parse_args()
    x = load(a.root, a.index)
    if a.dry_run:
        print("dry-run shape", np.asarray(frame(x, a.index, 15))[None].shape, "VRAM=0 MiB (CPU)")
    elif a.still:
        frame(x, a.index, 15).save(a.output)
    else:
        frames = [frame(x, a.index, k) for k in range(16)]
        frames[0].save(a.output, save_all=True, append_images=frames[1:], duration=TIMES, loop=0)


if __name__ == "__main__":
    main()
