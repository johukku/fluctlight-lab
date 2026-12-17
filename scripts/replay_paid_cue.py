"""Replay archived experiment 14 room choices. No policies or new draws."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from replay_forager import font, S

W, H = 940, 536
BG, CARD, INSET = "#0b1927", "#13283a", "#0d2030"
TEXT, MUTED, GOLD, RED = "#eff8ff", "#acc6dc", "#ffcf73", "#ff9d90"
COLORS = ["#5ae2bf", "#83c4ff"]
WORLDS = ("signal", "random")


def load(root, i):
    info = json.loads((root/"summary.json").read_text())
    if info["stage"] != "confirm" or info["status"] != "ok" or not 0 <= i < info["n"]:
        raise ValueError("invalid confirmation or row")
    with (root/"paired.csv").open() as stream:
        row = list(csv.DictReader(stream))[i]
    with np.load(root/"inputs.npz") as z:
        target = z["target"][i]
        cues = [z[x][i] for x in WORLDS]
        if z["seed"][i] != 32_000_000+i or int(row["seed"]) != z["seed"][i]:
            raise ValueError("seed mismatch")
    results = []
    with np.load(root/"traces_learn.npz") as z:
        for key, cue in zip(WORLDS, cues, strict=True):
            r = {k: z[key+"_"+k][i] for k in
                 "look seen side eaten extra spent body reserve alive p_look".split()}
            seen = np.where((r["look"] == 1) & (r["side"] >= 0), cue, 0)
            y = (2*r["side"]-1 == target)*3
            if not np.array_equal(r["seen"], seen) or not np.array_equal(r["eaten"], y):
                raise ValueError("symbol or intake mismatch")
            if not np.array_equal(r["body"]+r["reserve"], 8+np.cumsum(y-r["spent"])):
                raise ValueError("energy mismatch")
            r["count"] = np.cumsum(r["look"] == 1)
            r["total"] = np.cumsum(y)
            if (r["total"][-1] != float(row["learn_"+key+"_intake"]) or
                    r["count"][-1] != int(row["learn_"+key+"_looks"])):
                raise ValueError("wrong paired totals")
            results.append(r)
    return target, results


def frame(i, j, reveal, target, results):
    im = Image.new("RGB", (S*W, S*H), BG)
    d = ImageDraw.Draw(im)

    def label(x, y, msg, size=15, col=TEXT, anchor="lm"):
        d.text((x*S,y*S), msg, font=font(size), fill=col, anchor=anchor)

    def rect(x, y, w, h, fill, border=None, radius=10):
        d.rounded_rectangle((S*x,S*y,S*(x+w),S*(y+h)), S*radius,
                            fill=fill, outline=border, width=2*S)

    label(26, 31, "実験14　記号を見るために、一手を払うか", 23)
    label(914, 31, f"組 {i}　｜　{j+1:02} / 32 室", 18, GOLD, "rm")
    label(26, 66, "左右の片方だけに栄養 3　　観察は追加で 0.5625 消費　　同じ餌配置と選択乱数", 15, MUTED)
    diverged = results[0]["look"][j] != results[1]["look"][j]
    for x, color, title, r in zip([22,480], COLORS, ["予告あり", "無関係"], results, strict=True):
        rect(x,94,438,393,CARD, GOLD if diverged else None,15)
        label(x+20,122,title,21,color)
        look, side = r["look"][j], r["side"][j]
        if look >= 0:
            label(x+418,122,f"観察を選ぶ確率　{r['p_look'][j]:.1%}",14,MUTED,"rm")
        rect(x+18,149,402,46,INSET)
        seen = {0:"なし",1:"＋",-1:"−"}[r["seen"][j]]
        act = {-1:"死亡後",0:"直行",1:"見る"}[look]
        label(x+36,172,act,19, GOLD if look==1 else TEXT)
        label(x+404,172,"見た記号　"+seen,18,TEXT,"rm")
        for k in (0,1):
            xx = x+18+k*207
            chosen = reveal and side==k
            good = target[j]==2*k-1
            rect(xx,210,195,90,INSET, color if chosen else None)
            label(xx+16,232, "左右"[k],16,MUTED)
            if chosen:
                label(xx+180,232,"選択",15,color,"rm")
            txt = ("栄養 3" if good else "栄養 0") if reveal and side>=0 else "？"
            label(xx+97,267,txt,21,GOLD if reveal and good and side>=0 else MUTED,"mm")
        if reveal:
            event = "途中で死亡" if side<0 else ("摂取 ＋3" if r["eaten"][j] else "摂取 0")
            if look < 0:
                event = "死亡後"
            label(x+20,326,event,17,GOLD if r["eaten"][j] else RED)
        else:
            label(x+20,326,"摂食前" if side>=0 else "選択なし",16,MUTED)
        past = j if reveal else j-1
        intake = r["total"][past] if past>=0 else 0
        label(x+418,326,f"累積摂取 {intake}　　観察 {r['count'][j]} 回",16,TEXT,"rm")
        if reveal:
            energy = r["body"][j]+r["reserve"][j]
        else:
            energy = (r["body"][past]+r["reserve"][past] if past>=0 else 8)
            energy = max(0.,energy-.5625-r["extra"][j]) if look>=0 else energy
        label(x+20,365,f"身体＋貯蔵　{energy:.2f}",15)
        rect(x+202,359,215,12,INSET,radius=5)
        if energy>0:
            rect(x+202,359,215*min(energy/70,1.),12,color,radius=4)
        label(x+20,407,"観察の履歴　　色付きが「見る」",14,MUTED)
        for k in range(32):
            col = color if k<=j and r["look"][k]==1 else ("#405870" if k<=j else INSET)
            rect(x+20+12.5*k,432,9,22,col, TEXT if k==j else None,2)
    label(470,512,"観察の選択が分かれた室" if diverged else
          "摂食後に示す両側の栄養は、記録を読む人のための表示",15,GOLD if diverged else MUTED,"mm")
    return im.resize((W,H),Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    target, pair = load(args.root, args.index)
    frames, times = [], []
    for j in range(1 if args.dry_run else 32):
        if all(r["look"][j]<0 for r in pair):
            break
        diff = pair[0]["look"][j] != pair[1]["look"][j]
        for reveal in [False, True]:
            frames.append(frame(args.index,j,reveal,target,pair))
            times.append(1500 if diff else (380 if reveal else 300))
    if args.dry_run:
        print("dry-run shape", (len(frames), H, W, 3), "VRAM=0 MiB (CPU)")
        return
    times[0], times[-1] = 1300, 2300
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.output, save_all=True, append_images=frames[1:], duration=times, loop=0)


if __name__ == "__main__":
    main()
