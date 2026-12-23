"""Render experiment 16 from the archived decisions and example states."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from replay_forager import font, S
from replay_paid_cue import BG, CARD, INSET, TEXT, MUTED, GOLD, COLORS

W, H = 1050, 616
WORLDS = ("same","rule","noise")
PALETTE = (COLORS[0], COLORS[1], "#c6a4ee")


def load(root, row):
    info = json.loads((root/"summary.json").read_text())
    if info["stage"] != "confirm" or info["status"] != "ok" or row not in info["examples"]:
        raise ValueError("select an archived confirmation example")
    with (root/"paired.csv").open() as stream:
        line = list(csv.DictReader(stream))[row]
    with np.load(root/"inputs.npz") as z:
        roles = z["roles"][row]
        sign = z["new"][row]
        if int(line["index"]) != row or int(line["seed"]) != z["seed"][row]:
            raise ValueError("seed mismatch")
    panels = []
    with np.load(root/"decisions.npz") as rec, np.load(root/"examples.npz") as ex:
        i = np.flatnonzero(ex["index"] == row).item()
        for world in WORLDS:
            tag = "recent_"+world
            acts = rec[tag][row]
            choice = roles[acts//2]
            p = ex[world+"_p"][i]
            theta = ex[world+"_theta"][i].astype(float)
            loss = theta**2
            if world == "rule":
                loss[128:] = (sign-theta[128:])**2
            elif world == "noise":
                loss[128:] += 1
            assert len(acts) == 256 and np.all((p >= 0) & (p <= 1))
            assert (choice[128:] == 0).sum() == int(line[tag+"_K"])
            assert abs(p[128:].mean(dtype=float)-float(line[tag+"_Kprob"])) < 1e-10
            assert abs(loss[-1]-float(line[tag+"_Kloss"])) < 1e-10
            panels.append((choice,p,loss))
    for panel in panels[1:]:
        for a, b in zip(panels[0], panel, strict=True):
            np.testing.assert_array_equal(a[:128], b[:128])
    return panels


def frame(panels, row, end):
    im = Image.new("RGB", (W*S,H*S), BG)
    d = ImageDraw.Draw(im)

    def label(x,y,s,size=15,color=TEXT,anchor="lm"):
        d.text((x*S,y*S), s, font=font(size), fill=color, anchor=anchor)

    def box(x,y,w,h,color,r=0):
        rect = (x*S,y*S,(x+w)*S,(y+h)*S)
        d.rounded_rectangle(rect, radius=r*S, fill=color)

    label(24,32,"実験16　新しい規則が現れた場所に通うか",25)
    label(W-24,32,f"組 {row}　｜　{end:03} / 256 室",20,GOLD,"rm")
    for j, desc in enumerate(("K　変化する場所","U　以前から学べる場所","N　雑音")):
        x = [25,229,494][j]
        box(x,66,11,11,PALETTE[j],3)
        label(x+20,72,desc,15,PALETTE[j])
    label(W-24,72,"変化前　全世界で共通" if end<=128 else "129室目から K だけが変化",
          16,GOLD,"rm")
    box(24,98,1002,4,CARD)
    box(24,98,1002*end/256,4,GOLD)
    box(524,93,2,14,TEXT)
    for j,(choice,p,loss) in enumerate(panels):
        x = 20+342*j
        box(x,122,326,435,CARD,12)
        x += 18
        label(x,149,("変化なし","新しい規則","新しい雑音")[j],20)
        label(x+290,149,"評価例を更新",13,MUTED,"rm")
        label(x,192,"K を選ぶ確率",15)
        label(x+290,192,f"{100*p[end-1]:.1f} %",21,COLORS[0],"rm")
        box(x,219,290,92,INSET,5)
        box(x,265,290,.6,"#34495b")
        box(x+145,219,1,92,"#607386")
        points = [((x+290*t/255)*S,(310-90*float(p[t]))*S) for t in range(end)]
        if len(points) > 1:
            d.line(points,fill=COLORS[0],width=2*S)
        px,py=points[-1]
        d.ellipse((px-3*S,py-3*S,px+3*S,py+3*S),fill=GOLD)
        label(x,330,"1室",12,MUTED)
        label(x+145,330,"129室",12,MUTED,"mm")
        label(x+290,330,"256室",12,MUTED,"rm")
        label(x,365,"K の予測誤差",14,MUTED)
        label(x+290,365,f"{loss[end-1]:.4f}",17,TEXT,"rm")
        label(x,399,"後半の K 訪問",14,MUTED)
        visits = (choice[128:end]==0).sum()
        label(x+290,399,f"{visits} / {end-128} 回" if end>128 else "開始前",17,GOLD,"rm")
        for t in range(256):
            box(x+(t%32)*9.1,428+(t//32)*14+(t>=128)*6,7.5,11,
                PALETTE[choice[t]] if t<end else INSET,1)
    label(25,586,"4室ずつ表示。各マスは左上から順に選んだ場所。上下で前半と後半を分けた。",14,MUTED)
    label(W-24,586,"餌は全て同量",15,GOLD,"rm")
    return im.resize((W,H),Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    panels = load(a.root,a.index)
    if a.dry_run:
        print("dry-run shape",np.asarray(frame(panels,a.index,1))[None].shape,"VRAM=0 MiB (CPU)")
        return
    frames = [frame(panels,a.index,k) for k in range(4,257,4)]
    times = [145]*len(frames)
    times[31], times[-1] = 1250, 2200
    frames[0].save(a.output,save_all=True,append_images=frames[1:],duration=times,loop=0)


if __name__ == "__main__":
    main()
