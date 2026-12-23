"""Render experiments 17A, 17B and 18 from the archived decisions and example states."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from replay_forager import font, S
from replay_paid_cue import BG, CARD, INSET, TEXT, MUTED, GOLD, COLORS

W, H = 1080, 616
NAMES = {"a": ("flip", "stop", "stay"),
         "18": ("rule_save_on", "rule_old_on", "rule_train_on"),
         "b": ("rule_save_on", "rule_save_off", "rule_train_on", "rule_train_off")}
TITLES = {"a": ("餌を反転・更新継続", "餌を反転・更新停止", "餌は不変・更新継続"),
          "18": ("P　新見本・2回目に訓練", "Q　旧見本・2回目に訓練", "R　旧見本・1回目に訓練"),
          "b": ("保存先行・あり", "保存先行・なし", "訓練先行・あり", "訓練先行・なし")}
PALETTE = (COLORS[0], COLORS[1], "#c6a4ee")


def load(root, row):
    info = json.loads((root/"summary.json").read_text())
    study = info["study"]
    if info["stage"] != "confirm" or info["status"] != "ok" or row not in info["examples"]:
        raise ValueError("select an archived confirmation example")
    with (root/"paired.csv").open() as stream:
        line = next(r for r in csv.DictReader(stream) if int(r["index"]) == row)
    with np.load(root/"inputs.npz") as z:
        roles = z["roles"][row]
        if int(line["seed"]) != z["seed"][row]:
            raise ValueError("seed mismatch")
    panels = []
    with np.load(root/"decisions.npz") as rec, np.load(root/"examples.npz") as ex:
        i = np.flatnonzero(ex["index"] == row).item()
        for name in NAMES[study]:
            choice = roles[rec[name][row]//2]
            p = ex[name+"_p"][i]
            assert choice.shape == p.shape == (256,) and np.all((p >= 0) & (p <= 1))
            for code, role in enumerate("KU"):
                for t, block in enumerate(choice.reshape(4,64)):
                    assert (block == code).sum() == int(line[f"{name}_{role}{t}"])
            assert abs(p[128:].mean(dtype=float)-float(line[name+"_probability"])) < 1e-10
            if study == "a":
                values = ex[name+"_body"][i]
                assert values.shape == (256,) and values[-1] == float(line[name+"_end_body"])
            else:
                field = name + ("_score" if study == "18" else "_C")
                values = np.r_[np.zeros(128), ex[field][i]]
                assert values.shape == (256,) and abs(values[-1]-float(line[field])) < 1e-10
            panels.append((choice,p,values))
    for panel in panels[1:]:
        for a, b in zip(panels[0], panel, strict=True):
            np.testing.assert_array_equal(a[:128], b[:128])
    if study == "b":
        for k in (0,1):
            np.testing.assert_array_equal(panels[1][k], panels[3][k])
    return study, panels


def frame(data, row, end):
    study, panels = data
    a = study == "a"
    im = Image.new("RGB", (W*S,H*S), BG)
    d = ImageDraw.Draw(im)

    def label(x,y,s,size=15,color=TEXT,anchor="lm"):
        d.text((x*S,y*S), s, font=font(size), fill=color, anchor=anchor)

    def box(x,y,w,h,color,r=0):
        rect = (x*S,y*S,(x+w)*S,(y+h)*S)
        d.rounded_rectangle(rect, radius=r*S, fill=color)

    title = ("実験17A　餌の多い場所が変わると、通う場所も変わるか" if a else
             "実験17B　採点する順番で、新しい規則への反応は変わるか")
    if study == "18":
        title = "実験18　最初の訓練を、どの見本で採点するか"
    label(24,32,title,23)
    label(W-24,32,f"組 {row}　｜　{end:03} / 256 室",20,GOLD,"rm")
    legend = ("K　初めは餌が少ない", "U　初めは餌が多い", "N　中間") if a else (
              "K　新しい規則が出る", "U　初めから規則あり", "N　雑音")
    for j, desc in enumerate(legend):
        x = [25,232,438][j]
        box(x,66,11,11,PALETTE[j],3)
        label(x+20,72,desc,15,PALETTE[j])
    phase = ("左と中央で K が有利に" if a else "K が無地から規則のある模様へ")
    label(W-24,72,"共通の前半" if end<=128 else phase,16,GOLD,"rm")
    box(24,98,W-48,4,CARD)
    box(24,98,(W-48)*end/256,4,GOLD)
    box(W/2-1,93,2,14,TEXT)
    stride = (W-24)/len(panels)
    w = stride-44
    for j,(choice,p,values) in enumerate(panels):
        x = 18+stride*j
        box(x,122,stride-12,435,CARD,12)
        x += 16
        label(x,151,TITLES[study][j],19)
        label(x,192,"K を選ぶ確率",14)
        label(x+w,192,f"{100*p[end-1]:.1f} %",20,COLORS[0],"rm")
        box(x,219,w,92,INSET,5)
        box(x,265,w,.6,"#34495b")
        box(x+w/2,219,1,92,"#607386")
        points = [((x+w*t/255)*S,(310-90*float(p[t]))*S) for t in range(end)]
        if len(points) > 1:
            d.line(points,fill=COLORS[0],width=2*S)
        px,py=points[-1]
        d.ellipse((px-3*S,py-3*S,px+3*S,py+3*S),fill=GOLD)
        label(x,330,"1室",12,MUTED)
        label(x+w/2,330,"129室",12,MUTED,"mm")
        label(x+w,330,"256室",12,MUTED,"rm")
        label(x,365,"食後の身体量" if a else "後半の K 累積点",14,MUTED)
        value = f"{values[end-1]:.3f}" if a else (f"{values[end-1]:+.4f}" if end>128 else "開始前")
        label(x+w,365,value,17,TEXT,"rm")
        label(x,399,"後半の K 訪問",14,MUTED)
        visits = (choice[128:end]==0).sum()
        label(x+w,399,f"{visits} / {end-128} 回" if end>128 else "開始前",17,GOLD,"rm")
        for t in range(256):
            box(x+(t%32)*w/32,428+(t//32)*14+(t>=128)*6,w/32-1.5,11,
                PALETTE[choice[t]] if t<end else INSET,1)
    label(24,586,"選んだ場所を左上から4室ずつ表示。上下で前半と後半を区切る。",14,MUTED)
    note = "全て進捗報酬なし。停止するのは後半の行動重み。" if a else "あり／なしは後半の進捗報酬。累積点は両方で記録。"
    if study == "18":
        note = "訓練の開始は後半の K 訪問順。累積点は係数を掛ける前。"
    label(W-24,586,note,14,GOLD,"rm")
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
    steps = list(range(4,257,4))
    if panels[0] == "18":
        # Pause on the actual first training event in each condition.
        events = [129+i for choice,p,values in panels[1:]
                  for i in np.flatnonzero(values[128:] != 0)[:1]]
        steps = sorted(set(steps+events))
    frames = [frame(panels,a.index,k) for k in steps]
    times = [850 if panels[0] == "18" and k in events else 145 for k in steps]
    times[steps.index(128)], times[-1] = 1250, 2200
    frames[0].save(a.output,save_all=True,append_images=frames[1:],duration=times,loop=0)


if __name__ == "__main__":
    main()
