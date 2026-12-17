"""Replay actual gate choices from archived 15A or 15B histories, without resimulation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from replay_forager import font, S
from replay_paid_cue import BG, CARD, INSET, TEXT, MUTED, GOLD, RED, COLORS

LILAC = "#c7a6ff"
W, H = 960, 538


def load(root, i):
    info = json.loads((root/"summary.json").read_text())
    a = info["study"]=="a"
    if (info["stage"] != ("confirm" if a else "explore") or info["status"]!="ok"
            or not 0<=i<info["n"]):
        raise ValueError("expected a valid final run")
    with np.load(root/"inputs.npz") as z:
        inputs = {k:z[k][i] for k in z.files}
    with (root/"paired.csv").open() as stream:
        row = list(csv.DictReader(stream))[i]
    if int(row["index"])!=i or int(row["seed"])!=inputs["seed"]:
        raise ValueError("row mismatch")
    prefix = "signal_" if a else "risk_"
    panels = []
    for mode in (("hunger","off") if a else ("progress","off","error")):
        with np.load(root/f"traces_{mode}.npz") as z:
            r = {k[len(prefix):]:z[k][i] for k in z.files if k.startswith(prefix)}
        if a:
            r["choice"] = r["look"]
            eaten = 3*(2*r["side"]-1==inputs["target"])
            seen = np.where((r["look"]==1)&(r["side"]>=0),inputs["signal"],0)
        else:
            g = r["gate"]
            r["choice"] = np.where(g>=0,inputs["roles"][g],-1)
            seen = np.where(r["side"]>=0,inputs["outcomes"][np.arange(len(g)),g],0)
            eaten = np.where(r["side"]<0,0,np.where(r["choice"]==0,1.125,2*(2*r["side"]-1==seen)))
        np.testing.assert_array_equal(r["seen"],seen)
        np.testing.assert_array_equal(r["eaten"],eaten)
        r["total"] = r["eaten"].cumsum()
        r["energy"] = r["body"]+r["reserve"]
        np.testing.assert_array_equal(r["energy"],8+r["total"]-r["spent"].cumsum())
        if (r["total"][-1]!=float(row[mode+"_"+prefix+"intake"])
                or r["alive"][-1]!=int(row[mode+"_"+prefix+"alive"])):
            raise ValueError("paired totals mismatch")
        panels.append(r)
    return a,panels


def frame(a, panels, i, j):
    im = Image.new("RGB",(W*S,H*S),BG)
    draw = ImageDraw.Draw(im)

    def text(x,y,msg,size=15,col=TEXT,anchor="lm"):
        draw.text((x*S,y*S),msg,font=font(size),fill=col,anchor=anchor)

    def box(x,y,w,h,col,edge=None,r=9):
        draw.rounded_rectangle((x*S,y*S,(x+w)*S,(y+h)*S),r*S,fill=col,outline=edge,width=2*S)

    heading = "15A　予告を見るか、直行するか" if a else "15B　どの領域に入るか"
    text(24,34,"実験"+heading,25)
    text(W-24,34,f"組 {i}　｜　{j+1:02} / {32 if a else 64} 室",18,GOLD,"rm")
    text(24,71,("予告あり　　観察は通常 0.5625 の追加支出　　栄養は片側だけに 3" if a else
                "危険あり　　既知は左右とも 1.125　　学べる未知と雑音は片側だけに 2"),15,MUTED)
    names = ("身体入力あり","身体入力なし") if a else ("進捗あり","進捗なし","誤差報酬")
    tags = ("直行","観察") if a else ("既知","未知","雑音")
    palette = ("#587590",GOLD) if a else (COLORS[1],COLORS[0],LILAC)
    width = 450 if a else 296
    for k,r in enumerate(panels):
        x = 20+k*(width+16)
        c = int(r["choice"][j])
        alive, side = r["alive"][j], r["side"][j]
        col = TEXT if c>=0 else MUTED
        box(x,100,width,382,CARD)
        text(x+18,128,names[k],19,col)
        text(x+width-18,128,("生存" if alive else ("死亡" if c>=0 else "死亡後")),
             15,COLORS[0] if alive else RED,"rm")
        step = (width-28)/len(tags)
        for idx,tag in enumerate(tags):
            left = x+17+idx*step
            box(left,157,step-6,54,INSET,palette[idx] if c==idx else None)
            text(left+(step-6)/2,184,tag,17,palette[idx] if c==idx else MUTED,"mm")
        if c>=0:
            initial = r["body"][j-1] if j else 6.
            detail = (f"入口の身体 {initial:.2f}　　観察確率 {r['p_look'][j]:.2%}" if a else
                      f"進捗 {r['progress'][j]:+.3f}　誤差 {r['error'][j]:.3f}")
        else:
            detail = "行動なし"
        text(x+18,240,detail,14,MUTED)
        action = ("左","右")[side] if side>=0 else "なし"
        if a:
            action = "記号 "+{0:"なし",1:"＋",-1:"−"}[r["seen"][j]]+"　　摂食 "+action
        else:
            action = "摂食 "+action
        text(x+18,276,action,16,col)
        text(x+width-18,276,f"＋{r['eaten'][j]:g}",16,GOLD if r["eaten"][j]>0 else MUTED,"rm")
        text(x+18,311,f"累積摂取　{r['total'][j]:g}",15)
        text(x+18,346,f"残量　{r['energy'][j]:.3f}",15,COLORS[0] if alive else RED)
        text(x+18,386,"選択履歴　左上から順に",13,MUTED)
        cols = 16 if a else 32
        unit = (width-34)/cols
        for t,ch in enumerate(r["choice"]):
            color = palette[ch] if t<=j and ch>=0 else INSET
            box(x+17+t%cols*unit,410+23*(t//cols),unit-2,18,color,TEXT if t==j else None,2)
    text(W/2,510,"身体と貯蔵の合計を残量として表示　／　各室の終了時点" if a else
         "領域名は観察者用　／　進捗と誤差は全条件で計算　／　残量は身体と貯蔵の合計",14,MUTED,"mm")
    return im.resize((W,H),Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--index",type=int,required=True)
    parser.add_argument("--dry-run",action="store_true")
    args = parser.parse_args()
    a,pair = load(args.root,args.index)
    frames,times = [],[]
    diverged = False
    for j in range(1 if args.dry_run else len(pair[0]["choice"])):
        if all(r["choice"][j]<0 for r in pair):
            break
        frames.append(frame(a,pair,args.index,j))
        delta = pair[0]["choice"][j]!=pair[1]["choice"][j]
        died = any(r["choice"][j]>=0 and not r["alive"][j] for r in pair)
        times.append(1400 if (delta and not diverged) or died else (400 if a else 260))
        diverged |= delta
    if args.dry_run:
        print("dry-run shape",(len(frames),H,W,3),"VRAM=0 MiB (CPU)")
        return
    times[0],times[-1] = 1200,2300
    args.output.parent.mkdir(parents=True,exist_ok=True)
    frames[0].save(args.output,save_all=True,append_images=frames[1:],duration=times,loop=0)


if __name__=="__main__":
    main()
