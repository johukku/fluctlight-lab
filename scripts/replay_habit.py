"""Replay archived pairs of lives from experiments 23, 23B and 23C: the same birth, world and draws, two ways of deciding about a check.

The pair is fixed by rule before the confirmation: the first in saved order (seed, then world A, B, C) that fits.
helped  23, useful cue: born with nine in ten lives 256 days, born with one half is dead by day 48.
harmed  23, useless cue: born with nine in ten is dead by day 48, born with one half lives 256 days.
parted  23B: raised with a useful cue, both branches live 256 days; at the end the chance of paying is .9 or more where the
        cue stayed useful and .5 or less where it did not.
quit    23C, useless cue: the one who stops after one miss lives 256 days, nine in ten with looking back is dead by day 48.
Lives are made again from the seed (JAX, GPU) and must equal the archived food, fees and days.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from replay_forager import font, S
from replay_paid_cue import BG, CARD, INSET, TEXT, MUTED, GOLD, RED

W, H = 1080, 716
GREEN, PLAIN = "#5ae2bf", "#8a97a6"
CASES = dict(
    helped=("main", ("R50|U", "R90|U"), 64, "実験23　助かった例：合図が本物の世界", ("生まれつき5割", "生まれつき9割")),
    harmed=("main", ("R50|N", "R90|N"), 64, "実験23　裏目に出た例：合図がでたらめの世界", ("生まれつき5割", "生まれつき9割")),
    parted=("switch", ("R90|UU", "R90|UN"), 256, "実験23B　同じ過去から、二つの未来", ("合図は最後まで本物", "49日目から、合図がでたらめになる")),
    quit=("audit", ("R90|N", "W|N"), 64, "実験23C　やめ方の違い：合図がでたらめの世界", ("9割から、身体の損得で学ぶ", "信じて払い、一度外れたらやめる")))


def choose(u, case):
    names = [str(v) for v in u["names"]]
    a, b = (u["last"][:, :, names.index(k)] for k in CASES[case][1])
    if case == "parted":
        j = [str(v) for v in u["pairs"]].index("UU-UN at the end")
        q = u["pair"][:, :, j]
        fit = (a == 256) & (b == 256) & (q[..., 0] >= .9) & (q[..., 1] <= .5)
    else:
        fit = (b == 256) & (a < 48) if case != "harmed" else (a == 256) & (b < 48)
    hits = np.argwhere(fit)
    return (tuple(int(v) for v in hits[0]) if len(hits) else None), dict(lives=int(fit.size), fit=len(hits))


def scene(u, at, case, s):
    import jax
    import exp23 as e
    jax.config.update("jax_default_matmul_precision", "highest")
    part, pair, days, *_ = CASES[case]
    i, w = at
    ways = e.WAYS[part](s["picks"].get("by_age"))
    first = i//e.BATCH*e.BATCH
    z, cues, signs, r, _ = e.live(u["seed"][first:first+e.BATCH], [ways[k] for k in pair], (), True)
    names, k = [str(v) for v in u["names"]], i-first
    for c, name in enumerate(pair):
        got = (int(r["food"][k, w, c].astype(int).sum()), int(round(16*float(r["fee"][k, w, c].astype(float).sum()))), int(r["alive"][k, w, c].sum()))
        kept = tuple(int(u[n][i, w, names.index(name)]) for n in ("food", "fee", "last"))
        assert got == kept, (name, got, kept)
    kind = [np.where(np.arange(256) >= e.TURN, ways[n]["later"] if ways[n]["later"] >= 0 else ways[n]["kind"], ways[n]["kind"]).astype(int) for n in pair]
    said = np.stack([cues[k, w][v, np.arange(256)] for v in kind])
    gate, lean = r["all_gate"][k, w][:, :, 1], z["leans"][k]
    on = r["all_side"][k, w][:, :, 1] >= 0
    went = np.where(on, np.take_along_axis(np.broadcast_to(lean, (2, 256, 3)), np.maximum(gate, 0)[..., None].astype(int), -1)[..., 0]*signs[k, w], 9)
    return dict(unit=i, world="ABC"[w], seed=int(u["seed"][i]), days=days, sign=signs[k, w], paid=r["paid"][k, w], right=said == signs[k, w], went=went,
                q=e.chance_of_paying(r["pay"])[k, w], stock=(r["body"]+r["reserve"])[k, w].astype(float), last=r["alive"][k, w].sum(-1),
                net=r["food"][k, w]/8-r["fee"][k, w].astype(float), born=[1/(1+np.exp(-2*ways[n]["born"])) for n in pair])


def frame(x, q, case):
    *_, title, names = CASES[case]
    im = Image.new("RGB", (W*S, H*S), BG)
    d = ImageDraw.Draw(im)
    days, step = x["days"], 474/x["days"]

    def label(a, b, s, size=15, color=TEXT, anchor="lm"):
        d.text((a*S, b*S), s, font=font(size), fill=color, anchor=anchor)
    label(24, 32, title, 21)
    label(W-24, 32, f"{q:03d} / {days} 日", 18, GOLD, "rm")
    label(24, 66, f"組 {x['unit']}・世界{x['world']}。体も世界も乱数も同じ。違うのは、下の見出しに書いたことだけ。確認料は 0.25", 14, MUTED)
    top = 40. if days == 64 else float(x["stock"].max())*1.05
    for c in (0, 1):
        a, color = 24+522*c, (GOLD, GREEN)[c]
        d.rounded_rectangle([a*S, 88*S, (a+510)*S, 678*S], 10*S, fill=CARD)
        label(a+18, 112, names[c], 16, color)
        live = np.arange(256) <= x["last"][c]
        told = np.where(x["paid"][c], np.where(x["right"][c], GREEN, RED), INSET)
        rows_ = ((np.where(x["sign"] > 0, "#3f6d8a", "#8a6d3f"), "世界の真相（研究者だけが見る。色の変わり目＝世界が変わった日）"),
                 (told, "払って買った合図（緑＝当たり、赤＝外れ、暗い＝払わなかった）"),
                 (np.select([x["went"][c] == 9, x["went"][c] > 0, x["went"][c] < 0], [INSET, GREEN, RED], PLAIN), "その日に12室を過ごした入口（緑＝豊富、灰＝普通、赤＝乏しい）"))
        for k, (values, text) in enumerate(rows_):
            y = 138+48*k
            label(a+18, y, text, 12, MUTED)
            d.rectangle([(a+18)*S, (y+12)*S, (a+492)*S, (y+30)*S], fill=INSET)
            for t in range(q):
                if live[t]:
                    d.rectangle([(a+18+step*t)*S, (y+12)*S, (a+18+step*(t+1))*S-1, (y+30)*S], fill=str(values[t]))

        def at(t, v, high, y0, y1):
            return (a+18+474*t/days)*S, (y1-(y1-y0)*min(max(v, 0), high)/high)*S
        end = min(q, int(x["last"][c]))
        label(a+18, 290, "本人が払う確率", 12, MUTED)
        for v in (0, .5, 1):
            d.line([at(0, v, 1, 304, 434), at(days, v, 1, 304, 434)], fill="#4c647b" if v == .5 else INSET, width=S)
        d.line([at(0, x["born"][c], 1, 304, 434)]+[at(t+1, x["q"][c, t], 1, 304, 434) for t in range(end)], fill=color, width=4*S, joint="curve")
        label(a+18, 452, f"{100*(x['q'][c, end-1] if end else x['born'][c]):.0f}%", 14, color)
        label(a+18, 482, "蓄え（身体＋貯蔵）。0になると死ぬ"+("" if days > 64 else "。40より上は省略"), 12, MUTED)
        d.line([at(0, 0, top, 498, 618), at(days, 0, top, 498, 618)], fill="#4c647b", width=S)
        d.line([at(0, 8, top, 498, 618)]+[at(t+1, x["stock"][c, t], top, 498, 618) for t in range(min(q, end+1))], fill=color, width=4*S, joint="curve")
        if days == 256 and case == "parted":
            for y0, y1 in ((304, 434), (498, 618)):
                d.line([at(48, 0, 1, y0, y1), at(48, 1, 1, y0, y1)], fill=MUTED, width=S)
        dead = q > x["last"][c]
        label(a+18, 650, f"手取り {x['net'][c, :q].sum():,.0f}　払った日 {int(x['paid'][c, :q].sum())}", 14)
        label(a+492, 650, f"{int(x['last'][c])+1}日目に死亡" if dead else "生きている", 16, RED if dead else GREEN, "rm")
    label(24, 698, "1日＝16室。1室目で払うかどうかを決め、2〜13室目は同じ入口に進む。合図に従うかどうかは、本人が食べながら学ぶ。", 12, MUTED)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="folder with main, switch and audit")
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--example", choices=tuple(CASES), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--still", action="store_true", help="save the last frame only")
    o = parser.parse_args()
    folder = o.root/CASES[o.example][0]/o.stage
    with np.load(folder/"units.npz") as z:
        u = {k: z[k] for k in z.files}
    s = json.loads((folder/"summary.json").read_text())
    assert s["status"] == "ok"
    at, counts = choose(u, o.example)
    print("counts", counts)
    if at is None:
        raise SystemExit("no such pair in this record")
    x = scene(u, at, o.example, s)
    n = x["days"]
    print("unit", x["unit"], "world", x["world"], "seed", x["seed"], "days", x["last"].tolist(), "net", x["net"].sum(1).tolist(), "checks", x["paid"].sum(1).tolist(), "chance at the end", x["q"][:, -1].round(3).tolist())
    if o.dry_run:
        import jax
        print("dry-run shape", np.asarray(frame(x, n, o.example))[None].shape, "peak MiB", round(jax.devices()[0].memory_stats()["peak_bytes_in_use"]/2**20, 1))
    elif o.still:
        frame(x, n, o.example).save(o.output)
    else:
        days = list(range(1, n+1)) if n == 64 else [*range(4, 45, 4), *range(47, 64), *range(66, n+1, 5), n]
        palette = frame(x, n, o.example).quantize(96, dither=Image.Dither.NONE)      # one palette for every frame
        frames = [frame(x, q, o.example).quantize(palette=palette, dither=Image.Dither.NONE) for q in days]
        frames[0].save(o.output, save_all=True, append_images=frames[1:], duration=[900]+[170]*(len(days)-2)+[4500], loop=0)


if __name__ == "__main__":
    main()
