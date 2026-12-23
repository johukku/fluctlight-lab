"""Draw experiments 20, 20B and 20C from the summary.json of the archived runs."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

from fluctlight.rule_plot import INK, GOLD, GRAY

TEAL, VIOLET = "#00877a", "#7146b8"      # with GOLD: distinguishable in all three pairs
WORLDS = ("S　何度も入れ替わる", "I　一度だけ入れ替わる", "E　早くに一度だけ", "L　遅くに一度だけ")
RULES = (("long", "長い見積もり（64期の記録）"), ("count", "記録の多数決だけ"), ("update_long", "更新の大きさだけの近道"),
         ("end", "期の終わりだけを見る"), ("reverse", "いつも短期の逆"), ("point", "点の符号だけ"), ("short", "一室だけの見積もり"),
         ("swapped", "別の世界の記録"))
NOTES = (("archive", "研究者の記録 64期"), ("tally8", "自分の札 8期"), ("weighted", "同じ札を薄れ方で重み付け"), ("tally4", "自分の札 4期"),
         ("tally2", "自分の札 2期"), ("tally1", "自分の札 1期"), ("swapped", "別の世界を生きた札"))


def bars(ax, rows, focus, unit):
    for y, (name, r, solid) in enumerate(rows):
        ax.barh(y, r["mean"], height=.56, color=TEAL, alpha=1 if solid else .5)
        ax.plot([r["lower"], r["upper"]], [y, y], color=INK, lw=1.6)
        ax.text(max(r["upper"], 0)+.0012, y, f"{r['mean']:+.4f}", va="center", fontsize=10)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows)-.45, -.55)
    ax.axvline(0, color=GRAY, lw=1)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    low, high = min(r[1]["lower"] for r in rows), max(r[1]["upper"] for r in rows)
    ax.set_xlim(min(low, 0)-.002, high+.22*(high-min(low, 0)))
    ax.set_xlabel(unit)


def plot(root, stage, path):
    core, fade, tally = (json.loads((root/p/stage/"summary.json").read_text()) for p in ("core", "fade", "tally"))
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    with plt.rc_context({"font.family": family, "font.weight": "bold", "font.size": 11, "text.color": INK,
                         "axes.titleweight": "bold", "axes.titlesize": 13, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "axes.axisbelow": True}):
        fig, ((a, b), (c, d), (e, f)) = plt.subplots(3, 2, figsize=(14.5, 15.6), dpi=110)
        fig.subplots_adjust(left=.165, right=.97, top=.915, bottom=.055, hspace=.42, wspace=.36)
        name = dict(confirm="確認", dev="開発", smoke="動作確認")[stage]
        fig.suptitle(f"実験20・20B・20C　変化の起き方と、学びの残り方　｜　{name} {core['units']:,}組・{fade['units']:,}状態・{tally['units']:,}組",
                     fontsize=17, y=.965)

        a.set_title("① 一室だけの見積もりは、世界によって逆効果になる", loc="left", pad=12)
        turn = (1, -1, -1, 1)
        for w, (label, r) in enumerate(zip(WORLDS, core["main"][:4])):
            v = [turn[w]*r[k] for k in ("mean", "lower", "upper")]
            a.barh(w, v[0], height=.56, color=TEAL if v[0] > 0 else VIOLET)
            a.plot(v[1:], [w, w], color=INK, lw=1.6)
            a.text(max(v)+.003 if v[0] > 0 else min(v)-.003, w, f"{v[0]:+.4f}", va="center", ha="left" if v[0] > 0 else "right")
        a.axvline(0, color=GRAY, lw=1)
        a.set_yticks(range(4), WORLDS)
        a.set_ylim(3.55, -.55)
        a.set_xlim(-.13, .1)
        a.set_xticks([-.1, -.05, 0, .05, .1])
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        a.set_xlabel("一室だけの見積もり − その逆（64室で食べた量の差）")

        b.set_title("② 始まりと終わりが同じ E と L の途中", loc="left", pad=12)
        rooms = [int(k) for k in core["steps"]]
        for w, label, color, spot in (("L", "L　遅くに変わる", TEAL, (-8, 12)), ("E", "E　早くに変わる", VIOLET, (-118, -4))):
            r = [core["steps"][str(h)][w]["food"] for h in rooms]
            b.fill_between(rooms, [v["lower"] for v in r], [v["upper"] for v in r], color=color, alpha=.15, lw=0)
            b.plot(rooms, [v["mean"] for v in r], color=color, lw=2.2, marker="o", ms=7, mec="white", mew=1.4)
            b.annotate(label, (rooms[-1], r[-1]["mean"]), xytext=spot, textcoords="offset points", ha="right", fontsize=11)
        b.axhline(0, color=GRAY, lw=1)
        b.set_xticks([1, 8, 16, 32, 48, 64])
        b.margins(y=.16)
        b.set_xlabel("分岐からの室数")
        b.set_ylabel("一室だけの見積もり − その逆（累計）")

        c.set_title("③ 何を見れば選べるか（四つの世界の平均）", loc="left", pad=12)
        bars(c, [(n, core["rules"][k]["over_short"], k == "long") for k, n in RULES], None, "一室だけの見積もりとの差（64室で食べた量）")

        d.set_title("④ 同じ一歩でも、薄れ方が違えば答えが逆になる", loc="left", pad=12)
        rows, order = fade["B6"]["rows"], sorted(range(len(fade["rates"])), key=lambda i: fade["rates"][i])
        for w, color, label in (("P", GOLD, "P　＋がまとまって始まる"), ("Q", VIOLET, "Q　すぐ途切れる")):
            for x, i in enumerate(order):
                r = next(r for r in rows if r["rate"] == i and r["world"] == w)
                d.plot([x, x], [r["lower"], r["upper"]], color=color, lw=2.4, zorder=3)
                d.plot(x, r["value"], "o", ms=9, color=color, mec="white", mew=1.4, zorder=4, label=label if x == 0 else None)
                d.plot([x-.27, x+.27], [r["theory"]]*2, color=INK, lw=1.4, zorder=2, label="式の値" if x == 0 and w == "Q" else None)
        d.axhline(0, color=GRAY, lw=1)
        name = {0: "\n残る型", 1: "\n薄れる型"}
        d.set_xticks(range(len(order)), [f"{fade['rates'][i][0]:g}, {fade['rates'][i][1]:g}{name.get(i, '')}" for i in order])
        d.legend(frameon=False, loc="lower right", fontsize=10)
        d.set_xlabel("学習の定数 α, λ（分岐の後だけ替える）")
        d.set_ylabel("12室の合計 ÷ 一室の差")

        e.set_title("⑤ 自分で付けた一つの数で、どこまで選べるか", loc="left", pad=12)
        bars(e, [(n, tally["rules"][k]["over_short"], k == "tally8") for k, n in NOTES], None, "一室だけの見積もりとの差（64室で食べた量）")

        f.set_title("⑥ 過去を何期知っていれば足りるか（実験20）", loc="left", pad=12)
        past = [int(k) for k in core["periods"]]
        for w, (label, color, style) in enumerate((("S", GRAY, "-"), ("I", INK, ":"), ("E", VIOLET, "-"), ("L", TEAL, "-"))):
            y = [100*core["periods"][str(k)]["as_truth"][w] for k in past]
            f.plot(past, y, color=color, lw=2.2, ls=style, marker="o", ms=6, mec="white", mew=1.2, label=label)
        f.set_xscale("log", base=2)
        f.set_xticks(past, [str(k) for k in past])
        f.minorticks_off()
        f.set_ylim(50, 102)
        f.legend(frameon=False, loc="lower right", ncols=2, title="世界")
        f.set_xlabel("渡した過去の期数（1期＝64室）")
        f.set_ylabel("式と同じ方を選んだ組（%）")
        for ax in (a, c, e):
            ax.grid(axis="x", color=GRAY, alpha=.25)
        for ax in (b, d, f):
            ax.grid(axis="y", color=GRAY, alpha=.25)
        fig.text(.5, .012, "線と帯は区間。①④は6項目で補正（両側99.17%）、②③⑤は95%。独立単位は組・状態。E・Lの高確率は1境界0.10、低確率は0.001。",
                 ha="center", fontsize=10)
        fig.savefig(path)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--dry-run", action="store_true")
    o = parser.parse_args()
    if o.dry_run:
        print("dry-run", {p: json.loads((o.root/p/o.stage/"summary.json").read_text())["units"] for p in ("core", "fade", "tally")},
              "VRAM=0 MiB (CPU)")
    else:
        plot(o.root, o.stage, o.output)
