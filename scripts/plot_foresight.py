"""Draw experiment 19 from an archived record. Reads summary.json and paired.csv only."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

from fluctlight.rule_plot import INK, TEAL, BLUE, GOLD, GRAY

RULES = [("predict", "予測して選ぶ", TEAL), ("update", "更新量だけで選ぶ", BLUE),
         ("recent", "最後の入口が豊富なら通す", GOLD), ("against", "その逆", GOLD),
         ("swap", "予測を入れ替える", GRAY), ("cut", "予測を切る", GRAY),
         ("on", "いつも通す・いつも止める", GRAY)]


def plot(root, path):
    s = json.loads((root/"summary.json").read_text())
    t = np.genfromtxt(root/"paired.csv", delimiter=",", names=True)
    j, n = s["judgement"], s["n"]
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    stage = dict(confirm="確認", dev="開発", smoke="動作確認")[s["stage"]]
    with plt.rc_context({"font.family": family, "font.weight": "bold", "text.color": INK,
                         "axes.titleweight": "bold", "axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": GRAY,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK}):
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.5, 6.3), dpi=125, width_ratios=(1.15, 1, 1.05))
        fig.subplots_adjust(left=.142, right=.978, top=.79, bottom=.2, wspace=.36)
        fig.suptitle(f"実験19　点を一度だけ使う判断は、得と損の向きに合わせて変わるか　｜　{stage} {n:,}組",
                     fontsize=16, y=.945)
        a.set_title("二つの世界を選び分けた得点（平均）", pad=12)
        a.axvline(0, c=GRAY, lw=1)
        a.axvline(.2, c=INK, ls=":", lw=1.4)
        a.text(.24, -.68, "基準 +0.20", ha="left", fontsize=9.5)
        for y, (key, label, color) in enumerate(RULES):
            arm = j["arms"][key]
            m, h = arm["score"]["mean"], arm["half"]
            a.barh(y, m, height=.56, color=color, alpha=.9)
            a.plot([max(-1, m-h), min(1, m+h)], [y, y], color=INK, lw=2)
            edge = min(1, m+h)+.05 if m >= 0 else max(-1, m-h)-.05
            a.text(edge, y, f"{m:+.3f}" if m else "0", va="center", ha="left" if m >= 0 else "right",
                   color=INK, fontsize=10.5)
        a.set_yticks(range(len(RULES)), [r[1] for r in RULES])
        a.set_ylim(len(RULES)-.45, -.95)
        a.set_xlim(-1.4, 1.4)
        a.set_xticks([-1, -.5, 0, .5, 1])
        a.tick_params(axis="y", length=0)
        a.set_xlabel("細線は片側2.5%ずつのHoeffding区間", labelpad=8)

        b.set_title("見積もった変化と、実際の変化", pad=12)
        x, y = 1000*t["guessed"], 1000*t["delta"]
        lim = 1.06*max(np.abs(x).max(), np.abs(y).max())
        b.axhline(0, c=GRAY, lw=.8)
        b.axvline(0, c=GRAY, lw=.8)
        b.plot([-lim, lim], [-lim, lim], c=GOLD, lw=1.3, zorder=1)
        b.scatter(x, y, s=5 if n > 1000 else 14, c=TEAL, alpha=.18 if n > 1000 else .55, lw=0, zorder=2)
        b.set_xlim(-lim, lim)
        b.set_ylim(-lim, lim)
        b.set_aspect("equal")
        b.set_xlabel("本人の一次近似")
        b.set_ylabel("両枝を動かした実測")
        b.text(.03, .97, "豊富な餌に当たる確率の差\n（1,000回あたりの回数）", transform=b.transAxes, va="top", fontsize=9.5)

        c.set_title("予測 − 簡単な方法（同じ組の得点差）", pad=12)
        c.axvline(0, c=GRAY, ls="--", lw=1.1)
        names = dict(update="更新量だけ", recent="最後の入口", against="最後の入口の逆", cut="予測を切る")
        for y, (key, label) in enumerate(names.items()):
            r = j["rivals"][key]
            color = TEAL if r["lower"] > 0 else GOLD
            c.plot([r["lower"], r["upper"]], [y, y], lw=4, color=color, solid_capstyle="round")
            c.scatter(r["mean"], y, s=58, color=color, zorder=3)
            c.text(r["mean"], y-.23, f"{r['mean']:+.4f}  ［{r['lower']:+.3f}, {r['upper']:+.3f}］", ha="center", fontsize=10)
        c.set_yticks(range(len(names)), names.values())
        c.set_ylim(len(names)-.5, -.65)
        low = min(r["lower"] for r in j["rivals"].values())
        c.set_xlim(min(-.35, low-.1), 2.45)
        c.tick_params(axis="y", length=0)
        c.set_xlabel("4比較を合わせて片側5%のHoeffding区間", labelpad=8)
        fig.text(.5, .045, f"得点は両世界とも正解で+1、両方逆で−1、それ以外と微小な差（|Δ|<0.001）は0。"
                 f"身体の利益は1室・1世界あたり平均 {j['gain']['mean']:+.6f}（二乗不足）。", ha="center", fontsize=10.5)
        fig.savefig(path, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    o = parser.parse_args()
    if o.dry_run:
        print("dry-run columns", len(np.genfromtxt(o.root/"paired.csv", delimiter=",", names=True, max_rows=2).dtype.names),
              "VRAM=0 MiB (CPU)")
    else:
        plot(o.root, o.output)
