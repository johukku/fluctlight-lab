"""Draw experiments 19B and 19C from summary.json of an archived run."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

from fluctlight.rule_plot import INK, GOLD, GRAY

TEAL, VIOLET = "#00877a", "#7146b8"      # with GOLD: distinguishable in all three pairs

SELVES = [("self", "今の自分の癖"), ("stale", "32室前の自分の癖"), ("same", "同じ餌場の他人の癖 ＊"),
          ("none", "癖を考えない（近道）"), ("other", "別の餌場の他人の癖")]
SOURCES = [("borrowed", "借り物の更新（別の餌場）", VIOLET), ("noself", "確率の引き算を外した更新", GOLD), ("own", "自分の更新", TEAL)]


def plot(root, path):
    s = json.loads((root/"summary.json").read_text())
    rows = {(r["contrast"], r["age"]): r for r in s["owner"]}
    main, t = rows[.875, 512], s["lasting"]
    extra = json.loads((root.parent/"shared/summary.json").read_text())["same"]     # post-hoc run, new seeds
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    stage = dict(confirm="確認", dev="開発", smoke="動作確認")[s["stage"]]
    with plt.rc_context({"font.family": family, "font.weight": "bold", "font.size": 11, "text.color": INK,
                         "axes.titleweight": "bold", "axes.titlesize": 13, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "axes.axisbelow": True}):
        fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(14.5, 10.4), dpi=120)
        fig.subplots_adjust(left=.15, right=.965, top=.875, bottom=.085, hspace=.42, wspace=.3)
        fig.suptitle(f"実験19B・19C　更新の持ち主と、効き目の寿命　｜　{stage} {s['couples']:,}組・{s['states']:,}状態",
                     fontsize=17, y=.965)

        a.set_title("① 誰の癖で見積もるか（自分の更新・512室）", loc="left", pad=12)
        for y, (k, _) in enumerate(SELVES):
            r = extra["lost"]["own"]["other"] if k == "same" else main["lost"]["own"][k]
            a.barh(y, 100*r["value"], height=.5, color=TEAL, alpha=.55 if k == "same" else 1)
            a.plot([100*r["lower"], 100*r["upper"]], [y, y], color=INK, lw=1.6)
            a.text(100*r["upper"]+.5, y, f"{100*r['value']:.2f}%" if r["value"] < .01 else f"{100*r['value']:.1f}%", va="center")
        a.set_yticks(range(5), [v for _, v in SELVES])
        a.set_ylim(4.55, -.55)
        a.set_xlim(0, 100*main["lost"]["own"]["other"]["upper"]*1.22)
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        a.set_xlabel("取りこぼし（%）　硬貨で決めると100%　＊は事後の追試")

        b.set_title("② 癖を考えない近道は、誰の更新なら通用するか", loc="left", pad=12)
        ages = [12, 64, 256, 512]
        for k, label, color in SOURCES:
            r = [rows[.875, x]["lost"][k]["none"] for x in ages]
            b.fill_between(ages, [100*v["lower"] for v in r], [100*v["upper"] for v in r], color=color, alpha=.15, lw=0)
            b.plot(ages, [100*v["value"] for v in r], color=color, lw=2.2, marker="o", ms=8, mec="white", mew=1.5, label=label)
        b.set_xscale("log", base=2)
        b.set_xticks(ages, [str(x) for x in ages])
        b.minorticks_off()
        b.set_ylim(0)
        b.grid(axis="y", color=GRAY, alpha=.25)
        b.set_xlabel("暮らした室数（餌の差 0.875。長いほど癖が強い）")
        b.set_ylabel("近道の取りこぼし（%）")
        b.legend(frameon=False, loc="upper left")

        c.set_title("③ 一度の点は約3割戻り、残りは続く", loc="left", pad=12)
        h = range(1, 17)
        c.plot(h, [100*t["theory"][i-1] for i in h], color=INK, lw=1.8, label="先に立てた式")
        for k, label, color, mark in (("flat", "通常の学習", TEAL, "o"), ("deaf", "基準値に点を知らせない", GOLD, "s")):
            r = [t["left"][k][i-1] for i in h]
            c.errorbar(h, [100*v["value"] for v in r], [100*(v["upper"]-v["value"]) for v in r], fmt=mark, ms=7,
                       color=color, mec="white", mew=1.2, elinewidth=1.4, label=label)
        c.set_ylim(0, 115)
        c.set_xticks([1, 4, 8, 12, 16])
        c.grid(axis="y", color=GRAY, alpha=.25)
        c.set_xlabel("点を通してから入る室")
        c.set_ylabel("残っている重みの変化（%）")
        c.legend(frameon=False, loc="lower left")

        d.set_title("④ 次の一室で正しい選択の、その後の合計", loc="left", pad=12)
        d.axhline(0, color=GRAY, lw=1.2)
        for k, label, color, dy in (("hold", "世界が続く", TEAL, 20), ("swap", "2室目から餌が入れ替わる", GOLD, 38)):
            r = t["total"][k]
            x, v = [q["room"] for q in r], [1000*q["rich"]["value"] for q in r]
            d.fill_between(x, [1000*q["rich"]["lower"] for q in r], [1000*q["rich"]["upper"] for q in r], color=color, alpha=.2, lw=0)
            d.plot(x, v, color=color, lw=2.2, marker="o", ms=7, mec="white", mew=1.2)
            d.annotate(label, (x[-2], v[-2]), xytext=(-14 if k == "hold" else 8, dy), textcoords="offset points",
                       ha="right" if k == "hold" else "center", va="center")
            d.annotate(f"{v[-1]:+.0f}", (x[-1], v[-1]), xytext=(9, 0), textcoords="offset points", va="center")
        d.set_xlim(0, 71)
        d.set_xticks([1, 16, 32, 48, 64])
        d.grid(axis="y", color=GRAY, alpha=.25)
        d.set_xlabel("合計した室数")
        d.set_ylabel("豊富な餌の増減（1,000回あたり）")
        fig.savefig(path, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    o = parser.parse_args()
    if o.dry_run:
        print("dry-run rows", len(json.loads((o.root/"summary.json").read_text())["owner"]), "VRAM=0 MiB (CPU)")
    else:
        plot(o.root, o.output)
