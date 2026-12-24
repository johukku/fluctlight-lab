"""Draw experiments 23, 23B, 23C and the repeated price test from the archived records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from fluctlight.rule_plot import INK, GOLD, GRAY
from plot_anomaly import TEAL, VIOLET, number, rows, whisker
from plot_checking import style

SKY = "#3f7fd6"                                              # born with one half; told apart from TEAL and INK in the same panel
PARTS = ("price", "main", "switch", "audit")


def load(root, stage):
    s = {p: json.loads((root/p/stage/"summary.json").read_text()) for p in PARTS}
    c = {}
    for p in PARTS[1:]:
        with np.load(root/p/stage/"curves.npz") as f:
            names, what = [str(v) for v in f["names"]], [str(v) for v in f["what"]]
            c[p] = {(k, w): f["sums"][j, :, i].astype(float) for i, k in enumerate(names) for j, w in enumerate(what)} | {"units": int(f["units"])}
    return s, c


def legend(ax, n=3):
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-.02, -.14), ncol=n, fontsize=10, columnspacing=1.2, handlelength=1.6)


def percent(ax, axis="y"):
    getattr(ax, axis+"axis").set_major_formatter(lambda v, _: f"{100*v:.0f}%")


def price(ax, s, _):
    s = s["price"]
    ax.set_title("① 価格の再検証：教訓が「払え」から「払うな」に変わる値段", loc="left", pad=12)
    p = np.array(s["prices"])
    ax.axvspan(0, .5, color=GRAY, alpha=.22, lw=0)
    ax.text(.01, -52, "実験22Bが\n試した範囲", fontsize=9.5, va="bottom")
    ax.axhline(0, color=GRAY, lw=1)
    for (k, color, name), r in zip((("trace", GOLD, "いつもの学び方"), ("reflect", TEAL, "振り返り")), s["tables"]["price"]):
        y = 1000*np.array(s["story"][k]["felt"])
        ax.plot(p, y, color=color, lw=2.4, label=name)
        if r["price"] is not None:
            ax.plot(r["price"], 0, "o", ms=9, color=color, zorder=5)
            ax.annotate(f"{r['price']:.3f}\n（値打ちの{r['ratio']:.2f}倍）", (r["price"], 0), (r["price"]+.03, 5), fontsize=10.5, va="bottom")
        ax.plot([r["value"]]*2, [-5, 5], color=color, lw=2.4, ls=(0, (1, 1)))
    ax.plot([], [], color=INK, lw=2, ls=(0, (1, 1)), label="確認の本当の値打ち")
    ax.set_xlim(0, 1.25)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}".replace("-", "−"))
    ax.set_xlabel("確認料（食べ物の量）")
    ax.set_ylabel("教訓 ×1000")
    legend(ax)


def survival(ax, _, c):
    c = c["main"]
    ax.set_title("② 生まれてから64日の生存", loc="left", pad=12)
    x, n = np.arange(65), 3*c["units"]
    for k, color, name in (("R90", TEAL, "9割払って生まれる"), ("R50", SKY, "5割払って生まれる"), ("F0", INK, "一度も払わない")):
        for cue, line in (("U", "-"), ("N", "--")):
            y = c[k if k == "F0" else f"{k}|{cue}", "alive"].sum(0)/n
            if k == "F0" and cue == "N":
                continue
            ax.plot(x, np.r_[1, y[:64]], line, color=color, lw=2.4, label=name if cue == "U" else None)
            ax.text(65, y[63], f"{100*y[63]:.1f}%", va="center", fontsize=10.5)
    for line, name in (("-", "役立つ合図"), ("--", "役立たない合図")):
        ax.plot([], [], line, color=GRAY, lw=1.8, label=name)
    percent(ax)
    ax.set_yticks([.8, .85, .9, .95, 1])
    ax.set_xlim(0, 71)
    ax.set_xticks([0, 16, 32, 48, 64])
    ax.set_xlabel("日")
    legend(ax)


def lifeline(ax, s, _):
    ax.set_title("③ 多く払うと助かるのは、いつか（役立つ合図、生存率の差）", loc="left", pad=12)
    t = s["main"]["tables"]
    got = (("貧しく、未経験\n（普通の出生）", t["poor"][0]), ("豊かで、未経験\n（貯蔵を40足して出生）", t["poor"][1]), ("貧しく、経験あり\n（49日目に蓄えを失う）", t["poor"][2]))
    ax.axvspan(-.5, .5, color=GRAY, alpha=.25, lw=0)
    for y, (_, r) in enumerate(got):
        v = {k: 100*r[k] for k in ("mean", "lower", "upper")}
        ax.barh(y, v["mean"], height=.46, color=TEAL)
        whisker(ax, y, v)
        ax.text(max(v["upper"], .5)+.08, y, f"{number(v['mean'], 2)} ポイント", va="center")
    rows(ax, [n for n, _ in got])
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_xlim(-.7, max(3.2, 100*got[0][1]["upper"]+1))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace("-", "−"))
    ax.set_xlabel("9割（または時期を限って9割）払う個体 − 5割払う個体　灰色＝実用上は同じ")


def switched(ax, s, c):
    c = c["switch"]
    ax.set_title("④ 49日目に合図が変わった後の、払う確率", loc="left", pad=12)
    x = np.arange(1, 257)
    ax.axvline(48, color=INK, lw=1, ls=":")
    for p, color, name in (("UU", TEAL, "ずっと役立つ"), ("UN", GOLD, "役立つ → 役立たない"), ("NU", VIOLET, "役立たない → 役立つ")):
        for extra, line in (("", "-"), (" hungry", "--")):
            k = f"R90{extra}|{p}"
            ax.plot(x, c[k, "q"].sum(0)/c[k, "alive"].sum(0), line, color=color, lw=2.4, label=name if not extra else None)
    ax.plot(x[48:], (c["R90 reads|NU", "q"].sum(0)/c["R90 reads|NU", "alive"].sum(0))[48:], ":", color=VIOLET, lw=2.4)
    ax.plot([], [], "--", color=INK, lw=1.6, label="毎朝、空腹に戻した場合")
    ax.plot([], [], ":", color=INK, lw=2, label="合図の読み方だけを与えた場合")
    percent(ax)
    ax.set_ylim(.5, 1)
    ax.set_xlim(0, 256)
    ax.set_xticks([0, 48, 96, 128, 192, 256])
    ax.set_xlabel("日（9割で生まれて振り返る個体のうち、生きているものの平均）")
    legend(ax, 2)


def quitting(ax, s, c):
    c = c["audit"]
    ax.set_title("⑤ 役立たない合図に、いつまで払い続けるか", loc="left", pad=12)
    x = np.arange(1, 49)
    for k, color, name in (("R90", TEAL, "9割から、身体の損得で学ぶ"), ("A", VIOLET, "答え合わせをためる（5割から）"), ("W", GOLD, "信じて払い、一度外れたらやめる")):
        y = c[f"{k}|N", "paid"].sum(0)/c[f"{k}|N", "started"].sum(0)
        ax.plot(x, y[:48], color=color, lw=2.4, label=name)
        alive = s["audit"]["lives"][f"{k}|N"]["alive"][-1]
        ax.text(48.6, y[47], f"生存 {100*alive:.0f}%", va="center", fontsize=10.5)
    percent(ax)
    ax.set_ylim(-.05, 1.03)
    ax.set_xlim(0, 56)
    ax.set_xticks([1, 8, 16, 32, 48])
    ax.set_xlabel("日（右端は256日後の生存率）")
    ax.set_ylabel("その日に払った割合")
    legend(ax, 1)


def worlds(ax, s, _):
    s = s["audit"]
    ax.set_title("⑥ 役立つ合図の世界に生まれる割合と、一生の手取り", loc="left", pad=12)
    net = lambda k: s["lives"][k]["net"]["mean"]
    zero = net("F0")
    ax.axhline(0, color=INK, lw=2)
    ax.text(1.16, 14, "一度も\n払わない", fontsize=10.5, va="bottom", ha="right")
    for k, color, line, name in (("F100", GRAY, "-", "いつも払う"), ("R90", TEAL, "-", "9割から振り返り"), ("A", VIOLET, "-", "答え合わせ"), ("W", GOLD, "-", "一度外れたらやめる")):
        u, n = net(k+"|U")-zero, net(k+"|N")-zero
        ax.plot([0, 1], [n, u], line, color=color, lw=2.4, label=name)
    ax.axvline(.5, color=INK, lw=1, ls=":")
    percent(ax, "x")
    ax.set_xlim(0, 1.17)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}".replace("-", "−").replace("+0", "0"))
    ax.set_xlabel("役立つ世界の割合")
    ax.set_ylabel("「一度も払わない」との差")
    legend(ax, 4)


def plot(root, stage, path):
    s, c = load(root, stage)
    with plt.rc_context(style()):
        fig, ax = plt.subplots(3, 2, figsize=(14.8, 16.8), dpi=110)
        fig.subplots_adjust(left=.13, right=.975, top=.915, bottom=.075, hspace=.5, wspace=.3)
        name = dict(confirm="確認", dev="開発", smoke="動作確認")[stage]
        fig.suptitle(f"実験23・23B・23C　生まれつきの確かめ癖　｜　{name} 価格 {s['price']['units']:,}組・23 {s['main']['units']:,}組・23B {s['switch']['units']:,}組・23C {s['audit']['units']:,}組",
                     fontsize=16, y=.965)
        for a, f in zip(ax.flat, (price, survival, lifeline, switched, quitting, worlds)):
            f(a, s, c)
        fig.savefig(path, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--dry-run", action="store_true", help="read the records, draw nothing")
    o = parser.parse_args()
    if o.dry_run:
        print({p: v["exp_id"] for p, v in load(o.root, o.stage)[0].items()})
    else:
        plot(o.root, o.stage, o.output)
