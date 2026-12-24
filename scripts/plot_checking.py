"""Draw experiments 22 and 22B and the second look at 21C from the summary.json of the archived runs."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

from fluctlight.rule_plot import INK, GOLD, GRAY
from plot_anomaly import TEAL, VIOLET, number, rows, whisker

LEARN = (("trace", "いつもの学び方\n（薄れる記憶）"), ("reflect", "一日の終わりの\n振り返り"), ("surprise", "＋驚きへの\n好奇心"), ("progress", "＋上達への\n好奇心"))
FIXED = (("never", "払わない"), ("coin", "半々で払う"), ("always", "いつも払う"))
CELLS = (("A one", "A　一度"), ("B one", "B　一度"), ("C one", "C　一度"), ("A two", "A　二度"), ("B two", "B　二度"), ("C two", "C　二度"))
IDEAL = (.34976, .13560, -.25, .36623, .13560, .15)


def style():
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    font_manager.fontManager.addfont(font)
    return {"font.family": font_manager.FontProperties(fname=font).get_name(), "font.weight": "bold", "font.size": 11, "text.color": INK,
            "axes.titleweight": "bold", "axes.titlesize": 13, "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
            "axes.edgecolor": GRAY, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "axes.axisbelow": True}


def again(ax, r):
    """21C with and without the point."""
    ax.set_title("① 21Cの再点検：好奇心の点の有無で、異変を学ぶ得が変わる", loc="left", pad=12)
    names = (("passed", "好奇心の点あり\n（21Cのまま）"), ("cut", "好奇心の点なし"))
    for y, (k, _) in enumerate(names):
        v = r["pairs"][f"own - latest, point {k}"]
        ax.barh(y, v["mean"], height=.46, color=GRAY if k == "passed" else TEAL)
        whisker(ax, y, v)
        alive = [100*np.mean(r["lives"][f"{n}, point {k}"]["alive"]) for n in ("latest", "own")]
        ax.text(v["upper"]+6, y, f"{number(v['mean'], 0)}　生存 {alive[0]:.0f}% → {alive[1]:.0f}%", va="center")
    rows(ax, [n for _, n in names])
    ax.axvline(0, color=GRAY, lw=1)
    ax.axvline(46, color=INK, lw=1, ls=":")
    ax.text(46, -.5, " 実用の幅 46", fontsize=9.5, va="center")
    ax.set_xlim(0, 1.75*r["pairs"]["own - latest, point passed"]["upper"])
    ax.set_xlabel("異変の意味を学ぶ個体 − 直近の期だけの個体（一生の摂取量）")


def plan(ax, s):
    """22: what a check would bring, by the plan and by this individual, and how often it pays."""
    ax.set_title("② 原案の22：確認の純利益と、本人が払う確率", loc="left", pad=12)
    for y, ((k, _), ideal) in enumerate(zip(CELLS, IDEAL)):
        v = s["d"][k]
        ax.plot([ideal, v["mean"]], [y, y], color=GRAY, lw=1.4, zorder=2)
        ax.plot(ideal, y, "o", ms=9, mfc="white", mec=INK, mew=1.6, zorder=3, label="記憶を使い切る理想の個体（原案の表）" if y == 0 else None)
        ax.plot(v["mean"], y, "o", ms=10, color=TEAL, zorder=4, label="育った本人（複製で実測）" if y == 0 else None)
        ax.text(1.01, y, f"払う確率 {100*s['q'][k]['mean']:.1f}%", va="center", ha="right", transform=ax.get_yaxis_transform())
    rows(ax, [n for _, n in CELLS])
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_xlim(-.32, 1.0)
    ax.set_xticks([-.25, 0, .25, .5], ["−0.25", "0", "+0.25", "+0.50"])
    ax.set_xlabel("一回払うことの純利益（8室の摂取量 − 確認料 0.25）")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-.02, -.13), ncol=2, fontsize=10)


def price(ax, e):
    ax.set_title("③ 一回の確認から本人が受け取る教訓と、確認料", loc="left", pad=12)
    p, top = np.array(e["lesson"]["trace"]["prices"]), e["lesson"]["trace"]["true"]
    ax.axhline(0, color=GRAY, lw=1)
    for k, color, name in (("trace", GOLD, "いつもの学び方"), ("reflect", TEAL, "振り返り")):
        l = e["lesson"][k]
        y, se = 1000*np.array(l["felt"]), 1960*np.array(l["felt_sem"])
        ax.fill_between(p, y-se, y+se, color=color, alpha=.25, lw=0)
        ax.plot(p, y, color=color, lw=2.4)
        inside = l["turning"] <= p[-1]
        ax.plot([p[-1], max(p[-1], l["turning"])], [y[-1], 0 if not inside else y[-1]], ":", color=color, lw=1.6)
        ax.plot(l["turning"], 0, "o", ms=9, mfc=color if inside else "white", mec=color, mew=1.8, zorder=5)
        ax.text(p[-1]+.03, y[-1]+(3 if y[-1] > 0 else 0), name, color=INK, fontsize=10.5, va="bottom" if y[-1] > 0 else "center", bbox=dict(fc="white", ec="none", pad=1))
        ax.text(l["turning"]+(.012 if inside else 0), 2 if inside else -2.5, f"{l['turning']:.2f} で反転"+("" if inside else "\n（延長線）"), fontsize=10.5, va="bottom" if inside else "top", ha="left" if inside else "center")
    low, high = ax.get_ylim()
    ax.set_ylim(low, high+.16*(high-low))
    for v, text in ((.25, "この実験の\n確認料"), (top, f"確認の本当の\n値打ち {top:.2f}")):
        ax.axvline(v, color=INK, lw=1, ls=":")
        ax.text(v+.012, ax.get_ylim()[1], text, fontsize=9.5, va="top")
    ax.set_xlim(-.04, 1.02)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}".replace("-", "−"))
    ax.set_xlabel("確認料（食べ物の量）")
    ax.set_ylabel("教訓 ×1000（＋：もっと払う　−：もう払わない）")


def habit(ax, e):
    ax.set_title("④ 一生の終わりの、払う確率", loc="left", pad=12)
    for y, (k, _) in enumerate(LEARN):
        u, n = e["overall"][f"{k}|1"], e["overall"][f"{k}|0"]
        ax.plot([n["mean"], u["mean"]], [y, y], color=GRAY, lw=2, zorder=2)
        ax.plot(u["mean"], y, "o", ms=11, color=TEAL, zorder=4, label="役に立つ合図" if y == 0 else None)
        ax.plot(n["mean"], y, "X", ms=10, color=VIOLET, zorder=3, label="役に立たない合図" if y == 0 else None)
        a, b = sorted((("u", u["mean"]), ("n", n["mean"])), key=lambda v: v[1])
        ax.text(a[1]-.022, y, f"{100*a[1]:.0f}%", ha="right", va="center")
        ax.text(b[1]+.022, y, f"{100*b[1]:.0f}%", ha="left", va="center")
    rows(ax, [n for _, n in LEARN])
    ax.axvline(.5, color=GRAY, lw=1)
    ax.set_xlim(0, 1.06)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%\n（生まれたとき）", "75%", "100%"])
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-.02, -.13), ncol=2, fontsize=10)


def growth(ax, e):
    ax.set_title("⑤ 払う確率の育ち方（形をならした平均、三世界）", loc="left", pad=12)
    names, share = e["names"], np.array(e["frequency"])
    c = np.array(e["curves"])                                              # [world, condition, block, shape]
    x = 16*np.arange(c.shape[2])+8
    ax.axhline(.5, color=GRAY, lw=1)
    for k, color, name in (("trace", GOLD, "いつもの学び方"), ("reflect", TEAL, "振り返り"), ("surprise", VIOLET, "＋驚き")):
        for cue, style_ in ((1, "-"), (0, "--")):
            y = (c[:, names.index(f"{k}|{cue}")]*share[:, None]).sum(-1).mean(0)
            ax.plot(x, y, style_, color=color, lw=2.4)
        ax.plot([], [], color=color, lw=2.4, label=name)
    ax.plot([], [], "-", color=INK, lw=1.6, label="役に立つ合図")
    ax.plot([], [], "--", color=INK, lw=1.6, label="役に立たない合図")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .5, 1], ["0%", "50%", "100%"])
    ax.set_xlim(0, 256)
    ax.set_xlabel("日")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-.02, -.13), ncol=5, fontsize=10, columnspacing=1.1, handlelength=1.5)


def life(ax, e):
    ax.set_title("⑥ 一生の手取り（食べた量 − 確認料）", loc="left", pad=12)
    got = [(k, n.replace("\n（薄れる記憶）", "").replace("\n", ""), e["lives"].get(f"{k}|1"), e["lives"].get(f"{k}|0", e["lives"]["never|1"])) for k, n in (*FIXED, *LEARN)]
    low = min(r["net"]["mean"] for g in got for r in g[2:])
    for y, (_, _, u, n) in enumerate(got):
        ax.plot([n["net"]["mean"], u["net"]["mean"]], [y, y], color=GRAY, lw=2, zorder=2)
        ax.plot(u["net"]["mean"], y, "o", ms=10, color=TEAL, zorder=4, label="役に立つ合図" if y == 0 else None)
        ax.plot(n["net"]["mean"], y, "X", ms=9, color=VIOLET, zorder=3, label="役に立たない合図" if y == 0 else None)
        ax.text(1.01, y, f"生存 {100*np.mean(u['alive']):.0f}% ／ {100*np.mean(n['alive']):.0f}%", va="center", ha="right", transform=ax.get_yaxis_transform(), fontsize=10)
    rows(ax, [g[1] for g in got])
    ax.set_xlim(low-60, 4960+.42*(4960-low))
    ax.set_xticks([v for v in range(3600, 5001, 400) if v > low-60])
    ax.set_xlabel("一生の手取り　（右端の生存率は、役に立つ／立たない合図の順）")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-.02, -.13), ncol=2, fontsize=10)


def plot(root, stage, path):
    r, s, e = (json.loads((root/p/stage/"summary.json").read_text()) for p in ("recheck", "main", "extend"))
    with plt.rc_context(style()):
        fig, ax = plt.subplots(3, 2, figsize=(14.8, 16.8), dpi=110)
        fig.subplots_adjust(left=.13, right=.975, top=.915, bottom=.065, hspace=.47, wspace=.4)
        name = dict(confirm="確認", dev="開発", smoke="動作確認")[stage]
        fig.suptitle(f"実験22・22B　自分の判断を、いつ確かめるか　｜　{name} 21C再点検 {r['units']:,}組・22 {s['units']:,}組・22B {e['units']:,}組", fontsize=16, y=.965)
        for a, f, v in zip(ax.flat, (again, plan, price, habit, growth, life), (r, s, e, e, e, e)):
            f(a, v)
        fig.savefig(path, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--dry-run", action="store_true", help="read the records, draw nothing")
    o = parser.parse_args()
    if o.dry_run:
        print({p: json.loads((o.root/p/o.stage/"summary.json").read_text())["exp_id"] for p in ("recheck", "main", "extend")})
    else:
        plot(o.root, o.stage, o.output)
