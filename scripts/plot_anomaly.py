"""Draw experiments 21, 21B and 21C from the summary.json of the archived runs."""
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
RULES = (("world_known", "世界の規則を知る計算者"), ("two_tokens", "二枚の札（原案）"), ("neighbour", "同じ世界の別個体の札"),
         ("table3", "直前3期の形ごとの表"), ("fixed_change_hold", "固定：一度は変え、二度は保つ"), ("one_token", "一枚の札"), ("newest", "直近の期を信じる"),
         ("exchanged", "別の世界を生きた札"), ("last5", "最後の5期の多数決"), ("last3", "最後の3期の多数決"), ("votes", "全ての期の多数決"),
         ("on", "いつも通す"), ("opposite", "直近の逆"))
LIVES = (("plain", "これまでの個体"), ("pair", "直近＋多数決"), ("latest", "直近の期だけ"), ("sham", "他人の異変の形"), ("tokens", "原案の二枚の札"),
         ("best", "最良の予想（＋か−）"), ("own", "自分で学んだ異変の意味"), ("odds", "最良の予想＋確信度"), ("today", "今日の一口"),
         ("own_today", "今日の一口＋異変の意味"))


def number(v, digits=4):
    return f"{v:+.{digits}f}".replace("-", "−")


def whisker(ax, y, r, color=INK):
    ax.plot([r["lower"], r["upper"]], [y, y], color=color, lw=1.6, zorder=4)


def rows(ax, names):
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names)-.45, -.55)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def plot(root, stage, path):
    t, o = (json.loads((root/p/stage/"summary.json").read_text()) for p in ("token", "own"))
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    with plt.rc_context({"font.family": family, "font.weight": "bold", "font.size": 11, "text.color": INK,
                         "axes.titleweight": "bold", "axes.titlesize": 13, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "axes.axisbelow": True}):
        fig, ((a, b), (c, d), (e, f)) = plt.subplots(3, 2, figsize=(14.8, 16.4), dpi=110)
        fig.subplots_adjust(left=.185, right=.975, top=.915, bottom=.06, hspace=.4, wspace=.42)
        name = dict(confirm="確認", dev="開発", smoke="動作確認")[stage]
        fig.suptitle(f"実験21・21B・21C　異変をどう受け止めるか　｜　{name} {t['units']:,}組・{o['units']:,}組", fontsize=17, y=.965)

        a.set_title("① 原案の札：同じ直前でも、経験した世界で予想が分かれる", loc="left", pad=12)
        m, s = t["main"], t["B"]
        share = [("A　一度", m[0], 1), ("B　一度", m[1], 0), ("C　一度", s[0], 0), ("A　二度", m[2], 0), ("B　二度", m[3], 0), ("C　二度", s[1], 1)]
        for y, (_, r, keep) in enumerate(share):
            v = r if keep else dict(mean=1-r["mean"], lower=1-r["upper"], upper=1-r["lower"])
            a.barh(y, v["mean"]-.5, left=.5, height=.56, color=TEAL if v["mean"] > .5 else VIOLET)
            whisker(a, y, v)
            a.text(v["upper"]+.015 if v["mean"] > .5 else v["lower"]-.015, y, f"{100*v['mean']:.0f}%", va="center",
                   ha="left" if v["mean"] > .5 else "right")
        rows(a, [r[0] for r in share])
        a.axvline(.5, color=GRAY, lw=1)
        a.set_xlim(0, 1)
        a.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
        a.set_xlabel("← 新しいほうへ変える　　　　古い判断を保つ →")

        b.set_title("② 項目5：後から選んだ上限は、雑音まで味方につける", loc="left", pad=12)
        five = [("原案：未来を見た後の\n良いほうの手", m[4]), ("公平：未来を見る前に\n式で選んだ手", s[4])]
        for y, (_, r) in enumerate(five):
            b.barh(y, r["mean"], height=.44, color=TEAL if r["lower"] > 0 else GRAY)
            whisker(b, y, r)
            b.text(max(r["upper"], 0)+.0004, y, number(r["mean"]), va="center")
        rows(b, [r[0] for r in five])
        b.axvline(0, color=GRAY, lw=1)
        b.set_xlim(min(0, *(r["lower"] for _, r in five))*1.3-.0005, 1.28*max(r["upper"] for _, r in five))
        b.set_xlabel("世界に合った札 − 両世界で同じ手（64室で食べた量）")

        c.set_title("③ 自然に暮らすときの実利（三世界の平均）", loc="left", pad=12)
        got = [(n, t["rules"][k]["over_newest"], k == "two_tokens") for k, n in RULES]
        got.sort(key=lambda r: -r[1]["mean"])
        for y, (_, r, main) in enumerate(got):
            c.barh(y, r["mean"], height=.6, color=TEAL if r["mean"] > 0 else VIOLET, alpha=1 if main else .5)
            whisker(c, y, r)
            c.text(r["upper"]+.0012 if r["mean"] >= 0 else r["lower"]-.0012, y, number(r["mean"]), va="center", fontsize=9.5,
                   ha="left" if r["mean"] >= 0 else "right")
        rows(c, [r[0] for r in got])
        c.axvline(0, color=GRAY, lw=1)
        low, high = min(r[1]["lower"] for r in got), max(r[1]["upper"] for r in got)
        c.set_xlim(low-.24*(high-low), high+.24*(high-low))
        c.set_xlabel("「直近の期を信じる」との差（64室で食べた量）")

        d.set_title("④ 21C：本人の学習だけで、異変の意味が分かれた", loc="left", pad=12)
        w = np.array(o["own_weights"]["mean"])
        se = np.array(o["own_weights"]["sd"])/np.sqrt(o["units"])*2.89
        for k, (label, color) in enumerate((("一度の異変", GOLD), ("二度の異変", VIOLET))):
            x = np.arange(3)+(k-.5)*.36
            d.bar(x, w[:, 1+k], width=.33, color=color, label=label)
            d.errorbar(x, w[:, 1+k], se[:, 1+k], fmt="none", ecolor=INK, lw=1.6)
            for i in range(3):
                v = w[i, 1+k]
                d.text(x[i], v+np.sign(v)*(se[i, 1+k]+.04), number(v, 2), ha="center", va="bottom" if v > 0 else "top", fontsize=10)
        d.axhline(0, color=GRAY, lw=1)
        d.set_xticks(range(3), ["A\nたいてい元へ戻る", "B\nそのまま変わる", "C\n二度で終わりやすい"])
        d.margins(y=.16)
        d.legend(frameon=False, loc="upper left")
        d.set_ylabel("学んだ重み（＋：新しいほう　−：古いほう）")

        e.set_title("⑤ 一生（64期）で食べた量と、生き残った割合", loc="left", pad=12)
        got = sorted(((n, o["lives"][k], k) for k, n in LIVES), key=lambda r: r[1]["total"]["mean"])
        for y, (_, r, k) in enumerate(got):
            v = r["total"]
            color = GOLD if "today" in k else TEAL
            whisker(e, y, v, color)
            e.plot(v["mean"], y, "o", ms=11 if k in ("own", "today") else 8, color=color, mec="white", mew=1.4, zorder=5)
            e.text(v["upper"]+30, y, f"{v['mean']:,.0f}　生存{100*np.mean(r['alive']):.0f}%", va="center", fontsize=9.5)
        rows(e, [r[0] for r in got])
        e.set_xlim(3000, 5400)
        e.set_xticks([3000, 3500, 4000, 4500])
        e.set_xlabel("生涯の摂取量（緑＝記憶だけ、橙＝今日の餌を使う）")

        f.set_title("⑥ 記憶が要るのは、今日が分かるまでに時間がかかるとき", loc="left", pad=12)
        waits = (1, 8, 16, 32, 48)
        key = lambda k, h: k if h == 1 else f"{k}_{h}"
        for k, label, color, off in (("today", "今日の一口だけ", GOLD, (0, -20)), ("own_today", "今日の一口＋学んだ異変の意味", TEAL, (0, 13))):
            r = [o["lives"][key(k, h)]["total"] for h in waits]
            f.fill_between(range(5), [v["lower"] for v in r], [v["upper"] for v in r], color=color, alpha=.18, lw=0)
            f.plot(range(5), [v["mean"] for v in r], color=color, lw=2.2, marker="o", ms=7, mec="white", mew=1.4, label=label)
        r = o["lives"]["own"]["total"]
        f.axhline(r["mean"], color=INK, lw=1.4, ls=":", label="今日を一切使わず、学んだ異変の意味だけ")
        f.set_xticks(range(5), [f"{h}室" for h in waits])
        f.legend(frameon=False, loc="lower left", fontsize=10)
        f.set_xlabel("今日の餌の情報を使えるようになるまでの遅れ（1期＝64室）")
        f.set_ylabel("生涯の摂取量")
        for ax in (a, b, c, e):
            ax.grid(axis="x", color=GRAY, alpha=.25)
        for ax in (d, f):
            ax.grid(axis="y", color=GRAY, alpha=.25)
        fig.text(.5, .012, "線と帯は区間。①②は各一族の項目数で補正（8項目と6項目）、④は13項目で補正、③⑤⑥は95%。独立単位は組。死亡した個体も分母に残し、死後の摂取は0。",
                 ha="center", fontsize=10)
        fig.savefig(path)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--dry-run", action="store_true")
    x = parser.parse_args()
    if x.dry_run:
        print("dry-run", {p: json.loads((x.root/p/x.stage/"summary.json").read_text())["units"] for p in ("token", "own")}, "VRAM=0 MiB (CPU)")
    else:
        plot(x.root, x.stage, x.output)
