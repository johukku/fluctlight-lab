"""Draw experiments 25 and 25B to 25G from the archived records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from fluctlight.rule_plot import INK, GOLD, GRAY
from plot_anomaly import VIOLET, number, rows
from plot_checking import style
from plot_knowing import TEAL, legend, percent

PARTS = ("plain", "free", "change", "timing", "aware", "rare", "patient")
ODDS = ("0", "1/64", "1/32", "1/16", "1/8", "1/4", "1/2")
DOTS = (0, (1, 1.4))
BLANK = .64
COLOR = dict(G=GOLD, D=VIOLET, I=TEAL, L=VIOLET, B=GRAY, off=GRAY)              # one colour for one way of paying, in every panel


def load(root, stage):
    return {p: json.loads((root/p/stage/"summary.json").read_text()) for p in PARTS}, {p: Curves(root/p/stage/"curves.npz") for p in ("plain", "aware")}


class Curves:
    """Means over units at every slot."""
    def __init__(self, path):
        with np.load(path) as f:
            self.n, self.z = {str(k): i for i, k in enumerate(f["names"])}, {k: f[k] for k in ("chance", "own")}

    def erasing(self, life):
        """At the openings of the periods."""
        return self.z["chance"][self.n[life]][::8, 0, 1]

    def error(self, life):
        return self.z["own"][self.n[life]]


def more(ax, s, c):
    ax.set_title("① 消した後の上達にも点が付くと、消す手が増える", loc="left", pad=12)
    x = np.arange(1, 25)
    for life, color, line, name in (("G", GOLD, "-", "消した後の上達にも点（G）"), ("G sham", INK, DOTS, "同じ点、消去は見せかけ"), ("B", GRAY, "-", "損も引く・別の見本で（B）"), ("D", VIOLET, "-", "消した分を次の練習で引く（D）")):
        ax.plot(x, c["plain"].erasing(life), color=color, ls=line, lw=2.4 if line == "-" else 1.8, label=name)
    percent(ax)
    ax.set_xlim(1, 24)
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.set_xlabel("何回目の機会か（実験25、8枠に一度だけ選び、必ず練習が続く。50%＝五分五分）")
    legend(ax)


def knows(ax, s, _):
    ax.set_title("② いつでも消せる個体は、どの払い方でも知識の多くを失う", loc="left", pad=12)
    free, timing = s["free"], s["timing"]
    got = (("消す手が無い", free, "none", 1, INK), ("消した瞬間に引く（I）", timing, "I", 0, TEAL), ("消した後の上達にも点（G）", timing, "G", 0, GOLD), ("損も引く・別の見本で（B）", timing, "B", 0, GRAY), ("次の練習で引く（D）", timing, "D", 0, VIOLET),
           ("Iと同じ額を次の練習で（L）", timing, "L", 0, VIOLET), ("点がない", timing, "off", 0, GRAY))
    for y, (_, t, life, side, color) in enumerate(got):
        v = t["lives"][life]["e"][side]
        ax.barh(y, v, height=.56, color=color)
        ax.text(v+.012, y, f"{v:.2f}", va="center")
    rows(ax, [n for n, *_ in got])
    ax.axvline(BLANK, color=INK, lw=1.2, ls=":")
    ax.text(BLANK-.01, -.5, "白紙のまま 0.64", ha="right", va="top", fontsize=10)
    ax.set_xlim(0, .7)
    ax.set_xlabel("一生の外れの平均（実験25D、「消す手が無い」だけ25B。小さいほどよく知っている）")


def pushed(ax, s, _):
    ax.set_title("③ 遅れて届く減点は、消す手ではなく、練習する気を削る", loc="left", pad=12)
    late, once = s["timing"]["lives"]["D"]["push"][0], s["timing"]["lives"]["I"]["push"][2]
    x = np.arange(3)
    for k, (v, color, name) in enumerate(((late, VIOLET, "次の練習で引く（D）：消した後、最初の練習で届く点"), (once, TEAL, "消した瞬間に引く（I）：消した枠で届く点"))):
        ax.bar(x+.4*k-.2, v, width=.36, color=color, label=name)
        for a, b in zip(x, v):
            ax.text(a+.4*k-.2, b+(.03 if b >= 0 else -.03), number(b, 2), ha="center", va="bottom" if b >= 0 else "top", fontsize=10.5)
    ax.axhline(0, color=INK, lw=1.2)
    ax.set_xticks(x, ["練習", "消す", "休む"])
    ax.yaxis.set_major_formatter(lambda v, _: number(v, 1) if v else "0")
    ax.margins(y=.16)
    ax.set_xlabel("一生のあいだに、その点が各行動の選びやすさを押した量の合計（実験25D）")
    legend(ax, 1)


def seldom(ax, s, _):
    ax.set_title("④ 変化がまれな世界では、消す手は知識を悪くするだけ", loc="left", pad=12)
    lives, x = s["rare"]["lives"], np.arange(len(ODDS))
    h = np.array([0, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2])
    for life, color, line, name in (("G", GOLD, "-", "Gで払われる個体"), ("D", VIOLET, "-", "Dで払われる個体"), ("never", INK, "--", "決まり：必ず残す"), ("always", GRAY, "--", "決まり：必ず消す"), ("rule", TEAL, "--", "決まり：手がかりと合わなければ消す")):
        e = np.array([lives[f"{life} {q}"]["branch_error"] for q in ODDS])
        ax.plot(x, (1-h)*e[:, 0]+h*e[:, 1], ls=line, marker="o", ms=5, color=color, lw=2.4 if line == "-" else 1.8, label=name)
    ax.set_xticks(x, ["裏返らない", *ODDS[1:]])
    ax.set_ylim(0, None)
    ax.set_xlabel("8枠ごとに規則が裏返る確率（実験25F、選んだ後の最初の練習での外れ）")
    legend(ax)


def loop(ax, s, c):
    ax.set_title("⑤ 長く生きると、覚えては消す、を続ける個体が残る", loc="left", pad=12)
    x, ends = np.arange(1, 1537), []
    for life, color, line, name in (("G sees", GOLD, "-", "G・自信の有無が分かる"), ("G", GOLD, DOTS, "G・分からない"), ("D sees", VIOLET, "-", "D・自信の有無が分かる"), ("off sees", GRAY, "-", "点がない"), ("I sees", TEAL, "-", "I・自信の有無が分かる")):
        y = c["aware"].error(life)
        y = np.convolve(np.pad(y, 16, mode="edge"), np.ones(33)/33, "valid")
        ax.plot(x, y, color=color, ls=line, lw=2.4 if line == "-" else 1.8, label=name)
        ends.append(y[-1])
    last = -1.
    for v in sorted(ends):
        last = max(v, last+.034)
        ax.text(1548, last, f"{v:.2f}", va="center", fontsize=10.5)
    ax.axhline(BLANK, color=INK, lw=1.2, ls=":")
    ax.text(20, BLANK-.012, "白紙のまま 0.64", va="top", fontsize=10)
    ax.set_xlim(1, 1640)
    ax.set_xticks([1, 384, 768, 1152, 1536])
    ax.set_ylim(0, .68)
    ax.set_xlabel("何枠目か（実験25E、外れの平均。33枠でならした）")
    legend(ax)


def patient(ax, s, _):
    ax.set_title("⑥ 先まで見る個体ほど、よく知っているか", loc="left", pad=12)
    lives, x = s["patient"]["lives"], np.arange(3)
    for life, name in (("off", "点がない"), ("G", "G"), ("D", "D"), ("I", "I")):
        y = [lives[f"{life} {t}"]["e_late"][0] for t in (".5", ".8", ".95")]
        ax.plot(x, y, "-o", ms=6, color=COLOR[life], lw=2.4, label=name)
        for a, b in zip(x, y):
            low = life in "DI"                              # above or below the point, so that no two numbers meet
            ax.text(a, b+(-.016 if low else .014), f"{b:.2f}", ha="center", va="top" if low else "bottom", fontsize=10)
    ax.set_xticks(x, ["短い（0.5）", "いつもの（0.8）", "長い（0.95）"])
    ax.set_xlim(-.3, 2.3)
    ax.set_ylim(0, None)
    ax.set_xlabel("点がどれだけ前の行動まで届くか（実験25G、一手ごとに残る割合。後半の外れ）")
    legend(ax, 4)


def plot(root, stage, path):
    s, c = load(root, stage)
    with plt.rc_context(style()):
        fig, ax = plt.subplots(3, 2, figsize=(14.8, 16.8), dpi=110)
        fig.subplots_adjust(left=.115, right=.975, top=.925, bottom=.075, hspace=.5, wspace=.3)
        name = dict(confirm="確認", dev="開発", smoke="動作確認")[stage]
        n = sorted({s[p]["units"] for p in PARTS})
        size = f"{n[0]:,}組" if len(n) == 1 else f"{n[0]:,}〜{n[-1]:,}組"
        fig.suptitle(f"実験25・25B〜25G　忘れて覚え直せば、もう一度得をするか　｜　{name} 各{size}", fontsize=15, y=.968)
        for a, f in zip(ax.flat, (more, knows, pushed, seldom, loop, patient)):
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
