"""Draw experiments 24 and 24B to 24E from the archived records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from fluctlight.rule_plot import INK, GOLD, GRAY
from plot_anomaly import VIOLET, number, rows, whisker
from plot_checking import style

TEAL = "#008a6e"                                            # a little more colour than the TEAL of earlier figures: all checks pass with GOLD and VIOLET
PARTS = ("plain", "known", "fade", "strength", "turning")
STRENGTHS = ("0", "0.25", "0.5", "1", "2", "4", "8")
ODDS = ("0", "1/64", "1/32", "1/16", "1/8")


class Curves:
    """Means over units at every choice; the individuals who knew L and those who knew R are put together by role."""
    def __init__(self, path):
        with np.load(path) as f:
            self.n, self.p, self.wrong = {str(k): i for i, k in enumerate(f["names"])}, f["p"], f["wrong"][:, :, 0]

    def chance(self, life, role):
        """role 0: known at birth, 1: not known, 2: coin tosses, 3: do not look."""
        a, b = self.p[self.n[life+"|L"]], self.p[self.n[life+"|R"]]
        return (a[:, role]+b[:, 1-role if role < 2 else role])/2

    def error(self, life):
        """Of the side known at birth."""
        return (self.wrong[self.n[life+"|L"]][:, 0]+self.wrong[self.n[life+"|R"]][:, 1])/2


def load(root, stage):
    return {p: json.loads((root/p/stage/"summary.json").read_text()) for p in PARTS}, {p: Curves(root/p/stage/"curves.npz") for p in ("plain", "fade")}


def percent(ax, axis="y"):
    getattr(ax, axis+"axis").set_major_formatter(lambda v, _: f"{100*v:.0f}%")


def legend(ax, n=2):
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-.02, -.14), ncol=n, fontsize=10, columnspacing=1.2, handlelength=1.8)


X = np.arange(1, 193)
TICKS = [1, 48, 96, 128, 192]


def leaves(ax, s, c):
    ax.set_title("① 片側を先に学ぶと、まだ知らない側へ払う。学び終えても離れない", loc="left", pad=12)
    for a, b, text in ((1, 48, "はじめ"), (81, 128, "ほぼ学び終えた後")):
        ax.axvspan(a, b, color=GRAY, alpha=.18, lw=0)
        ax.text((a+b)/2, .3295, text, ha="center", va="top", fontsize=10)
    for role, color, name in ((1, TEAL, "まだ知らない側"), (0, GOLD, "先に学んだ側"), (2, VIOLET, "硬貨（学べない）")):
        ax.plot(X, c["plain"].chance("own", role), color=color, lw=2.4, label=name)
    ax.plot(X, c["plain"].chance("off", 1), color=INK, lw=1.6, ls=(0, (1, 1.4)), label="好奇心なし（左右とも同じ）")
    percent(ax)
    ax.set_xlim(1, 192)
    ax.set_xticks(TICKS)
    ax.set_ylim(.2, .335)
    ax.set_xlabel("何回目の選択か（実験24、選ぶ確率の平均。四択なので25%が「特に好まない」）")
    legend(ax)


def number_or_knowledge(ax, s, _):
    ax.set_title("② 同じ番号を同じ回数見た二つの側の、どちらへ払うか", loc="left", pad=12)
    m = s["known"]["more"]
    got = (("自分の上達で払う\nでたらめを覚えた側", "coin", TEAL), ("自分の上達で払う\n逆の規則を覚えた側", "reversed", TEAL), ("回数を数えて払う\nでたらめを覚えた側", "coin table", GRAY), ("回数を数えて払う\n逆の規則を覚えた側", "reversed table", GRAY))
    top = 100*m["reversed: unknown - known, 1-48"]["mean"]
    for y, (_, k, color) in enumerate(got):
        if "table" in k:
            assert m["count tables: unknown - known, largest"][k] == 0
            ax.text(.25, y, "ぴったり 0（全ての組で）", va="center")
            continue
        r = m[k+": unknown - known, 1-48"]
        v = {a: 100*r[b] for a, b in (("mean", "mean"), ("lower", "low"), ("upper", "high"))}
        ax.barh(y, v["mean"], height=.5, color=color)
        whisker(ax, y, v)
        ax.text(v["upper"]+.25, y, f"{number(v['mean'], 1)} ポイント", va="center")
    rows(ax, [n for n, *_ in got])
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlim(0, 1.32*top)
    ax.set_xticks(np.arange(0, 1.32*top, 5))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")
    ax.set_xlabel("（間違って覚えた側 − 正しく覚えた側）の確率、1〜48回（実験24B、ポイント）")


def outdated(ax, s, c):
    ax.set_title("③ 覚えた規則が129回目に裏返った。誰が学び直すか", loc="left", pad=12)
    x, ends = np.arange(121, 193), []
    for k, color, line, name in (("2 lasts flip", GOLD, "-", "自分の上達・強い・癖が残る"), ("0 fades flip", INK, (0, (1, 1.4)), "好奇心なし・癖が薄れる"), ("2 fades table flip", VIOLET, "-", "回数を数える・強い・癖が薄れる"),
                                 ("2 fades flip", TEAL, "-", "自分の上達・強い・癖が薄れる")):
        y = c["fade"].error(k)
        ax.plot(x, y[120:], color=color, lw=2.4 if line == "-" else 1.8, ls=line, label=name)
        ends.append((y[-1], line == "-"))
    last = -1.
    for v, _ in sorted(ends):                                   # numbers at the right end, kept apart
        last = max(v, last+.105)
        ax.text(193.5, last, f"{v:.2f}", va="center", fontsize=10.5)
    ax.axvline(129, color=GRAY, lw=1.2)
    ax.axhline(.64, color=GRAY, lw=1, ls=":")
    ax.text(130.5, .61, "何も知らないとき 0.64", fontsize=9.5, va="top")
    ax.set_xlim(121, 199)
    ax.set_xticks([121, 129, 144, 160, 176, 192])
    ax.set_ylim(0, None)
    ax.set_xlabel("何回目の選択か（実験24C、裏返った側の外れ。小さいほどよく知っている）")
    legend(ax)


def fades(ax, s, c):
    ax.set_title("④ 癖が薄れる個体だけ、学び終えた場所の特別扱いをやめる", loc="left", pad=12)
    for f, color, name in (("fades", TEAL, "癖が薄れる"), ("lasts", GOLD, "癖が残る")):
        ax.plot(X, c["fade"].chance(f"2 {f}", 1), color=color, lw=2.4, label=name)
        ax.plot(X, c["fade"].chance(f"2 {f} renew", 1), color=color, lw=2, ls="--")
    ax.plot([], [], "--", color=INK, lw=1.6, label="同じ個体で、49回目から新しい題材が届き続ける場合")
    ax.axhline(.25, color=INK, lw=1.2, ls=(0, (1, 1.4)))
    percent(ax)
    ax.set_xlim(1, 192)
    ax.set_xticks(TICKS)
    ax.set_xlabel("何回目の選択か（実験24C、好奇心 β=2、まだ知らなかった側を選ぶ確率）")
    legend(ax, 2)


def dose(ax, s, _):
    ax.set_title("⑤ 好奇心は、強いほどよく学べるわけではない", loc="left", pad=12)
    g, x = s["strength"]["more"]["grid"], np.arange(len(STRENGTHS))
    ax.axhline(0, color=INK, lw=1.2)
    knows = g["changing 0.0 0"]["own - knows which is noise"]["mean"]
    ax.axhline(knows, color=VIOLET, lw=1.8, ls="--", label="どこが硬貨かを教わっただけの相手")
    for f, color, name in (("0.0", GOLD, "癖が残る"), ("0.01", TEAL, "癖が薄れる（α 0.01）"), ("0.03", GRAY, "速く薄れる（α 0.03）")):
        r = [g[f"changing {f} {b}"]["none - own"] for b in STRENGTHS]
        y = np.array([v["mean"] for v in r])
        ax.fill_between(x, [v["low"] for v in r], [v["high"] for v in r], color=color, alpha=.22, lw=0)
        ax.plot(x, y, "-o", ms=6, color=color, lw=2.4, label=name)
    ax.set_xticks(x, STRENGTHS)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.2f}".replace("-", "−").replace("+0.00", "0"))
    ax.set_xlabel("好奇心の強さ β（実験24D、新しい題材が3回来る世界。上＝好奇心なしより外れが小さい）")
    legend(ax)


def trap(ax, s, _):
    ax.set_title("⑥ 規則が裏返り続ける場所に、いちばん多く払う", loc="left", pad=12)
    lives, x = s["turning"]["lives"], np.arange(len(ODDS))
    for place, color, name in ((1, GOLD, "裏返る場所"), (0, TEAL, "規則が続く場所"), (2, VIOLET, "硬貨")):
        y = [lives[f"0.5 lasts {q}"]["p"]["97-192"][place] for q in ODDS]
        ax.plot(x, y, "-o", ms=6, color=color, lw=2.4, label=name)
    ax.axhline(.25, color=INK, lw=1.2, ls=(0, (1, 1.4)), label="好奇心なし（約25%）")
    for i, q in enumerate(ODDS):
        v = lives[f"0.5 lasts {q}"]
        ax.text(-.32 if i == 0 else i, v["p"]["97-192"][1]+(.034 if i == 0 else .022), f"外れ {v['error']['self']['97-192'][1]:.2f}", ha="left" if i == 0 else "center", fontsize=10)
    percent(ax)
    ax.set_ylim(.1, .66)
    ax.set_xlim(-.35, 4.35)
    ax.set_xticks(x, ["裏返らない", *ODDS[1:]])
    ax.set_xlabel("一回ごとに裏返る確率（実験24E、97〜192回。「外れ」は、何も知らないと 0.64）")
    legend(ax)


def plot(root, stage, path):
    s, c = load(root, stage)
    with plt.rc_context(style()):
        fig, ax = plt.subplots(3, 2, figsize=(14.8, 16.8), dpi=110)
        fig.subplots_adjust(left=.075, right=.975, top=.925, bottom=.075, hspace=.5, wspace=.33)
        name = dict(confirm="確認", dev="開発", smoke="動作確認")[stage]
        n = [s[p]["units"] for p in PARTS]
        size = f"{n[0]:,}組" if len(set(n)) == 1 else "・".join(f"{t} {v:,}" for t, v in zip(("24", "B", "C", "D", "E"), n))+"組"
        fig.suptitle(f"実験24・24B〜24E　学び終えたら離れるか、変わったら戻るか　｜　{name} {size}", fontsize=15, y=.968)
        for a, f in zip(ax.flat, (leaves, number_or_knowledge, outdated, fades, dose, trap)):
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
