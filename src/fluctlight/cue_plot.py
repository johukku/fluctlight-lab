"""Summarize the two predeclared effects and their different denominators."""
import os

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np


def plot(report, path):
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    ink, green, blue = "#142f42", "#00796d", "#4164a0"
    with plt.rc_context({"font.family": family, "font.weight": "bold", "text.color": ink,
                         "axes.unicode_minus": False, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#d2dde4",
                         "xtick.color": ink, "ytick.color": ink}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.3), dpi=150)
        fig.subplots_adjust(left=.12, right=.965, top=.74, bottom=.26, wspace=.38)
        stage = "開発" if report["stage"] == "pilot" else "確認"
        fig.suptitle(f"実験14　記号を使えるか、見るために一手を払うか　｜　{stage} {report['n']:,}組",
                     fontsize=16, y=.94)
        a.set_title("予告あり − 無関係　｜　各97.5%区間（pt）", pad=15)
        a.axvline(0, color="#7f96a6", ls="--", lw=1)
        ends = [0.]
        for y, key, color in [(1, "use_pt", green), (0, "look_pt", blue)]:
            item = report["primary"][key]
            lo, hi = item["ci"]
            ends.extend([lo, hi])
            a.plot([lo, hi], [y, y], color=color, lw=3, solid_capstyle="round")
            a.scatter(item["mean"], y, color=color, s=64, zorder=3)
            a.text(.5, y+.24, f"{item['mean']:+.2f}   [{lo:+.2f}, {hi:+.2f}]",
                   ha="center", color=color, transform=a.get_yaxis_transform(),
                   bbox=dict(facecolor="white", edgecolor="none"))
        span = max(.1, np.ptp(ends))
        a.set(xlim=(min(ends)-.1*span, max(ends)+.1*span), ylim=(-.45, 1.65))
        a.set_yticks([1, 0], ["利用", "有料観察"])
        a.tick_params(axis="y", length=0)
        b.set_title("両方が到達した室で「見る」を選んだ割合", pad=15)
        b.set_ylim(0, 100)
        b.set_yticks(np.arange(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
        b.axhline(50, color="#7f96a6", ls="--", lw=1)
        for key, title, color, marker in [("signal", "予告あり", green, "o"), ("random", "無関係", blue, "s")]:
            vals = [100*d[key]/d["common"] if d["common"] else np.nan for d in report["blocks"]]
            b.plot(range(4), vals, marker=marker, label=title, color=color, lw=2, markersize=7)
        b.set_xticks(range(4), ["1〜8室", "9〜16室", "17〜24室", "25〜32室"])
        b.legend(ncol=2, loc="upper center", frameon=False)
        fig.text(.5, .11, "左の利用は4室後の正答確率差。有料観察は共通の室での観察回数差を32で割った値。", ha="center")
        fig.text(.5, .05, "右の分母は各区間で両方が到達した室の延べ数。破線は初期の選択確率50%。", ha="center")
        fig.savefig(path)
        plt.close(fig)
