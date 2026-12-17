"""Render experiment 13 from the saved summary."""
import os

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np


def plot(report, path):
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    style = {"font.family": family, "font.weight": "bold", "axes.labelweight": "bold",
             "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
             "axes.unicode_minus": False, "axes.edgecolor": "#bccad6",
             "text.color": "#162d44", "xtick.color": "#254563", "ytick.color": "#254563"}
    with plt.rc_context(style):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=155)
        fig.subplots_adjust(left=.105, right=.97, wspace=.42, top=.73, bottom=.24)
        title = "開発" if report["stage"] == "pilot" else "確認"
        fig.suptitle(f"実験13　餌の見た目が入れ替わった後も、更新を続けると得をするか　｜　{title} {report['n']:,}組",
                     y=.94, fontsize=15)
        pos = np.arange(3)[::-1]
        ax.set_title("15〜96手の平均摂取量", pad=16)
        for key, label, c, delta in [("flip", "反転", "#007970", .16),
                                     ("stable", "変化なし", "#98b6cd", -.16)]:
            vals = [report["secondary"][key+"_"+a]["mean"] for a in ("full", "hold", "common")]
            bars = ax.barh(pos+delta, vals, height=.27, label=label, color=c)
            ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=10)
        ax.set_yticks(pos, ["全更新", "停止", "共通更新"])
        ax.set_xlim(0, ax.get_xlim()[1]*1.16)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, frameon=False)
        bx.set_title("反転後の全更新の利益　両側97.5%区間", pad=16)
        bx.axvline(0, color="#708090", ls="--", lw=1)
        bounds = [0]
        for i, key in enumerate(("flip_minus_hold", "flip_minus_common")):
            item = report["primary"][key]
            lo, hi = item["ci"]
            bounds.extend((lo, hi))
            m = item["mean"]
            bx.plot([lo, hi], [1-i]*2, color="#155d88", lw=3, solid_capstyle="round")
            bx.scatter([m], [1-i], s=74, color="#155d88", zorder=3)
            bx.text(.5, 1.24-i, f"{m:+.3f}   [{lo:+.3f}, {hi:+.3f}]", ha="center",
                    transform=bx.get_yaxis_transform(), bbox=dict(facecolor="white", edgecolor="none"))
        span = max(.1, np.ptp(bounds))
        bx.set(xlim=(min(bounds)-.15*span, max(bounds)+.15*span), ylim=(-.48, 1.66))
        bx.set_yticks([1, 0], ["対 停止", "対 共通更新"])
        bx.set_xlabel("総摂取量の差（栄養のある餌1個で3）", labelpad=9)
        fig.text(.5, .032, "全条件で14手まで同じ経験を共有。死亡した個体を含め、AとBの両方向を等しく集計。", ha="center")
        fig.savefig(path)
        plt.close(fig)
