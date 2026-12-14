import os

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


def plot_transfer(diffs, stats, path):
    """Count signs after averaging within source, then show both interval estimates."""
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    font_manager.fontManager.addfont(font)
    keys = ("W-V", "W-G")
    n, k = diffs["W-V"].shape
    with plt.rc_context({"font.family": font_manager.FontProperties(fname=font).get_name(),
                         "text.color": "#0F172A", "axes.unicode_minus": False}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
        fig.subplots_adjust(left=.15, right=.96, top=.72, bottom=.21, wspace=.18)
        fig.suptitle(f"14手後の重みを別の地図で試す　｜　{n:,}体、各{k}地図", y=.96, fontsize=15)
        left.set_title("経験後の方が少ない・同じ・多い（体）", pad=11, fontsize=11)
        right.set_title("平均摂取量の差と97.5%区間", pad=11, fontsize=11)
        left.set_yticks([0, 1], ["経験後 − 初期", "経験後 − 倍率対照"])
        left.set_xlim(0, n)
        left.set_xticks([])
        right.set_yticks([])
        right.axvline(0, color="#64748B", ls="--", lw=1)
        right.set_xlabel("総摂取量の差（餌1個は3）")
        for i, key in enumerate(keys):
            row = stats[key]
            offset = 0
            for field, color in (("negative", "#B24A28"), ("tied", "#E2E8F0"), ("positive", "#006A92")):
                count = row[field]
                left.barh(i, count, left=offset, height=.49, color=color, edgecolor="white")
                if count:
                    left.text(offset + count/2, i, str(count), ha="center", va="center",
                              color="#0F172A" if field == "tied" else "white", fontsize=10)
                offset += count
            mean = row["mean"]
            lo, hi = row["ci"]
            right.plot([lo, hi], [i, i], lw=3, color="#006A92", solid_capstyle="round")
            right.scatter(mean, i, s=60, color="#006A92", zorder=3)
            right.text(.5, i-.19, f"{mean:+.2f}  [{lo:+.2f}, {hi:+.2f}]",
                       transform=right.get_yaxis_transform(), ha="center", va="bottom")
        for ax in (left, right):
            ax.set_ylim(1.54, -.59)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)
        fig.savefig(path, facecolor="white")
        plt.close(fig)
