"""Comparison figure for experiment 16, rendered from the report."""
import os
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

INK, TEAL, BLUE, GOLD, GRAY = "#152e42", "#017c73", "#3866a2", "#b75623", "#93aabd"


def plot(report, path):
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    stage = "確認" if report["stage"] == "confirm" else "開発"
    n = report["n"]
    with plt.rc_context({"font.family": family, "font.weight": "bold", "text.color": INK,
                         "axes.titleweight": "bold", "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": GRAY,
                         "xtick.color": INK, "ytick.color": INK}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=132)
        fig.subplots_adjust(left=.067, right=.965, top=.74, bottom=.24, wspace=.35)
        fig.suptitle(f"実験16　いつも同じだった場所に規則が現れたら　｜　{stage} {n:,}組",
                     fontsize=16, y=.94)
        left.set_title("評価例を更新する個体が、場所 K を選んだ割合", pad=17)
        left.axvspan(1.5, 3.32, color="#eff6f8", lw=0)
        left.axvline(1.5, c=GRAY, ls="--", lw=1.25)
        left.grid(axis="y", alpha=.25)
        curves = []
        for world, label, color in [("same", "変化なし", BLUE), ("noise", "雑音", GOLD),
                                     ("rule", "新規則", TEAL)]:
            counts = report["cells"]["recent_"+world]["blocks"]["K"]
            values = np.array(counts)*100/(64*n)
            curves.append(values)
            left.plot(range(4), values, "o-", lw=2.4, ms=6.5, c=color, label=label)
        left.set_xticks(range(4), ["1–64", "65–128", "129–192", "193–256"])
        left.set_xlim(-.22, 3.32)
        left.set_ylim(min(29, np.min(curves)-1), max(36, np.max(curves)+1))
        left.yaxis.set_major_formatter("{x:g}%")
        left.tick_params(axis="y", length=0)
        left.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5,-.13), ncol=3)
        right.set_title("新規則で K への訪問が増えたか　各97.5%区間", pad=17)
        right.axvline(0, c=GRAY, ls="--", lw=1.2)
        limits = [0.]
        for y, v, color in zip((1,0), report["primary"].values(), (BLUE,GOLD), strict=True):
            lo, hi = v["ci"]
            limits.extend([lo,hi])
            right.plot([lo,hi],[y,y],lw=4,c=color,solid_capstyle="round")
            right.scatter(v["mean"],y,s=68,c=color,zorder=3)
            right.text(.5,y+.24,f"{v['mean']:+.3f}  ［{lo:+.3f}, {hi:+.3f}］",
                       ha="center",color=color, transform=right.get_yaxis_transform(),
                       bbox=dict(facecolor="white",edgecolor="none"))
        pad = max(.08, np.ptp(limits)*.10)
        right.set_xlim(min(limits)-pad,max(limits)+pad)
        right.set_ylim(-.55,1.65)
        right.set_yticks([1,0],["対 変化なし","対 雑音"])
        right.tick_params(axis="y",length=0)
        right.set_xlabel("後半128室の割合の差から進捗なしの差を引く（pt）",color=INK,labelpad=12)
        fig.text(.5,.045,"129室目から K の模様だけが変化。餌の量、行動の費用、各組の選択乱数は共通。",ha="center",fontsize=10)
        fig.savefig(path, facecolor="white")
        plt.close(fig)
