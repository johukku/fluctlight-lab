"""Experiment 17. Graph archived rates and paired intervals, in percentage points."""
import os

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

from fluctlight.adaptation_stats import UNIT
from fluctlight.rule_plot import INK, TEAL, BLUE, GOLD, GRAY


def plot(report, path):
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    a = report["study"]=="a"
    stage = "確認" if report["stage"]=="confirm" else "開発"
    n = report["n"]
    title = "17A　有利な餌が変わると、通う場所も変わるか" if a else "17B　学習進捗の効果は、採点の順番でも変わるか"
    with plt.rc_context({"font.family":family,"font.weight":"bold","text.color":INK,
                         "axes.titleweight":"bold","axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.edgecolor":GRAY,
                         "xtick.color":INK,"ytick.color":INK}):
        fig,(left,right) = plt.subplots(1,2,figsize=(14,5.9),dpi=132)
        fig.subplots_adjust(left=.07, right=.965, top=.77, bottom=.24, wspace=.45)
        fig.suptitle(f"実験{title}　｜　{stage} {n:,}組",fontsize=16,y=.94)
        left.set_title("反転した世界での選択率" if a else "新規則の世界で K を選んだ割合",pad=14)
        left.axvspan(1.5,3.25,color="#eff6f8",lw=0)
        left.axvline(1.5,c=GRAY,ls="--",lw=1.2)
        left.grid(axis="y",alpha=.25)
        curves = ([("flip","K","K・継続",TEAL),("flip","U","U・継続",BLUE),
                   ("stop","K","K・更新停止",GOLD)] if a else
                  [("rule_save_on","K","保存先行",TEAL),("rule_train_on","K","訓練先行",BLUE),
                   ("rule_save_off","K","後半の進捗なし",GOLD)])
        for name,tag,label,color in reversed(curves):
            counts = report["cells"][name]["blocks"][tag]
            values = np.array(counts)*100/(64*n)
            left.plot(range(4),values,"o-",lw=2.55,ms=7,c=color,label=label)
        left.set_xticks(range(4),["1–64","65–128","129–192","193–256"])
        left.set_xlim(-.18,3.25)
        left.margins(y=.17)
        left.yaxis.set_major_formatter("{x:g}%")
        left.tick_params(axis="y",length=0)
        left.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3,fontsize=10)
        right.set_title("組ごとの平均差（pt）と各98.33%区間",pad=14)
        right.axvline(0,c=GRAY,ls="--",lw=1)
        labels = (["前半の誘導","更新の効果","終盤の K − U"] if a else
                  ["保存先行の効果","訓練先行の効果","効果の差"])
        limits = [0.]
        if not a:
            limits.extend([-UNIT,UNIT])
            right.axvline(UNIT,c=GOLD,lw=1,ls=":")
            right.axvline(-UNIT,c=GOLD,lw=1,ls=":")
        for y,v,color in zip([2,1,0],report["primary"].values(),[TEAL,BLUE,GOLD],strict=True):
            lo,hi = v["ci"]
            limits.extend([lo,hi])
            right.plot([lo,hi],[y,y],lw=4,c=color,solid_capstyle="round")
            right.scatter(v["mean"],y,s=65,c=color,zorder=3)
            right.text(.5,y+.25,f"{v['mean']:+.3f}  ［{lo:+.3f}, {hi:+.3f}］",ha="center",
                       color=color,transform=right.get_yaxis_transform(),
                       bbox=dict(facecolor="white",edgecolor="none",pad=.8))
        pad = max(.08,np.ptp(limits)*.11)
        right.set_xlim(min(limits)-pad,max(limits)+pad)
        right.set_ylim(-.44,2.68)
        right.set_yticks([2,1,0],labels)
        right.tick_params(axis="y",length=0)
        right.set_xlabel("誘導は等量対照との差、更新は後半 K の継続 − 停止" if a else
                         "後半の進捗あり − なし。点線は平均1訪問の幅",color=INK,labelpad=13)
        note = ("129室目から U と K の餌の量が逆転。全条件で学習進捗の重みは0。" if a else
                "129室目から K に規則が出現。効果の差は、保存先行の効果から訓練先行の効果を引いた値。")
        fig.text(.5,.042,note,ha="center",fontsize=10)
        fig.savefig(path,facecolor="white")
        plt.close(fig)
