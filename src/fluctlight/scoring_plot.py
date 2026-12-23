"""Experiment 18. Graph archived rates and paired intervals, in percentage points."""
import os

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

from fluctlight.scoring_stats import UNIT
from fluctlight.rule_plot import INK, TEAL, BLUE, GOLD, GRAY


def plot(report, path):
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    stage = "確認" if report["stage"]=="confirm" else "開発"
    n = report["n"]
    title = "18　初回の見本と採点日程、どちらが行き先を変えたか"
    with plt.rc_context({"font.family":family,"font.weight":"bold","text.color":INK,
                         "axes.titleweight":"bold","axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.edgecolor":GRAY,
                         "xtick.color":INK,"ytick.color":INK}):
        fig,(left,right) = plt.subplots(1,2,figsize=(14,6.5),dpi=132)
        fig.subplots_adjust(left=.07, right=.965, top=.78, bottom=.24, wspace=.48)
        fig.suptitle(f"実験{title}　｜　{stage} {n:,}組",fontsize=16,y=.94)
        left.set_title("新規則のある K への訪問率",pad=12)
        left.axvspan(1.5,3.18,color="#eff6f8",lw=0)
        left.axvline(1.5,c=GRAY,ls="--",lw=1.2)
        left.grid(axis="y",alpha=.25)
        curves = [("save_on","P　新見本",TEAL),("old_on","Q　旧見本",GOLD),
                  ("train_on","R　訓練先行",BLUE),("save_off","後半の報酬なし",GRAY)]
        for mode,label,color in curves:
            counts = report["cells"]["rule_"+mode]["blocks"]["K"]
            values = np.array(counts)*100/(64*n)
            left.plot(range(4),values,"o-",lw=2.55,ms=7,c=color,label=label)
        left.set_xticks(range(4),["1–64","65–128","129–192","193–256"])
        left.set_xlim(-.12,3.18)
        left.margins(y=.14)
        left.yaxis.set_major_formatter("{x:g}%")
        left.tick_params(axis="y",length=0)
        left.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.11),ncol=2,fontsize=10)
        right.set_title("後半128室の平均差（pt）と各98.75%区間",pad=12)
        right.axvline(0,c=GRAY,ls="--",lw=1)
        for tick in (-UNIT, UNIT):
            right.axvline(tick,c=GRAY,ls=":",lw=1)
        labels = ["見本　P − Q","日程　Q − R","見本差 − 日程差","全体　P − R"]
        limits = [-UNIT,UNIT]
        for y,key,color in zip([3,2,1,0],"ABDG",[TEAL,BLUE,GOLD,INK],strict=True):
            v = report["primary"][key]
            lo,hi = v["ci"]
            limits.extend([lo,hi])
            right.plot([lo,hi],[y,y],lw=4,c=color,solid_capstyle="round")
            right.scatter(v["mean"],y,s=63,c=color,zorder=3)
            right.text(.5,y+.26,f"{v['mean']:+.3f}  ［{lo:+.3f}, {hi:+.3f}］",ha="center",
                       color=color,transform=right.get_yaxis_transform(),
                       bbox=dict(facecolor="white",edgecolor="none",pad=.8))
        pad = max(.08,np.ptp(limits)*.10)
        right.set_xlim(min(limits)-pad,max(limits)+pad)
        right.set_ylim(-.38,3.68)
        right.set_yticks([3,2,1,0],labels)
        right.tick_params(axis="y",length=0)
        right.set_xlabel("破線は差ゼロ、点線は平均1訪問分の幅", color=INK, labelpad=15)
        fig.text(.5,.038,"P と Q は後半2回目の K で初めて訓練。Q と R は初回の訓練を古い見本で採点。餌は全て同量。",
                 ha="center",fontsize=10)
        fig.savefig(path,facecolor="white")
        plt.close(fig)
