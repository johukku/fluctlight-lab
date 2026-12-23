"""Experiment 15 summaries, rendered from the archived report."""
import os
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

INK, TEAL, BLUE, GRAY = "#162d43", "#00796d", "#396195", "#a5b8cc"


def plot(report,path):
    font = os.environ.get("LAB_JP_FONT","/mnt/c/Windows/Fonts/YuGothB.ttc")
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    a = report["study"]=="a"
    stage = {"pilot":"開発","confirm":"確認","explore":"探索"}[report["stage"]]
    n = report["n"]
    title = "15A　空腹だと観察を控えるか" if a else "15B　予測の改善で探索先は変わるか"
    with plt.rc_context({"font.family":family,"font.weight":"bold","text.color":INK,
                         "axes.titleweight":"bold","axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.edgecolor":GRAY,
                         "xtick.color":INK,"ytick.color":INK}):
        fig,(left,right) = plt.subplots(1,2,figsize=(12.5,5.2),dpi=145)
        fig.subplots_adjust(left=.115,right=.96,top=.74,bottom=.24,wspace=.42)
        fig.suptitle(f"実験{title}　｜　{stage} {n:,}組",fontsize=16,y=.94)
        left.set_title(("身体入力あり − なし" if a else "進捗あり − なし（餌は等量）")+"　各97.5%区間",pad=17)
        left.axvline(0,c=GRAY,ls="--",lw=1)
        limits = [0.]
        for y, v in zip((1,0),report["primary"].values(),strict=True):
            color = TEAL if y else BLUE
            lo,hi = v["ci"]
            limits.extend((lo,hi))
            left.plot([lo,hi],[y,y],lw=3,c=color,solid_capstyle="round")
            left.scatter(v["mean"],y,s=64,c=color,zorder=3)
            left.text(.5,y+.23,f"{v['mean']:+.2f}   [{lo:+.2f}, {hi:+.2f}]",
                      ha="center",color=color,transform=left.get_yaxis_transform(),
                      bbox=dict(facecolor="white",edgecolor="none"))
        pad = max(np.ptp(limits)*.15,.05)
        left.set(ylim=(-.48,1.6),xlim=(min(limits)-pad,max(limits)+pad))
        left.set_yticks([1,0],["身体感度","生存率"] if a else ["未知 − 雑音","未知 − 既知"])
        left.set_xlabel("差（百分率ポイント）",labelpad=10)
        right.set_title("予告ありで32室を通過した個体" if a else "選択した領域の割合（餌は等量）",pad=17)
        cells = report["cells"]
        if a:
            vals = [cells[k+"_signal"]["survived"] for k in ("hunger","off","constant","fixed","direct")]
            bars = right.barh(range(5),vals,color=[TEAL,BLUE,GRAY,GRAY,GRAY],height=.63)
            right.set_yticks(range(5),["身体入力","入力なし","定数入力","初期固定","直行のみ"])
            right.bar_label(bars,padding=5)
            right.set_xlim(0,n*1.13)
            right.set_xlabel("生存数（各条件 "+f"{n:,}体）",labelpad=10)
            foot = "身体感度は、4室後に同じ重みで身体9と身体1を比べた観察確率の差。"
        else:
            start = np.zeros(4)
            for name,label,c in zip("KUN",["既知","学べる未知","雑音"],[GRAY,TEAL,BLUE],strict=True):
                vals = np.array([cells[k+"_equal"][name]["count"]["mean"] for k in
                                 ("progress","off","error","fixed")])*100/64
                right.barh(range(4),vals,left=start,color=c,label=label,height=.65)
                for i,v in enumerate(vals):
                    if v > 7:
                        right.text(start[i]+v/2,i,f"{v:.1f}",color=INK if name=="K" else "white",
                                   ha="center",va="center",fontsize=10)
                start += vals
            right.set_xlim(0,100)
            right.set_yticks(range(4),["進捗あり","進捗なし","誤差報酬","初期固定"])
            right.legend(ncol=3,bbox_to_anchor=(.5,-.09),loc="upper center",frameon=False,fontsize=10)
            foot = "左は64室の選択率の差を、進捗を使う場合と使わない場合で比較。予測器は全条件で更新。"
        right.invert_yaxis()
        for ax in (left,right):
            ax.tick_params(axis="y",length=0)
        fig.text(.5,.046,foot,ha="center",fontsize=11)
        fig.savefig(path)
        plt.close(fig)
