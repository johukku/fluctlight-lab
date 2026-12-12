"""Render the Phase 0 intake check and one measured pair of trajectories."""

import os
from pathlib import Path

from matplotlib.font_manager import FontProperties

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


INK = "#142F45"
MUTED = "#465F71"
RULE = "#D7E3EB"
BODY = "#176B78"
RESERVE = "#6A5397"
LOW = "#145CAD"
HIGH = "#B34D08"


def plot_trial(trace: list[dict], intake: dict, path: Path) -> None:
    """Plot the isolated feeding test separately from the time series."""
    def series(key):
        return np.asarray([r[key] for r in trace], dtype=float)

    t = series("t")
    alive = series("alive").astype(bool)
    body, reserve = series("body_low"), series("reserve_low")
    other_body, other_reserve = series("body_high"), series("reserve_high")
    db = np.max(np.abs(body - other_body))
    ds = np.max(np.abs(reserve - other_reserve))
    same = db == 0 and ds == 0
    meals = t[series("food_eaten") > 0]

    fig = Figure(figsize=(12, 8), facecolor="white")

    def label(x, y, text, size=11, color=INK, weight="normal", align="left"):
        fig.text(x, y, text, fontsize=size, color=color, weight=weight,
                 ha=align, va="center", family="DejaVu Sans")

    label(.048, .954, "FLUCTLIGHT LAB    /    PHASE 0", 10, BODY, "bold")
    label(.048, .902, "Hunger and energy in paired worlds", 22, weight="bold")

    # Keep one common scale for the two worlds and the injected fault.
    rows = [intake[k] for k in ("low", "high", "fault")]
    bars = fig.add_axes([.518, .596, .433, .18])
    bars.set_axis_off()
    bars.set_ylim(-.5, 2.5)
    bars.set_xlim(0, max(1, max(r["body_after"] + r["reserve_after"] for r in rows)))
    for x, name in ((.048, "Intake test"), (.265, "Drive before"), (.401, "Food used"),
                    (.518, "Energy after feeding")):
        label(x, .807, name, 11, MUTED, "bold")

    for n, (key, r) in enumerate(zip(("low", "high", "fault"), rows)):
        y = .746 - n * .06
        caption = f"Setpoint {r['setpoint']:g}"
        if key == "fault":
            caption += "  ·  fault injected"
        label(.048, y, caption, 11, HIGH if key == "fault" else INK, "bold")
        label(.32, y, f"{r['drive_before']:.3f}", 12, align="center")
        label(.44, y, f"{r['food_used']:g}", 12, align="center")
        b, s = r["body_after"], r["reserve_after"]
        for left, width, name, face, fg in ((0, b, "Body", BODY, "white"),
                                            (b, s, "Reserve", RESERVE, "white")):
            bars.barh(2 - n, width, height=.74, left=left, color=face)
            bars.text(left + width / 2, 2 - n, f"{name} {width:g}", va="center",
                      ha="center", color=fg, weight="bold", fontsize=10)
    label(.048, .559, "Injected fault: the subjective setpoint replaces the physical body capacity.",
          10, MUTED)

    label(.048, .482, "Energy over time", 15, weight="bold")
    label(.546, .482, "Hunger drive while alive", 15, weight="bold")
    ax = fig.add_axes([.082, .151, .373, .24])
    hx = fig.add_axes([.582, .151, .369, .24])
    for panel in (ax, hx):
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, labelsize=10, colors=MUTED, pad=6)
        panel.set_axisbelow(True)
        panel.grid(axis="y", color=RULE)
        panel.set_xlim(t[0] - .4, t[-1] + .4)
        panel.plot(meals, np.ones_like(meals), transform=panel.get_xaxis_transform(),
                   marker="v", ms=6, linestyle="none", color=MUTED, clip_on=False)
        panel.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        panel.set_xlabel("Step", color=MUTED, labelpad=6, fontsize=10)
        if not alive.all():
            death = t[~alive][0]
            panel.axvspan(death, t[-1] + .4, color="#EDF2F5", lw=0)
            panel.axvline(death, lw=1, color=MUTED, ls=":")

    # Combine only fully matching energy histories. Otherwise draw both.
    for y, other, name, color in ((body, other_body, "Body", BODY),
                                   (reserve, other_reserve, "Reserve", RESERVE)):
        ax.plot(t, y, lw=2.5, color=color, label=name if same else name + " (low)")
        if not same:
            ax.plot(t, other, lw=1.5, color=color, ls="--", marker=".", label=name + " (high)")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for key, ls, color in (("low", "-", LOW), ("high", "--", HIGH)):
        d = np.where(alive, series("drive_" + key), np.nan)
        hx.plot(t, d, lw=2.2, ls=ls, color=color, label=f"Setpoint {intake[key]['setpoint']:g}")
    hx.set_ylim(-.04, 1.04)
    hx.set_yticks([0, .25, .5, .75, 1])
    for panel in (ax, hx):
        panel.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.045),
                     fontsize=10, labelcolor=INK, borderaxespad=0, columnspacing=1.5)

    label(.048, .042, "Energy traces coincide in both worlds." if same else
          f"Maximum absolute gap: body {db:.4g}, reserve {ds:.4g}.", 10, MUTED)
    events = []
    if meals.size:
        events.append("Triangles mark feeding")
    if not alive.all():
        events.append(f"First inactive step: {death:g} (dotted line)")
    label(.951, .042, "    /    ".join(events), 10, MUTED, align="right")
    if font := os.environ.get("LAB_JP_FONT"):
        translate = {
            "Hunger and energy in paired worlds": "「満腹」の基準を変えると、身体は変わるか？",
            "Intake test": "摂食テスト", "Drive before": "食べる前の空腹感", "Food used": "餌の消費",
            "Energy after feeding": "食べた後のエネルギー配分",
            "Injected fault: the subjective setpoint replaces the physical body capacity.":
                "故障例だけ、身体の容量を決める値に「満腹」の基準を誤って使った。合計が同じでも配分が変わる。",
            "Energy over time": "身体と蓄えの変化", "Hunger drive while alive": "空腹感の変化（生存中）",
            "Body": "身体", "Reserve": "蓄え", "Step": "時間（ステップ）",
            "Energy traces coincide in both worlds.": "身体と蓄えは、設定点が違っても全時点で一致。",
            "Triangles mark feeding": "▼ 給餌",
        }
        from matplotlib.text import Text
        for artist in fig.findobj(Text):
            text = artist.get_text()
            jp = translate.get(text, text)
            for a, b in [("Setpoint", "設定点"), ("fault injected", "故障例"), ("Body ", "身体 "),
                         ("Reserve ", "蓄え "), ("First inactive step: ", "死亡ステップ "),
                         (" (dotted line)", "（点線）")]:
                jp = jp.replace(a, b)
            if jp != text:
                artist.set_text(jp.replace("  ·  ", "　"))
                artist.set_fontproperties(FontProperties(fname=font, size=artist.get_fontsize()))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
