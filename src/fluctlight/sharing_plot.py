"""Figures for experiment 10 (paired evaluation differences and 14-step weights/probes)."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


def _rc_style() -> dict:
    style = {"text.color": "#0F172A", "axes.unicode_minus": False}
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    if os.path.exists(font):
        font_manager.fontManager.addfont(font)
        style["font.family"] = font_manager.FontProperties(fname=font).get_name()
    return style


def plot_sharing(stats: dict, stage: str, n_pairs: int, path: Path | str) -> None:
    """Plot win/tie/loss counts and 97.5% bootstrap intervals for D-S and D-H."""
    keys = ("D-S", "D-H")
    labels = ("分離 D − 共有 S", "分離 D − 半減共有 H")
    with plt.rc_context(_rc_style()):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=150)
        fig.subplots_adjust(left=0.17, right=0.96, top=0.72, bottom=0.21, wspace=0.18)
        fig.suptitle(
            f"実験10 評価複製の総摂取量比較 ({stage})　｜　{n_pairs:,}組",
            y=0.96,
            fontsize=14,
        )
        left.set_title("負・同点・正（組）", pad=11, fontsize=11)
        right.set_title("平均差と両側97.5%区間", pad=11, fontsize=11)
        left.set_yticks([0, 1], labels)
        left.set_xlim(0, n_pairs)
        left.set_xticks([])
        right.set_yticks([])
        right.axvline(0.0, color="#64748B", ls="--", lw=1)
        right.set_xlabel("総摂取量の差（餌1個は3）")

        lo_vals, hi_vals = [0.0], [0.0]
        for i, key in enumerate(keys):
            row = stats[key]
            offset = 0
            for field, color in (("negative", "#B24A28"), ("tied", "#E2E8F0"), ("positive", "#006A92")):
                count = int(row[field])
                left.barh(i, count, left=offset, height=0.49, color=color, edgecolor="white")
                if count:
                    left.text(
                        offset + count / 2.0,
                        i,
                        str(count),
                        ha="center",
                        va="center",
                        color="#0F172A" if field == "tied" else "white",
                        fontsize=10,
                    )
                offset += count

            mean = float(row["mean"])
            lo, hi = float(row["ci"][0]), float(row["ci"][1])
            lo_vals.append(lo)
            hi_vals.append(hi)
            right.plot([lo, hi], [i, i], lw=3, color="#006A92", solid_capstyle="round")
            right.scatter(mean, i, s=60, color="#006A92", zorder=3)
            right.text(
                0.5,
                i - 0.19,
                f"{mean:+.2f}  [{lo:+.2f}, {hi:+.2f}]",
                transform=right.get_yaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=10,
            )

        span = max(max(hi_vals) - min(lo_vals), 0.5)
        right.set_xlim(min(lo_vals) - 0.15 * span, max(hi_vals) + 0.15 * span)
        for ax in (left, right):
            ax.set_ylim(1.54, -0.59)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)
        fig.savefig(path, facecolor="white")
        plt.close(fig)


def plot_secondary(arms_summary: dict, stage: str, n_pairs: int, path: Path | str) -> None:
    """Plot 14-step wA/wB weights and fixed-probe probabilities across S, H, D."""
    arms = ("S", "H", "D")
    x = np.arange(len(arms))
    width = 0.34
    with plt.rc_context(_rc_style()):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 4.0), dpi=150)
        fig.suptitle(
            f"実験10 14手後の接近係数と固定プローブ ({stage})　｜　{n_pairs:,}組",
            y=0.98,
            fontsize=13,
        )

        wa_m = [arms_summary[a]["w14"]["wA"]["mean"] for a in arms]
        wa_s = [arms_summary[a]["w14"]["wA"]["sd"] for a in arms]
        wb_m = [arms_summary[a]["w14"]["wB"]["mean"] for a in arms]
        wb_s = [arms_summary[a]["w14"]["wB"]["sd"] for a in arms]
        ax1.bar(x - width / 2, wa_m, width, yerr=wa_s, capsize=3, color="#006A92", label="wA (空)")
        ax1.bar(x + width / 2, wb_m, width, yerr=wb_s, capsize=3, color="#B24A28", label="wB (餌上)")
        ax1.axhline(1.5, color="#64748B", ls="--", lw=1)
        ax1.set_xticks(x, arms)
        ax1.set_ylabel("係数値（平均±SD）")
        ax1.set_title("14手後の接近係数")
        ax1.set_ylim(0, max(max(wa_m + np.asarray(wa_s)), max(wb_m + np.asarray(wb_s))) * 1.22)
        ax1.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")

        ea_m = [arms_summary[a]["probes"]["empty_approach"]["mean"] for a in arms]
        ee_m = [arms_summary[a]["probes"]["empty_eat"]["mean"] for a in arms]
        ax2.bar(x - width / 2, ea_m, width, color="#006A92", label="接近 P(RIGHT)")
        ax2.bar(x + width / 2, ee_m, width, color="#D97706", label="摂食 P(EAT)")
        ax2.set_xticks(x, arms)
        ax2.set_ylim(0.0, 1.0)
        ax2.set_ylabel("選択確率（平均）")
        ax2.set_title("右隣だけに餌")
        ax2.legend(frameon=False, fontsize=9)

        oa_m = [arms_summary[a]["probes"]["occupied_approach"]["mean"] for a in arms]
        oe_m = [arms_summary[a]["probes"]["occupied_eat"]["mean"] for a in arms]
        ax3.bar(x - width / 2, oa_m, width, color="#006A92", label="接近 P(RIGHT)")
        ax3.bar(x + width / 2, oe_m, width, color="#D97706", label="摂食 P(EAT)")
        ax3.set_xticks(x, arms)
        ax3.set_ylim(0.0, 1.0)
        ax3.set_title("右隣と足元に餌")
        ax3.legend(frameon=False, fontsize=9)

        for ax in (ax1, ax2, ax3):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
        fig.savefig(path, facecolor="white")
        plt.close(fig)
