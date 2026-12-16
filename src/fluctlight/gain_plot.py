"""Comparison figures for experiment 11 (gain-conditioned learning vs fixed reflex)."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

from fluctlight.gain import GAIN_LABELS, PRACTICAL_BOUND


def _rc_style() -> dict:
    style = {"text.color": "#0F172A", "axes.unicode_minus": False}
    font = os.environ.get("LAB_JP_FONT", "/mnt/c/Windows/Fonts/YuGothB.ttc")
    if os.path.exists(font):
        font_manager.fontManager.addfont(font)
        style["font.family"] = font_manager.FontProperties(fname=font).get_name()
    return style


def plot_gain_comparison(
    comparisons: dict,
    stage: str,
    n_maps: int,
    path: Path | str,
) -> None:
    """Plot win/tie/loss counts and 98.75% simultaneous intervals across all 4 gains."""
    by_gain = comparisons["by_gain"]
    labels = [f"{g}倍  L({g}) − F({g})" for g in GAIN_LABELS]
    contrast = comparisons["delta_4_minus_1"]

    with plt.rc_context(_rc_style()):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 5.0), dpi=150)
        fig.subplots_adjust(left=0.17, right=0.96, top=0.77, bottom=0.19, wspace=0.18)
        fig.suptitle(
            f"実験11 初期反射倍率ごとの生涯学習差 L(g) − F(g) ({stage})　｜　{n_maps:,}地図",
            y=0.96,
            fontsize=13.5,
        )
        left.set_title("負・同点・正（地図数）", pad=11, fontsize=11)
        right.set_title("平均差と両側98.75%区間（4比較同時約95%）", pad=11, fontsize=11)
        left.set_yticks(range(len(GAIN_LABELS)), labels)
        left.set_xlim(0, n_maps)
        left.set_xticks([])
        right.set_yticks([])
        right.axvline(0.0, color="#64748B", ls="--", lw=1.1)
        right.axvline(-PRACTICAL_BOUND, color="#94A3B8", ls=":", lw=1.0)
        right.axvline(PRACTICAL_BOUND, color="#94A3B8", ls=":", lw=1.0)
        right.set_xlabel("総摂取量の差（餌1個 = 3、点線は ±3 境界）")

        lo_vals, hi_vals = [-PRACTICAL_BOUND, 0.0], [PRACTICAL_BOUND, 0.0]
        for i, key in enumerate(GAIN_LABELS):
            row = by_gain[key]
            offset = 0
            for field, color in (("negative", "#B24A28"), ("tied", "#E2E8F0"), ("positive", "#006A92")):
                count = int(row[field])
                left.barh(i, count, left=offset, height=0.52, color=color, edgecolor="white")
                if count and count >= n_maps * 0.05:
                    left.text(
                        offset + count / 2.0,
                        i,
                        str(count),
                        ha="center",
                        va="center",
                        color="#0F172A" if field == "tied" else "white",
                        fontsize=9.5,
                    )
                offset += count

            mean = float(row["mean"])
            lo, hi = float(row["ci"][0]), float(row["ci"][1])
            lo_vals.append(lo)
            hi_vals.append(hi)
            right.plot([lo, hi], [i, i], lw=3.0, color="#006A92", solid_capstyle="round")
            right.scatter(mean, i, s=55, color="#006A92", zorder=3)
            right.text(
                0.5,
                i - 0.23,
                f"{mean:+.2f}  [{lo:+.2f}, {hi:+.2f}]",
                transform=right.get_yaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=9.5,
            )

        span = max(max(hi_vals) - min(lo_vals), 1.0)
        right.set_xlim(min(lo_vals) - 0.14 * span, max(hi_vals) + 0.14 * span)
        for ax in (left, right):
            ax.set_ylim(len(GAIN_LABELS) - 0.42, -0.62)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)

        c_lo, c_hi = contrast["conservative_interval"]
        fig.text(
            0.5,
            0.04,
            f"強弱差 Δ(4) − Δ(1) = {contrast['point_estimate']:+.2f}　保守的範囲 [{c_lo:+.2f}, {c_hi:+.2f}]（判定: {contrast['verdict']}）",
            ha="center",
            fontsize=10,
            color="#334155",
        )
        fig.savefig(path, facecolor="white")
        plt.close(fig)


def plot_gain_mechanics(
    conditions: dict,
    stage: str,
    n_maps: int,
    path: Path | str,
) -> None:
    """Plot F vs L mean intake, cumulative curves, and move-food logit / w3 shifts."""
    x = np.arange(len(GAIN_LABELS))
    width = 0.34
    palette = ("#64748B", "#006A92", "#D97706", "#B24A28")

    with plt.rc_context(_rc_style()):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=150)
        fig.suptitle(
            f"実験11 条件別総摂取量・累積推移・係数変化 ({stage})　｜　{n_maps:,}地図",
            y=0.98,
            fontsize=13,
        )

        f_m = [conditions[f"F_{g}"]["mean"] for g in GAIN_LABELS]
        f_s = [conditions[f"F_{g}"]["sd"] for g in GAIN_LABELS]
        l_m = [conditions[f"L_{g}"]["mean"] for g in GAIN_LABELS]
        l_s = [conditions[f"L_{g}"]["sd"] for g in GAIN_LABELS]
        ax1.bar(x - width / 2, f_m, width, yerr=f_s, capsize=3, color="#94A3B8", label="固定 F(g)")
        ax1.bar(x + width / 2, l_m, width, yerr=l_s, capsize=3, color="#006A92", label="更新 L(g)")
        ax1.set_xticks(x, [f"{g}倍" for g in GAIN_LABELS])
        ax1.set_ylabel("総摂取量（平均±SD）")
        ax1.set_title("倍率別の平均総摂取量")
        max_bar = max((m + s for m, s in zip(f_m + l_m, f_s + l_s, strict=True)), default=1.0)
        ax1.set_ylim(0.0, max(max_bar * 1.18, 1.0))
        ax1.legend(frameon=False, fontsize=9, loc="upper left")

        for g, color in zip(GAIN_LABELS, palette, strict=True):
            f_curve = np.asarray(conditions[f"F_{g}"]["cumulative_mean"], dtype=np.float64)
            l_curve = np.asarray(conditions[f"L_{g}"]["cumulative_mean"], dtype=np.float64)
            steps = np.arange(1, f_curve.size + 1)
            ax2.plot(steps, f_curve, color=color, ls="--", lw=1.4, alpha=0.8)
            ax2.plot(steps, l_curve, color=color, ls="-", lw=1.8, label=f"{g}倍 (実線L/破線F)")
        for cp in (14, 32, 64, 96):
            if cp <= len(conditions["F_1"]["cumulative_mean"]):
                ax2.axvline(cp, color="#E2E8F0", lw=0.8, zorder=0)
        ax2.set_xlabel("手数")
        ax2.set_ylabel("累積平均摂取量")
        ax2.set_title("累積摂取量の推移")
        ax2.legend(frameon=False, fontsize=8, loc="upper left")

        dm14 = [conditions[f"L_{g}"]["step14"]["move_food_logit_delta"]["mean"] for g in GAIN_LABELS]
        dm_end = [conditions[f"L_{g}"]["last_valid"]["move_food_logit_delta"]["mean"] for g in GAIN_LABELS]
        w3_end = [conditions[f"L_{g}"]["last_valid"]["w3"]["mean"] for g in GAIN_LABELS]
        w_bar = 0.25
        ax3.bar(x - w_bar, dm14, w_bar, color="#38BDF8", label="Δ移動餌ロジット(14手)")
        ax3.bar(x, dm_end, w_bar, color="#006A92", label="Δ移動餌ロジット(最後有効手)")
        ax3.bar(x + w_bar, w3_end, w_bar, color="#B24A28", label="摂食切片 w3(最後有効手)")
        ax3.axhline(0.0, color="#64748B", ls="--", lw=1.0)
        ax3.set_xticks(x, [f"{g}倍" for g in GAIN_LABELS])
        ax3.set_ylabel("初期値からの変化（平均）")
        ax3.set_title("更新条件の固定観測ロジット変化")
        ax3.legend(frameon=False, fontsize=8, loc="best")

        for ax in (ax1, ax2, ax3):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
        fig.savefig(path, facecolor="white")
        plt.close(fig)
