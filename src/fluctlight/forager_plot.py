import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_pairs(diffs, path):
    d = np.asarray(diffs, dtype=float).ravel()
    n = int(d.size)
    n_loss = int(np.sum(d < 0))
    n_tie = int(np.sum(d == 0))
    n_win = int(np.sum(d > 0))
    nz = d[d != 0]
    mean_all = float(d.mean()) if n > 0 else 0.0
    c_neg, c_tie, c_pos = "#d95f02", "#888888", "#1b9e77"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.4, 4.0), dpi=150, facecolor="white",
        gridspec_kw={"width_ratios": [1.0, 1.55]},
    )
    fig.suptitle("Empty-cell readout (cut minus normal)", fontsize=12, fontweight="bold", y=0.98)

    labels = ["Loss (<0)", "Tie (=0)", "Win (>0)"]
    counts = [n_loss, n_tie, n_win]
    y_pos = np.arange(3)
    ax1.barh(y_pos, counts, color=[c_neg, c_tie, c_pos], height=0.58)
    ax1.set_yticks(y_pos, labels)
    ax1.set_xlim(0, max(max(counts), 1) * 1.50)
    for y, c in zip(y_pos, counts):
        pct = 100.0 * c / n if n > 0 else 0.0
        ax1.text(c + max(max(counts), 1) * 0.02, y, f"{c} ({pct:.1f}%)", va="center", ha="left", fontsize=9)
    ax1.set_xlabel("Map count")
    ax1.set_title(f"All maps (n={n}, mean={mean_all:+.2f})", fontsize=10)
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
    if nz.size == 0:
        ax2.set_xlim(-3.0, 3.0)
        ax2.set_ylim(0.0, 1.0)
        ax2.text(0.0, 0.5, "All ties (0 non-zero maps)", ha="center", va="center", color=c_tie, fontsize=10)
        ax2.set_title("Non-zero differences (n=0)", fontsize=10)
    else:
        vals, freqs = np.unique(nz, return_counts=True)
        colors = [c_neg if v < 0 else c_pos for v in vals]
        ax2.bar(vals, freqs, width=2.2, color=colors, edgecolor="white", linewidth=0.5, zorder=2)
        lim = float(max(abs(vals.min()), abs(vals.max()))) + 3.0
        ax2.set_xlim(-lim, lim)
        ax2.set_ylim(0.0, float(freqs.max()) * 1.18)
        ax2.set_title(f"Non-zero differences (n={nz.size}, mean={float(nz.mean()):+.2f})", fontsize=10)
    ax2.set_xlabel("Total intake difference (cut minus normal)")
    ax2.set_ylabel("Map count")
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_confirmation(stats, summary, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")
    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle=":", alpha=0.5, color="#999999")
        ax.set_axisbelow(True)
    conds = [("A", "A: Initial reflex", "#6c757d"), ("B", "B: Tuned reflex", "#4c78a8"), ("C", "C: Own feedback", "#d62728"), ("D", "D: Other feedback", "#f58518")]
    y1 = np.arange(len(conds))
    means1 = [stats[k]["mean"] for k, _, _ in conds]
    sds1 = [stats[k]["sd"] for k, _, _ in conds]
    ax1.barh(y1, means1, xerr=sds1, height=0.55, color=[c for _, _, c in conds], alpha=0.88, capsize=3, error_kw={"elinewidth": 1.1, "ecolor": "#333333"})
    ax1.set_yticks(y1)
    ax1.set_yticklabels([lbl for _, lbl, _ in conds], fontsize=9.5)
    ax1.invert_yaxis()
    xmax1 = max(m + s for m, s in zip(means1, sds1))
    pad1 = max(xmax1 * 0.45, 1.0)
    ax1.set_xlim(0, xmax1 + pad1)
    for i, (m, s) in enumerate(zip(means1, sds1)):
        ax1.text(m + s + pad1 * 0.06, i, f"{m:.2f} ± {s:.2f}", va="center", ha="left", fontsize=8.5, color="#222222")
    ax1.set_xlabel("Mean cumulative intake ± SD (intake units)", fontsize=9.5)
    ax1.set_title("Condition means (n = 1024 maps)", fontsize=10.5, fontweight="bold")
    diffs = ["C-A", "C-B", "C-D", "B-A", "D-A"]
    y2 = np.arange(len(diffs))
    d_means = [summary[k]["mean"] for k in diffs]
    los = [(summary[k]["ci_family"] or summary[k]["ci95"])[0] for k in diffs]
    his = [(summary[k]["ci_family"] or summary[k]["ci95"])[1] for k in diffs]
    colors2 = ["#d62728" if k == "C-A" else "#3b5b92" for k in diffs]
    ax2.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0, label="0 (no difference)")
    ax2.axvline(3.0, color="#2ca02c", linestyle="-.", linewidth=1.0, label="+3 reference")
    for i, (k, m, lo, hi, col) in enumerate(zip(diffs, d_means, los, his, colors2)):
        ax2.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col, elinewidth=2.2 if k == "C-A" else 1.5, capsize=4, markersize=6.5 if k == "C-A" else 5.5, zorder=3)
    xmin2 = min([0.0, 3.0] + los)
    xmax2 = max([0.0, 3.0] + his)
    span2 = max(xmax2 - xmin2, 1.0)
    ax2.set_xlim(xmin2 - span2 * 0.08, xmax2 + span2 * 0.70)
    for i, (k, m, lo, hi, col) in enumerate(zip(diffs, d_means, los, his, colors2)):
        ax2.text(hi + span2 * 0.03, i, f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", ha="left", fontsize=8.3, color=col, fontweight="bold" if k == "C-A" else "normal")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"{k} (primary)" if k == "C-A" else k for k in diffs], fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Paired difference in cumulative intake (intake units)", fontsize=9.5)
    ax2.set_title("Paired differences with bootstrap intervals", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle("Cumulative intake on 1,024 maps  |  95% primary interval, 98.75% secondary intervals", fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(path, dpi=145, facecolor="white")
    plt.close(fig)
