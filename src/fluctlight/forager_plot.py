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
