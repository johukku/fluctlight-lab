import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt


def plot_probe(means, losses, path):
    grid = np.asarray(means, dtype=float).reshape(2, 2)
    truth = np.array([[1, 0], [0, 1]])
    labels = list(losses.keys())
    values = [float(losses[k]) for k in labels]

    fig, (ax_hm, ax_bar) = plt.subplots(
        1, 2, figsize=(9.5, 4.2), facecolor="white",
        gridspec_kw={"width_ratios": [1.0, 1.35]},
        constrained_layout=True,
    )
    fig.suptitle("Experiment 08 / After 14 steps", fontsize=12, fontweight="bold")

    im = ax_hm.imshow(grid, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
    ax_hm.set_xticks([0, 1], ["R", "L"])
    ax_hm.set_yticks([0, 1], ["R", "L"])
    ax_hm.set_xlabel("Action (Move)")
    ax_hm.set_ylabel("Food Position")
    ax_hm.set_title("Mean Prediction", fontsize=10)
    for i in range(2):
        for j in range(2):
            val = grid[i, j]
            color = "white" if val > 0.55 else "black"
            ax_hm.text(
                j, i, f"{val:.3f}\n(target {truth[i, j]})",
                ha="center", va="center", color=color, fontsize=10, fontweight="bold",
            )
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    y_pos = np.arange(len(labels))
    ax_bar.barh(y_pos, values, color="#4C72B0", edgecolor="none", height=0.65)
    ax_bar.axvline(0.25, color="#333333", linestyle="--", linewidth=1.1, label="Additive floor (0.25)")
    ax_bar.set_yticks(y_pos, labels, fontsize=9)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Mean Squared Error")
    ax_bar.set_title("Probe Loss", fontsize=10)
    xmax = max([0.25] + values) if values else 0.3
    ax_bar.set_xlim(0.0, xmax * 1.22)
    for y, v in zip(y_pos, values):
        ax_bar.text(v + xmax * 0.02, y, f"{v:.3f}", va="center", ha="left", fontsize=8.5)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="upper center", bbox_to_anchor=(.5,-.16), frameon=False, fontsize=8.5)

    fig.savefig(path, format="png", dpi=150, facecolor="white")
    plt.close(fig)
