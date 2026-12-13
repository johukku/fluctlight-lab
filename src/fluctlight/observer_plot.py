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


def plot_directions(folder, font_path):
    """Post hoc visualization of per-world directional contrasts, no simulation."""
    from matplotlib.font_manager import FontProperties

    font = FontProperties(fname=str(font_path))
    data = np.genfromtxt(folder / "paired.csv", delimiter=",", names=True)
    x = data["RR"] - data["RL"]
    y = data["LL"] - data["LR"]
    both = (x > 0) & (y > 0)
    np.testing.assert_array_equal(both, data["both"])
    counts = [both.sum(), ((x > 0) & (y < 0)).sum(), ((x < 0) & (y > 0)).sum(),
              ((x == 0) & (y == 0)).sum()]
    if sum(counts) != len(x):
        raise ValueError("Additional tie or reversal categories required")
    dark, blue, green, red = "#162d44", "#386997", "#007864", "#ba402d"
    fig = plt.figure(figsize=(10, 5.6), facecolor="white")
    ax = fig.add_axes([.105, .158, .46, .71])
    ax.set(xlim=(-.52, .86), ylim=(-.52, .73), xticks=np.arange(-.4, .81, .2),
           yticks=np.arange(-.4, .61, .2))
    if not (np.all((-.52 < x) & (x < .86)) and np.all((-.52 < y) & (y < .73))):
        raise ValueError("Data outside axis limits")
    ax.fill_between([0, .86], 0, .73, color="#def5eb")
    ax.axvline(0, color="#8194a6", lw=1)
    ax.axhline(0, color="#8194a6", lw=1)
    ax.scatter(x[~both], y[~both], s=22, c=blue, alpha=.56, linewidths=0)
    ax.scatter(x[both], y[both], s=27, c=green, alpha=.88, linewidths=0)
    ax.scatter(x.mean(), y.mean(), s=112, marker="D", c=red, edgecolors="white", zorder=4)
    ax.set_xlabel("右に餌があるときの予測差（右移動 − 左移動）", fontproperties=font, labelpad=8)
    ax.set_ylabel("左に餌があるときの予測差（左移動 − 右移動）", fontproperties=font, labelpad=8)
    ax.tick_params(colors=dark, labelsize=9, length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    def label(x0, y0, text, size, color=dark):
        fig.text(x0, y0, text, fontproperties=font, fontsize=size, color=color)
    label(.07, .925, "餌の位置を入れ替えると、予測も逆転するか", 17)
    label(.617, .83, f"実験08　14手後の{len(x)}体", 12)
    label(.617, .745, "両方で餌のある方向を高く予測", 12, green)
    label(.61, .635, f"{counts[0]} / {len(x)} 体", 29, green)
    for i, name in enumerate(("常に右が高い", "常に左が高い", "両方とも同点")):
        label(.617, .53 - i*.07, name, 11, blue)
        label(.855, .53 - i*.07, f"{counts[i+1]:3d} 体", 11, blue)
    label(.617, .276, "◆ 全体平均", 11, red)
    label(.617, .207, "点はそれぞれ別の地図で育った１体。", 10)
    label(.617, .15, "緑の領域では、両方の予測差が正。", 10)
    fig.savefig(folder / "directions.png", dpi=150)
    plt.close(fig)
