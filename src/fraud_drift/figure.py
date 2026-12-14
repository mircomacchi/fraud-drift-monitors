"""Draw results/monitors.png from results/alarms.csv."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MONITORS = {
    "domain_auc": ("Domain classifier", "#257de0"),
    "feature_psi": ("Feature PSI", "#f47230"),
    "score_psi": ("Score PSI", "#00b894"),
    "alert_rate": ("Alert rate", "#f2a600"),
}


def main() -> None:
    plt.rcParams.update(
        {"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID}
    )
    table = pd.read_csv("results/alarms.csv")
    table = table[table["scenario"] != "broken_field"]
    mean = table.groupby(["month", "share"]).mean(numeric_only=True)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6), sharex=True, sharey="row")
    for ax, month in zip(axes[0], (6, 7), strict=True):
        recall = mean.loc[month, "recall"] * 100
        ax.plot(recall.index * 100, recall, color=INK, lw=2, marker="o", ms=6)
        for share in (0.0, 1.0):
            ax.annotate(
                f"{recall[share]:.0f}%",
                (share * 100, recall[share]),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
            )
        ax.set_title(f"Month {month}", loc="left", fontweight="bold")
        ax.set_ylim(0, 75)
    for ax, month in zip(axes[1], (6, 7), strict=True):
        for name, (label, color) in MONITORS.items():
            reading = mean.loc[month, f"{name}_vs_limit"] * 100
            ax.plot(reading.index * 100, reading, color=color, lw=2, marker="o", ms=6, label=label)
        ax.axhline(100, color=MUTED, lw=1, ls="--")
        ax.text(100, 103, "alarm limit", color=MUTED, ha="right", va="bottom", fontsize=9)
        ax.set_ylim(0, 120)
        ax.set_xlabel("Frauds that imitate honest customers (%)")
        ax.set_xticks([0, 25, 50, 75, 100])
    axes[0][0].set_ylabel("Frauds caught (%)")
    axes[1][0].set_ylabel("Monitor reading (% of its limit)")
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, labelcolor=MUTED)
    handles, labels = axes[1][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=4, frameon=False)
    fig.suptitle(
        "The model catches fewer frauds, but no label-free monitor raises a new alarm",
        x=0.02,
        ha="left",
        fontweight="bold",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    fig.savefig("results/monitors.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
