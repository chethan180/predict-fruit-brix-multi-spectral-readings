import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#257de0"
GREY = "#8c8c8c"


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7)


def plot_distance_vs_gap(groups, path):
    # groups: list of (title, labels, data, r); data = [2 sides of one fruit, then each Brix-gap bin]
    fig, ax = plt.subplots(1, len(groups), figsize=(12, 3.6), sharey=True)
    for k in range(len(groups)):
        title, labels, data, r = groups[k]
        bp = ax[k].boxplot(data, tick_labels=["same fruit\nother side"] + labels, showfliers=False, widths=0.6,
                           patch_artist=True, medianprops={"color": "#191919", "lw": 1.5})
        colors = [GREY] + [BLUE] * (len(data) - 1)
        for i in range(len(data)):
            bp["boxes"][i].set_facecolor(colors[i])
            bp["boxes"][i].set_alpha(0.35)
            bp["boxes"][i].set_edgecolor(colors[i])
        ax[k].set_title("%s (r = %.2f)" % (title, r), fontsize=9)
        ax[k].set_xlabel("Brix difference between the two fruits", fontsize=7.5)
        ax[k].tick_params(axis="x", labelsize=6.5)
        style(ax[k])
    ax[0].set_ylabel("difference between spectra (mAbs)", fontsize=8)
    fig.suptitle("If the spectrum knew the Brix, the boxes would rise from left to right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_shap_vs_chance(figdata, bands, path):
    # figdata: name -> (real mean |SHAP| per band, chance 95%, chance median, CV R2)
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    axes = axes.ravel()
    names = list(figdata)
    xs = np.arange(len(bands))
    for i in range(len(names)):
        real, q95, med, r2 = figdata[names[i]]
        ax = axes[i]
        ax.fill_between(xs, 0, q95, step="mid", color="#D0D4DA", label="chance (95% of 30 shuffles)")
        ax.plot(xs, med, color="#8A9099", lw=1, ls="--", label="chance (median)")
        ax.bar(xs, real, width=0.6, color="#1F4E79", label="real Brix")
        ax.set_title("%s   (CV R² of this model %.2f)" % (names[i], r2), fontsize=10)
        ax.set_xticks(xs)
        ax.set_xticklabels(bands, rotation=60, fontsize=7)
        ax.set_ylabel("mean |SHAP| (°Brix)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#EEEEEE")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("SHAP importance of each wavelength inside one variety on one device: real Brix vs shuffled Brix",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
