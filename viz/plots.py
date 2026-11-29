import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.config import CH, NM, OUT

COL = {"Red guava": "#c0392b", "White guava": "#7f8c8d", "Thai guava": "#27ae60", "Indian": "#8e44ad",
       "Neelam": "#e67e22", "Totapuri": "#2980b9"}
FIG = OUT + "/figures"


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG + "/" + name, dpi=150)
    plt.close(fig)


def plot_brix(t):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    order = t.groupby("variety")["brix"].median().sort_values().index
    for i in range(len(order)):
        y = t[t["variety"] == order[i]]["brix"]
        ax.scatter(np.random.default_rng(0).normal(i, 0.07, len(y)), y, s=8, alpha=0.6, color=COL[order[i]])
        ax.plot([i - 0.3, i + 0.3], [y.mean(), y.mean()], color="k", lw=2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, fontsize=8)
    ax.set_ylabel("Brix")
    save(fig, "brix_by_variety.png")


def plot_reading_spread(t, bad_df):
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.8))
    ax[0].hist(np.log10(t["cv_median"].clip(lower=0.01)), bins=40, color="#2c7fb8")
    ax[0].axvline(np.log10(5), color="r", ls="--", lw=1)
    ax[0].text(np.log10(5) * 1.1, ax[0].get_ylim()[1] * 0.8, "5%", color="r", fontsize=8)
    n_frozen = int((t["cv_median"] < 0.01).sum())
    ax[0].annotate("%d frozen files\n(low-gain session)" % n_frozen, (-2, n_frozen), (-1.6, 60), fontsize=7,
                   arrowprops=dict(arrowstyle="->", lw=0.7))
    ax[0].set_xticks([-2, -1, 0, 1, 2])
    ax[0].set_xticklabels(["0.01", "0.1", "1", "10", "100"])
    ax[0].set_xlabel("spread of the 30 readings (CV %, log scale)")
    ax[0].set_ylabel("files")
    x = bad_df["W"].values
    ax[1].plot(range(1, len(x) + 1), x, "o-", ms=3, color="#d95f0e")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("reading number")
    ax[1].set_ylabel("channel W (860 nm)")
    ax[1].set_title("worst file: jump at reading 15", fontsize=9)
    save(fig, "reading_spread.png")


def plot_bad_spectra(t, white):
    g = t[t["fruit_type"] == "Guava"]
    fig, ax = plt.subplots(figsize=(7, 3))
    groups = [(g[~(g["white_tile"] | g["low_gain"])], "#bbbbbb", "normal guava"),
              (g[g["white_tile"]], "#27ae60", "white-tile files"),
              (g[g["low_gain"]], "#c0392b", "low-gain session")]
    for d, color, label in groups:
        vals = d[["raw_" + c for c in CH]].values
        for i in range(len(vals)):
            ax.plot(NM, vals[i], color=color, alpha=0.3, lw=0.7, label=label if i == 0 else None)
    ax.plot(NM, [white[c] for c in CH], "k--", lw=1.3, label="white tile scan")
    ax.set_yscale("log")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("counts")
    ax.legend(fontsize=7)
    save(fig, "bad_spectra.png")


def plot_timeline(t, refs):
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for v in sorted(t["variety"].unique()):
        for dev, mk in [(1, "o"), (2, "^")]:
            d = t[(t["variety"] == v) & (t["device"] == dev)]
            ax.scatter(d["time"], d["brix"], s=10, marker=mk, color=COL[v], alpha=0.7, label=v if dev == 1 else None)
    for r in refs:
        if r["kind"] == "white":
            ax.axvline(r["time"], color="k", ls=":", lw=0.8)
    ax.set_ylabel("Brix")
    ax.legend(fontsize=6, ncol=6)
    fig.autofmt_xdate()
    save(fig, "timeline.png")


def plot_negative(per_ch):
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.bar([str(n) for n in per_ch["nm"]], per_ch["AW_negative"], color="#2c7fb8", label="A(W) < 0")
    ax.bar([str(n) for n in per_ch["nm"]], per_ch["ADW_invalid"], color="#d95f0e", alpha=0.5, label="A(D,W) invalid")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("files")
    ax.tick_params(axis="x", labelsize=7, rotation=45)
    ax.legend(fontsize=7)
    save(fig, "negative_absorbance.png")
