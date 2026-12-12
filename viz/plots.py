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


def plot_models(R):
    os.makedirs(OUT + "/week2/figures", exist_ok=True)
    colors = {"baseline": "#555555", "auto": "#d95f0e"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 6))
    for i in range(2):
        fruit = ["Guava", "Mango"][i]
        r = R[(R["fruit_type"] == fruit) & (R["variety"] == "all")]
        # best feature set of every model, spectra-only and with variety shown separately
        r = r.assign(group=np.where(r["features"] == "A(W)+variety", " (+variety)", ""))
        r = r.loc[r.groupby(["model", "group"])["RMSE"].idxmin()].sort_values("RMSE")
        names = r["model"] + r["group"]
        col = []
        for k in range(len(r)):
            row = r.iloc[k]
            default = "#e6a100" if row["group"] else "#2c7fb8"
            col.append(colors.get(row["family"], default))
        ax[i].barh(names, r["RMSE"], color=col)
        ax[i].axvline(r[r["model"] == "variety mean"]["RMSE"].iloc[0], color="k", ls="--", lw=1)
        ax[i].invert_yaxis()
        ax[i].tick_params(axis="y", labelsize=6.5)
        ax[i].set_xlim(0, r["RMSE"].quantile(0.95) * 1.15)
        ax[i].set_title(fruit + ": RMSE (Brix); dashed = variety mean", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT + "/week2/figures/all_models.png", dpi=150)
    plt.close(fig)


def plot_predictions(P):
    show = ["variety mean", "AUTO (spectra only)", "AUTO (with variety)"]
    fig, ax = plt.subplots(2, 3, figsize=(9, 5.5))
    for i in range(2):
        fruit = ["Guava", "Mango"][i]
        for j in range(3):
            d = P[(P["fruit_type"] == fruit) & (P["model"] == show[j]) & (P["repeat"] == 0)]
            for v in sorted(d["variety"].unique()):
                x = d[d["variety"] == v]
                ax[i][j].scatter(x["brix"], x["pred"], s=7, alpha=0.7, color=COL[v], label=v)
            lo, hi = d["brix"].min() - 1, d["brix"].max() + 1
            ax[i][j].plot([lo, hi], [lo, hi], "k--", lw=0.7)
            ax[i][j].set_title(fruit + ": " + show[j], fontsize=8)
            ax[i][j].tick_params(labelsize=7)
            if j == 0:
                ax[i][j].set_ylabel("predicted Brix", fontsize=8)
                ax[i][j].legend(fontsize=6)
            if i == 1:
                ax[i][j].set_xlabel("measured Brix", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT + "/week2/figures/actual_vs_pred.png", dpi=150)
    plt.close(fig)


def residual_boxes(ax, F, col, order, title, fruit_col):
    data = []
    for k in order:
        data.append(F.loc[F[col] == k, "res"].values)
    grey = "#666666"
    ax.boxplot(data, widths=0.6, showfliers=False, medianprops={"color": "#191919"}, boxprops={"color": grey},
               whiskerprops={"color": grey}, capprops={"color": grey})
    rng = np.random.default_rng(0)
    for i in range(len(order)):
        for f in ["Guava", "Mango"]:
            r = F.loc[(F[col] == order[i]) & (F["fruit_type"] == f), "res"].values
            ax.scatter(rng.normal(i + 1, 0.06, len(r)), r, s=5, color=fruit_col[f], alpha=0.5, edgecolors="none")
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=40, ha="right")
    ax.axhline(0, color="#191919", lw=0.8)
    ax.set(title=title, ylabel="predicted - measured")


def plot_diagnostics(F, path):
    # final model, mean prediction of the 3 repeats: actual vs predicted and the residuals
    ink = "#191919"
    fruit_col = {"Guava": "#257de0", "Mango": "#f47230"}
    style = {"font.size": 8, "axes.edgecolor": ink, "axes.labelcolor": ink, "xtick.color": ink,
             "ytick.color": ink, "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(style):
        fig, ax = plt.subplots(1, 4, figsize=(13, 3.1), gridspec_kw={"width_ratios": [1, 1.1, 1.5, 1]})
        for f in ["Guava", "Mango"]:
            q = F[F["fruit_type"] == f]
            ax[0].scatter(q["brix"], q["pred"], s=10, color=fruit_col[f], alpha=0.75, label=f, edgecolors="none")
            ax[3].scatter(q["brix"], q["res"], s=10, color=fruit_col[f], alpha=0.75, label=f, edgecolors="none")
        lim = [4, 32]
        ax[0].plot(lim, lim, "--", color=ink, lw=1)
        ax[0].set(xlim=lim, ylim=lim, xlabel="measured Brix", ylabel="predicted Brix", title="(a) actual vs predicted")
        ax[0].legend(frameon=False, loc="upper left")
        varieties = ["Red guava", "White guava", "Thai guava", "Indian", "Neelam", "Totapuri"]
        residual_boxes(ax[1], F, "variety", varieties, "(b) residual by variety", fruit_col)
        sessions = sorted(F["session"].unique())
        residual_boxes(ax[2], F, "session", sessions, "(c) residual by white-reference date / device", fruit_col)
        ax[3].axhline(0, color=ink, lw=0.8)
        ax[3].set(xlabel="measured Brix", ylabel="predicted - measured", title="(d) residual vs measured Brix")
        for a in ax:
            a.grid(axis="y", color="#d9d9d9", lw=0.6)
            a.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
