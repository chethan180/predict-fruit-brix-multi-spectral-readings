import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CH = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]
NM = [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940]
COL = {"Red guava": "#c0392b", "White guava": "#7f8c8d", "Thai guava": "#27ae60", "Indian": "#8e44ad",
       "Neelam": "#e67e22", "Totapuri": "#2980b9"}
os.makedirs("outputs/figures", exist_ok=True)

t = pd.read_csv("outputs/subsample_table.csv")
P = pd.read_csv("outputs/heldout_predictions.csv")
R = pd.read_csv("outputs/results.csv")

# 1. raw and white-referenced spectra (all files, flagged ones included)
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
for j in range(2):
    fruit = ["Guava", "Mango"][j]
    d = t[t["fruit_type"] == fruit]
    for v in sorted(d["variety"].unique()):
        x = d[d["variety"] == v]
        for i in range(2):
            cols = [["raw_", "AW_"][i] + c for c in CH]
            ax[i][j].plot(NM, x[cols].values.T, color=COL[v], alpha=0.08, lw=0.7)
            ax[i][j].plot(NM, np.nanmedian(x[cols].values, axis=0), color=COL[v], lw=2.5, label=v)
    ax[0][j].set_yscale("log")
    ax[0][j].set_title(fruit + ": raw mean intensity")
    ax[1][j].set_title(fruit + ": A(W) = -log10(I/W)")
    ax[1][j].axhline(0, color="k", lw=0.8)
    ax[1][j].set_xlabel("wavelength (nm)")
    ax[0][j].legend(fontsize=8)
fig.tight_layout()
fig.savefig("outputs/figures/spectra.png", dpi=150)

# 2. actual vs predicted (repeat 0)
show = ["variety mean", "AUTO spectra-only", "AUTO with variety"]
fig, ax = plt.subplots(2, 3, figsize=(13, 8))
for i in range(2):
    fruit = ["Guava", "Mango"][i]
    for j in range(3):
        d = P[(P["fruit_type"] == fruit) & (P["model"] == show[j]) & (P["repeat"] == 0)]
        for v in sorted(d["variety"].unique()):
            x = d[d["variety"] == v]
            ax[i][j].scatter(x["brix"], x["pred"], s=10, alpha=0.7, color=COL[v], label=v)
        lo = d["brix"].min() - 1
        hi = d["brix"].max() + 1
        ax[i][j].plot([lo, hi], [lo, hi], "k--", lw=0.8)
        r = R[(R["fruit_type"] == fruit) & (R["scope"] == "all") & (R["model"] == show[j])].iloc[0]
        ax[i][j].set_title(fruit + ": " + show[j] + "\nRMSE %.2f, R2 %.2f" % (r["RMSE"], r["R2"]), fontsize=10)
        ax[i][j].set_xlabel("measured Brix")
        ax[i][j].set_ylabel("predicted Brix")
        ax[i][j].legend(fontsize=7)
fig.tight_layout()
fig.savefig("outputs/figures/actual_vs_pred.png", dpi=150)

# 3. residuals of AUTO with variety by variety, scan date, device, Brix range
d = P[(P["model"] == "AUTO with variety") & (P["repeat"] == 0)].copy()
d["date"] = d["time"].str[5:10]
fig, ax = plt.subplots(2, 4, figsize=(17, 7))
for i in range(2):
    fruit = ["Guava", "Mango"][i]
    x = d[d["fruit_type"] == fruit].copy()
    bins = pd.qcut(x["brix"], 4, precision=1)
    x["brix range"] = bins.astype(str)
    factors = ["variety", "date", "device", "brix range"]
    for j in range(4):
        f = factors[j]
        if f == "brix range":
            levels = [str(c) for c in bins.cat.categories]
        else:
            levels = sorted(x[f].astype(str).unique())
        groups = []
        for l in levels:
            groups.append(x[x[f].astype(str) == l]["residual"])
        ax[i][j].boxplot(groups, tick_labels=levels)
        ax[i][j].axhline(0, color="k", lw=0.8)
        ax[i][j].set_title(fruit + ": residual by " + f, fontsize=10)
        ax[i][j].tick_params(axis="x", rotation=30, labelsize=8)
fig.tight_layout()
fig.savefig("outputs/figures/residuals.png", dpi=150)

# 4. within-variety RMSE of every model
main = ["Red guava", "White guava", "Neelam", "Totapuri"]
fig, ax = plt.subplots(1, 4, figsize=(18, 5))
for i in range(4):
    r = R[R["scope"] == main[i]].sort_values("RMSE")
    colors = []
    for m in r["model"]:
        if "mean" in m:
            colors.append("#888888")
        elif "variety" in m:
            colors.append("#d95f0e")
        else:
            colors.append("#2c7fb8")
    ax[i].barh(r["model"], r["RMSE"], xerr=r["RMSE_sd"], color=colors)
    ax[i].axvline(r[r["model"] == "variety mean"]["RMSE"].iloc[0], color="k", ls="--", lw=1)
    ax[i].invert_yaxis()
    ax[i].set_title(main[i] + " (n=" + str(r["n"].iloc[0]) + ")")
    ax[i].set_xlabel("held-out RMSE (Brix)")
    ax[i].tick_params(axis="y", labelsize=8)
fig.tight_layout()
fig.savefig("outputs/figures/model_comparison.png", dpi=150)

# numbers used in the report
for m in ["AUTO spectra-only", "AUTO with variety"]:
    x = P[(P["model"] == m) & (P["repeat"] == 0)]
    for v in main:
        y = x[x["variety"] == v]
        print(m, v, "slope of pred on brix: %.2f" % np.polyfit(y["brix"], y["pred"], 1)[0])
    w = x[x["subsample"] <= 2].pivot_table(index="fruit_id", columns="subsample", values="residual").dropna()
    print(m, "side 1 vs side 2 residual corr: %.2f" % np.corrcoef(w[1], w[2])[0][1])
x = P[(P["model"] == "AUTO with variety") & (P["repeat"] == 0)]
for fruit in ["Guava", "Mango"]:
    y = x[x["fruit_type"] == fruit]
    low = y[y["brix"] <= y["brix"].quantile(0.25)]["residual"].mean()
    high = y[y["brix"] >= y["brix"].quantile(0.75)]["residual"].mean()
    print(fruit, "mean residual lowest quarter %.2f, highest quarter %.2f" % (low, high))
print(x.reindex(x["residual"].abs().sort_values(ascending=False).index)[["file", "brix", "pred"]].head(6))
