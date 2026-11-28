import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJ, OUT = sys.argv[1], sys.argv[2]
CH = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]
NM = np.array([410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940])
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def bands(ax, ytop):
    ax.axvspan(400, 500, color="#6a5acd", alpha=0.10)
    ax.axvspan(660, 695, color="#2e8b57", alpha=0.15)
    ax.axvspan(890, 950, color="#4682b4", alpha=0.15)
    ax.text(450, ytop, "blue:\nchlorophyll +\ncarotenoids absorb", ha="center", va="top", fontsize=7.5)
    ax.text(677, ytop, "red 680:\nchlorophyll\nabsorbs", ha="center", va="top", fontsize=7.5)
    ax.text(920, ytop, "900-940:\nsugar +\nwater absorb", ha="center", va="top", fontsize=7.5)


# 1. simplified picture (hand-drawn shapes, not data)
x = np.linspace(400, 950, 400)
g = lambda c, w: np.exp(-0.5 * ((x - c) / w) ** 2)
unripe = 0.07 + 0.18 * g(550, 35) + 0.68 / (1 + np.exp(-(x - 715) / 12)) - 0.07 * g(675, 12) - 0.04 * g(935, 25)
ripe = 0.06 + 0.52 / (1 + np.exp(-(x - 545) / 18)) + 0.12 / (1 + np.exp(-(x - 715) / 12)) - 0.05 * g(675, 14) \
    - 0.10 * g(925, 30)
fig, ax = plt.subplots(figsize=(9, 3.6))
bands(ax, 0.98)
ax.plot(x, unripe, color="#2e8b57", lw=2.2, label="unripe (green skin, lots of chlorophyll, little sugar)")
ax.plot(x, ripe, color="#e6a100", lw=2.2, label="very ripe (yellow/orange skin, carotenoids, lots of sugar)")
ax.annotate("green peak:\nunripe looks green", (550, 0.25), (555, 0.43), fontsize=7.5, ha="center",
            arrowprops=dict(arrowstyle="->", lw=0.7))
ax.annotate("deep dip", (676, 0.03), (615, 0.02), fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.7))
ax.annotate("small dip", (676, 0.53), (625, 0.65), fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.7))
ax.annotate("deeper sugar/water\ndip when sweet", (925, 0.62), (830, 0.36), fontsize=7.5, ha="center",
            arrowprops=dict(arrowstyle="->", lw=0.7))
ax.set_xlim(400, 950); ax.set_ylim(0, 1.0)
ax.set_xlabel("wavelength (nm)"); ax.set_ylabel("reflectance\n(share of light that comes back)")
ax.set_title("Simplified picture (textbook shapes, NOT our data)")
ax.legend(loc="lower right", fontsize=7.5, frameon=True)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "f16_ripe_theory.png"), dpi=160)
plt.close(fig)

# 2. real data: least sweet vs sweetest sides inside one variety, device 1 only
t = pd.read_csv(os.path.join(PROJ, "outputs", "subsample_table.csv"))
c = t[(~t["qc_exclude"]) & (t["device"] == 1)]
facts = {}
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
for i, v in enumerate(["White guava", "Totapuri"]):
    d = c[c["variety"] == v].sort_values("brix")
    lo, hi = d.head(10), d.tail(10)
    for grp, col, lab in [(lo, "#2e8b57", "10 least sweet"), (hi, "#e6a100", "10 sweetest")]:
        refl = 10 ** (-grp[["AW_" + ch for ch in CH]].values)
        m = refl.mean(axis=0)
        s = refl.std(axis=0)
        ax[i].fill_between(NM, m - s, m + s, color=col, alpha=0.15)
        ax[i].plot(NM, m, "o-", color=col, ms=3.5, lw=2,
                   label="%s (Brix %.1f-%.1f)" % (lab, grp["brix"].min(), grp["brix"].max()))
        facts[v + " " + lab] = {"brix": [float(grp["brix"].min()), float(grp["brix"].max())],
                                "refl": dict(zip(CH, np.round(m, 3).tolist()))}
    ax[i].set_title("%s, device 1 (real data)" % v)
    ax[i].set_xlabel("wavelength (nm)")
    ax[i].axhline(1, color="k", lw=0.5, ls=":")
    ax[i].legend(fontsize=7.5, loc="upper left")
ax[0].set_ylabel("reflectance = fruit / white\n(band = spread between fruits)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "f17_ripe_real.png"), dpi=160)
json.dump(facts, open(os.path.join(OUT, "ripe_facts.json"), "w"), indent=1)
for k in facts:
    r = facts[k]["refl"]
    print(k, facts[k]["brix"], {ch: r[ch] for ch in ["A", "C", "F", "G", "R", "S", "W", "K", "L"]})
