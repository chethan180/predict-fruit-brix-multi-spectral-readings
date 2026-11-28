import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb

PROJ, OUT = sys.argv[1], sys.argv[2]
DATA = os.path.join(PROJ, "Project_Datasets", "organized_fruit_csvs")
CH = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]
NM = [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940]


def wl_rgb(nm):
    # approximate colour of light at a wavelength (visible range), grey for NIR
    if nm < 440: r, g, b = (440 - nm) / 60, 0, 1
    elif nm < 490: r, g, b = 0, (nm - 440) / 50, 1
    elif nm < 510: r, g, b = 0, 1, (510 - nm) / 20
    elif nm < 580: r, g, b = (nm - 510) / 70, 1, 0
    elif nm < 645: r, g, b = 1, (645 - nm) / 65, 0
    elif nm <= 700: r, g, b = 1, 0, 0
    else: return (0.85, 0.85, 0.85)
    f = 0.3 + 0.7 * (nm - 380) / 40 if nm < 420 else (0.3 + 0.7 * (700 - nm) / 80 if nm > 620 else 1.0)
    return (r * f, g * f, b * f)


fruit = pd.read_csv(os.path.join(DATA, "Mango", "Neelam__fruit_0030__subsample_01.csv"))[CH].mean().values
t = pd.read_csv(os.path.join(PROJ, "outputs", "subsample_table.csv"))
wref = t[t["file"] == "Neelam__fruit_0030__subsample_01.csv"]["white_ref"].iloc[0]
white = pd.read_csv(os.path.join(DATA, "reference", wref))[CH].mean().values

fig, ax = plt.subplots(figsize=(9, 3.8))
ymin, ymax = 30, 30000
xs = np.arange(390, 961)
band = np.array([wl_rgb(x) for x in xs])[None, :, :]
ax.imshow(band, extent=[390, 960, ymin, ymax], aspect="auto", alpha=0.35, zorder=0)
ax.set_yscale("log")
ax.plot(NM, white, "k--", lw=1.2, zorder=2, label="white tile (reference)")
ax.plot(NM, fruit, "-", color="#333333", lw=1.2, zorder=2)
for i in range(18):
    ax.scatter(NM[i], fruit[i], s=55, color=wl_rgb(NM[i]) if NM[i] < 700 else "#555555",
               edgecolor="k", zorder=3)
    ax.text(NM[i], fruit[i] / 1.6, CH[i], ha="center", va="top", fontsize=9, fontweight="bold", zorder=4)
ax.scatter([], [], s=55, color="#e67e22", edgecolor="k", label="fruit (one Neelam side), 18 channels")
ax.axvline(700, color="k", lw=0.6, ls=":")
ax.text(545, 18000, "visible light (colours we can see)", ha="center", fontsize=9)
ax.text(830, 18000, "near-infrared (NIR)\ninvisible", ha="center", fontsize=9, va="center")
ax.set_xlim(390, 960)
ax.set_ylim(ymin, ymax)
ax.set_xlabel("wavelength (nm)  =  colour of the light")
ax.set_ylabel("intensity (counts, log scale)\n= how much light came back")
ax.legend(loc="lower left", fontsize=8)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "f01_channels.png"), dpi=160)
print("ok")
