"""Teaching figures + extra 'is it optimal' checks for the personal explainer PDF."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJ = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(PROJ, "Project_Datasets", "organized_fruit_csvs")
CH = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]
NM = [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940]
COL = {"Red guava": "#c0392b", "White guava": "#7f8c8d", "Thai guava": "#27ae60", "Indian": "#8e44ad",
       "Neelam": "#e67e22", "Totapuri": "#2980b9"}
MAIN = ["Red guava", "White guava", "Neelam", "Totapuri"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

t = pd.read_csv(os.path.join(PROJ, "outputs", "subsample_table.csv"), parse_dates=["time"])
P = pd.read_csv(os.path.join(PROJ, "outputs", "heldout_predictions.csv"))
R = pd.read_csv(os.path.join(PROJ, "outputs", "results.csv"))
clean = t[~t["qc_exclude"]].reset_index(drop=True)
facts = {}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=160)
    plt.close(fig)


def nm_color(nm):
    if nm < 450: return "#7b3fbf"
    if nm < 495: return "#2f6bd8"
    if nm < 570: return "#2ca02c"
    if nm < 590: return "#d4c21a"
    if nm < 620: return "#f28e1c"
    if nm < 700: return "#d62728"
    return "#5a3a2e"


# 1. where the 18 channels sit
fig, ax = plt.subplots(figsize=(8, 2.2))
for i in range(18):
    ax.bar(NM[i], 1, width=18, color=nm_color(NM[i]), alpha=0.85)
    ax.text(NM[i], 1.05, CH[i], ha="center", fontsize=9)
ax.axvspan(700, 960, color="#eeeeee", zorder=0)
ax.text(830, 0.5, "near-infrared (NIR)\ninvisible to eyes", ha="center", fontsize=9)
ax.text(555, -0.35, "visible light", ha="center", fontsize=9)
ax.set_xlim(390, 960); ax.set_ylim(-0.5, 1.3); ax.set_yticks([])
ax.set_xlabel("wavelength (nm)")
save(fig, "f01_channels.png")

# 2. one file: 30 readings + average
f = os.path.join(DATA, "Mango", "Neelam__fruit_0030__subsample_01.csv")
df = pd.read_csv(f)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for i in range(len(df)):
    ax[0].plot(NM, df[CH].values[i], color="#e67e22", alpha=0.25, lw=0.8)
ax[0].plot(NM, df[CH].mean().values, color="k", lw=2, label="average of 30")
ax[0].set_yscale("log"); ax[0].set_xlabel("wavelength (nm)"); ax[0].set_ylabel("intensity (counts)")
ax[0].set_title("one file = 30 readings (thin) + average"); ax[0].legend()
ax[1].plot(range(1, len(df) + 1), df["L"], "o-", ms=3, color="#5a3a2e", label="L (940 nm)")
ax[1].plot(range(1, len(df) + 1), df["S"], "o-", ms=3, color="#d62728", label="S (680 nm)")
ax[1].set_xlabel("reading number"); ax[1].set_title("same channel, reading by reading"); ax[1].legend()
save(fig, "f02_one_file.png")
facts["example_file"] = os.path.basename(f)
facts["example_brix"] = float(df["brix_value"].iloc[0])

# 3. fruit vs white vs dark and the absorbance
row = t[t["file"] == os.path.basename(f)].iloc[0]
ref = pd.read_csv(os.path.join(DATA, "reference", row["white_ref"]))
dark = pd.read_csv(os.path.join(DATA, "reference", row["dark_ref"]))
I = df[CH].mean().values; W = ref[CH].mean().values; D = dark[CH].mean().values
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].plot(NM, W, "k--", label="white tile (100%)")
ax[0].plot(NM, I, color="#e67e22", lw=2, label="fruit")
ax[0].plot(NM, D, ":", color="#555", label="dark (0%)")
ax[0].set_yscale("log"); ax[0].set_xlabel("wavelength (nm)"); ax[0].set_ylabel("counts"); ax[0].legend(fontsize=8)
ax[0].set_title("raw counts")
ax[1].plot(NM, I / W, color="#e67e22", lw=2)
ax[1].set_xlabel("wavelength (nm)"); ax[1].set_ylabel("fruit / white"); ax[1].set_title("reflectance = fruit / white")
ax[1].axhline(1, color="k", lw=0.6)
save(fig, "f03_white_dark.png")
facts["ex_C"] = [round(I[2]), round(W[2]), round(-np.log10(I[2] / W[2]), 2)]
facts["ex_K"] = [round(I[16]), round(W[16]), round(-np.log10(I[16] / W[16]), 2)]

# 4. brix by variety
fig, ax = plt.subplots(figsize=(8, 3))
order = t.groupby("variety")["brix"].median().sort_values().index
for i, v in enumerate(order):
    y = t[t["variety"] == v]["brix"]
    ax.scatter(np.random.default_rng(0).normal(i, 0.07, len(y)), y, s=9, alpha=0.6, color=COL[v])
    ax.plot([i - 0.3, i + 0.3], [y.mean(), y.mean()], color="k", lw=2)
ax.set_xticks(range(len(order))); ax.set_xticklabels([v + "\n(n=%d)" % (t["variety"] == v).sum() for v in order], fontsize=8)
ax.set_ylabel("Brix"); ax.set_title("Brix of every subsample (black line = variety average)")
save(fig, "f04_brix_by_variety.png")

# 5. timeline: when / which device / which variety
fig, ax = plt.subplots(figsize=(9, 3.2))
for v in sorted(t["variety"].unique()):
    for dev, mk in [(1, "o"), (2, "^")]:
        x = t[(t["variety"] == v) & (t["device"] == dev)]
        ax.scatter(x["time"], x["brix"], s=12, marker=mk, color=COL[v], alpha=0.7,
                   label=v if dev == 1 else None)
refs = pd.read_csv(os.path.join(PROJ, "outputs", "subsample_table.csv"), usecols=["white_ref"]).dropna()["white_ref"].unique()
for r in sorted(os.listdir(os.path.join(DATA, "reference"))):
    if r.startswith("white"):
        ax.axvline(pd.Timestamp(r.split("_")[1]), color="k", ls=":", lw=0.8)
ax.set_ylabel("Brix"); ax.set_title("scan date (circle = device 1, triangle = device 2, dotted = white scan day)")
ax.legend(fontsize=7, ncol=6, loc="upper right")
fig.autofmt_xdate()
save(fig, "f05_timeline.png")

# 6. duplicates: same fruit on 2 devices
a = t[(t["fruit_type"] == "Guava")]
pairs = a.groupby("phys_id")["fruit_id"].nunique()
dup = a[a["phys_id"].isin(pairs[pairs > 1].index)]
w = dup.pivot_table(index=["phys_id", "subsample"], columns="device", values="brix").dropna()
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].scatter(w[1], w[2], s=12, color="#7f8c8d")
ax[0].plot([5, 17], [5, 17], "k--", lw=0.8)
ax[0].set_xlabel("Brix in file 'fruit N' (device 1)"); ax[0].set_ylabel("Brix in file 'fruit N+100' (device 2)")
ax[0].set_title("%d sides: always exactly equal" % len(w))
wa = dup[(dup["qc_exclude"] == False)].pivot_table(index=["phys_id", "subsample"], columns="device", values="AW_K").dropna()
ax[1].scatter(wa[1], wa[2], s=12, color="#2980b9")
lo, hi = min(wa.min()), max(wa.max())
ax[1].plot([lo, hi], [lo, hi], "k--", lw=0.8)
ax[1].set_xlabel("A(W) at 900 nm, device 1"); ax[1].set_ylabel("A(W) at 900 nm, device 2")
ax[1].set_title("same fruit side, two devices: similar, not equal")
save(fig, "f06_duplicates.png")
facts["n_dup_pairs"] = int((pairs > 1).sum())

# 7. bad files
g = t[t["fruit_type"] == "Guava"]
fig, ax = plt.subplots(figsize=(8, 3.4))
for kind, color, lab in [("", "#bbbbbb", "normal guava"), ("white_tile", "#27ae60", "white-tile files"),
                         ("low_gain", "#c0392b", "low-gain session")]:
    if kind == "":
        x = g[~g["qc_flags"].fillna("").str.contains("white_tile|low_gain")]
    else:
        x = g[g["qc_flags"].fillna("").str.contains(kind)]
    vals = x[["raw_" + c for c in CH]].values
    for i in range(len(vals)):
        ax.plot(NM, vals[i], color=color, alpha=0.25 if kind == "" else 0.6, lw=0.7,
                label=lab if i == 0 else None)
wref = pd.read_csv(os.path.join(DATA, "reference", "white_2026-09-09_device_1_channel_1.csv"))[CH].mean()
ax.plot(NM, wref.values, "k--", lw=1.5, label="white tile scan")
ax.set_yscale("log"); ax.set_xlabel("wavelength (nm)"); ax.set_ylabel("counts"); ax.legend(fontsize=8)
ax.set_title("raw guava spectra: two groups of files are wrong")
save(fig, "f07_bad_files.png")

# 8. negative absorbance per channel
has = t[t["white_ref"].notna()]
neg = [(has["AW_" + c] < 0).sum() for c in CH]
fig, ax = plt.subplots(figsize=(8, 2.6))
ax.bar([str(n) for n in NM], neg, color=[nm_color(n) for n in NM])
ax.set_ylabel("files with A(W) < 0"); ax.set_xlabel("wavelength (nm)")
ax.set_title("fruit brighter than the white tile happens almost only in NIR")
ax.tick_params(axis="x", labelsize=7, rotation=45)
save(fig, "f08_negative_AW.png")

# 9. CV diagram
fig, ax = plt.subplots(figsize=(8, 2.6))
rng = np.random.default_rng(1)
fold_of = rng.permutation(np.repeat(np.arange(5), 4))
for f_ in range(5):
    for j in range(20):
        test = fold_of[j] == f_
        ax.add_patch(plt.Rectangle((j, 4 - f_), 0.9, 0.8, color="#d95f0e" if test else "#2c7fb8"))
    ax.text(-0.5, 4 - f_ + 0.4, "round %d" % (f_ + 1), ha="right", va="center", fontsize=8)
ax.text(10, 5.2, "each box = one physical fruit (both sides inside it).  blue = train, orange = test", ha="center", fontsize=8)
ax.set_xlim(-3, 20); ax.set_ylim(-0.2, 5.6); ax.axis("off")
save(fig, "f09_cv.png")

# 10. results bars
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
names = ["fruit-type mean", "variety mean", "Ridge A(W)", "AUTO spectra-only", "AUTO with variety"]
labels = ["fruit\naverage", "variety\naverage", "best\nspectra", "AUTO\nspectra", "AUTO\n+variety"]
colors = ["#999", "#555", "#2c7fb8", "#2c7fb8", "#d95f0e"]
for i, fr in enumerate(["Guava", "Mango"]):
    r = R[(R["fruit_type"] == fr) & (R["scope"] == "all")].set_index("model")
    vals = [r.loc[n, "RMSE"] for n in names]
    ax[i].bar(labels, vals, color=colors)
    for j in range(len(vals)):
        ax[i].text(j, vals[j] + 0.05, "%.2f" % vals[j], ha="center", fontsize=8)
    ax[i].set_title(fr + ": error (RMSE, Brix) - lower is better"); ax[i].tick_params(axis="x", labelsize=8)
save(fig, "f10_results.png")

# 11. within variety: Brix vs best single channel
fig, ax = plt.subplots(1, 4, figsize=(11, 2.9))
for i, v in enumerate(MAIN):
    d = clean[clean["variety"] == v]
    cors = [abs(np.corrcoef(d["AW_" + c], d["brix"])[0][1]) for c in CH]
    k = int(np.argmax(cors))
    ax[i].scatter(d["AW_" + CH[k]], d["brix"], s=9, color=COL[v], alpha=0.7)
    ax[i].set_title("%s\nbest channel %s (%d nm): r=%.2f" % (v, CH[k], NM[k], np.corrcoef(d["AW_" + CH[k]], d["brix"])[0][1]), fontsize=9)
    ax[i].set_xlabel("A(W)"); ax[i].set_ylabel("Brix" if i == 0 else "")
save(fig, "f11_within_variety.png")

# 12. regression to the mean
x = P[(P["model"] == "AUTO with variety") & (P["repeat"] == 0)]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for i, fr in enumerate(["Guava", "Mango"]):
    d = x[x["fruit_type"] == fr]
    for v in sorted(d["variety"].unique()):
        dv = d[d["variety"] == v]
        ax[i].scatter(dv["brix"], dv["residual"], s=9, color=COL[v], alpha=0.7, label=v)
    ax[i].axhline(0, color="k", lw=0.8)
    ax[i].set_xlabel("measured Brix"); ax[i].set_ylabel("prediction - truth"); ax[i].set_title(fr); ax[i].legend(fontsize=7)
save(fig, "f12_regression_to_mean.png")


# 13. permutation test inside each variety
def within_rmse(X, y, g, seed=None):
    if seed is not None:
        # shuffle Brix between fruits, keeping both sides of a fruit together
        fr = np.unique(g)
        perm = np.random.default_rng(seed).permutation(fr)
        mean_of = {}
        for k in range(len(fr)):
            mean_of[fr[k]] = perm[k]
        y = y.copy()
        new = np.empty(len(y))
        for k in range(len(y)):
            src = np.where(g == mean_of[g[k]])[0]
            new[k] = y[src].mean() + (y[k] - y[g == g[k]].mean())
        y = new
    pred = np.empty(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": list(np.logspace(-2, 4, 13))},
                         cv=GroupKFold(5), scoring="neg_mean_squared_error").fit(X[tr], y[tr], groups=g[tr])
        pred[te] = m.predict(X[te])
    return np.sqrt(((pred - y) ** 2).mean())


perm = {}
fig, ax = plt.subplots(1, 4, figsize=(11, 2.8))
for i, v in enumerate(MAIN):
    d = clean[clean["variety"] == v]
    X = d[["AW_" + c for c in CH]].values; y = d["brix"].values; g = d["phys_id"].values
    real = within_rmse(X, y, g)
    null = Parallel(n_jobs=-1)(delayed(within_rmse)(X, y, g, s) for s in range(200))
    p = (1 + sum(n <= real for n in null)) / (1 + len(null))
    perm[v] = {"real": float(real), "null_median": float(np.median(null)), "p": float(p)}
    ax[i].hist(null, bins=25, color="#bbb")
    ax[i].axvline(real, color="#d95f0e", lw=2)
    ax[i].set_title("%s: p = %.3f" % (v, p), fontsize=9)
    ax[i].set_xlabel("RMSE")
save(fig, "f13_permutation.png")
facts["perm"] = perm

# 14. learning curve (ridge A(W) + variety, guava and mango)
def lc_point(d, frac, seed):
    F = np.hstack([d[["AW_" + c for c in CH]].values, pd.get_dummies(d["variety"]).values.astype(float)])
    y = d["brix"].values; g = d["phys_id"].values; var = d["variety"].values
    err_m, err_b = [], []
    for tr, te in GroupKFold(5).split(F, y, g):
        fr = np.unique(g[tr])
        keep = np.random.default_rng(seed).choice(fr, max(5, int(len(fr) * frac)), replace=False)
        tr = tr[np.isin(g[tr], keep)]
        m = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": list(np.logspace(-2, 4, 13))},
                         cv=GroupKFold(5), scoring="neg_mean_squared_error").fit(F[tr], y[tr], groups=g[tr])
        err_m.append((m.predict(F[te]) - y[te]) ** 2)
        mu = pd.Series(y[tr]).groupby(var[tr]).mean()
        err_b.append((pd.Series(var[te]).map(mu).fillna(y[tr].mean()).values - y[te]) ** 2)
    return np.sqrt(np.concatenate(err_m).mean()), np.sqrt(np.concatenate(err_b).mean())


fracs = [0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
lc = {}
for i, fr in enumerate(["Guava", "Mango"]):
    d = clean[clean["fruit_type"] == fr].reset_index(drop=True)
    res = Parallel(n_jobs=-1)(delayed(lc_point)(d, f_, s) for f_ in fracs for s in range(5))
    res = np.array(res).reshape(len(fracs), 5, 2).mean(axis=1)
    n_fr = [int(d["phys_id"].nunique() * 0.8 * f_) for f_ in fracs]
    ax[i].plot(n_fr, res[:, 0], "o-", color="#d95f0e", label="spectra + variety")
    ax[i].plot(n_fr, res[:, 1], "s--", color="#555", label="variety average")
    ax[i].set_xlabel("training fruits"); ax[i].set_ylabel("RMSE"); ax[i].set_title(fr); ax[i].legend(fontsize=8)
    lc[fr] = {"n": n_fr, "model": res[:, 0].round(3).tolist(), "base": res[:, 1].round(3).tolist()}
save(fig, "f14_learning_curve.png")
facts["lc"] = lc

# 15. how much Brix differs between the two sides (noise floor)
nf = {}
for v in MAIN:
    d = t[(t["variety"] == v)].drop_duplicates(["phys_id", "subsample"])
    dev = d["brix"] - d.groupby("phys_id")["brix"].transform("mean")
    n_per = d.groupby("phys_id")["brix"].transform("size")
    side_sd = np.sqrt((dev[n_per > 1] ** 2).sum() / (n_per[n_per > 1].count() - d[n_per > 1]["phys_id"].nunique()))
    fruit_sd = d.groupby("phys_id")["brix"].mean().std()
    nf[v] = {"total_sd": float(d["brix"].std()), "between_fruit_sd": float(fruit_sd), "side_sd": float(side_sd),
             "best_rmse": float(R[(R["scope"] == v)]["RMSE"].min())}
fig, ax = plt.subplots(figsize=(8, 3))
xs = np.arange(4)
ax.bar(xs - 0.27, [nf[v]["total_sd"] for v in MAIN], 0.27, color="#555", label="spread of Brix (SD)")
ax.bar(xs, [nf[v]["best_rmse"] for v in MAIN], 0.27, color="#d95f0e", label="our best error (RMSE)")
ax.bar(xs + 0.27, [nf[v]["side_sd"] for v in MAIN], 0.27, color="#27ae60", label="side-to-side noise (SD)")
ax.set_xticks(xs); ax.set_xticklabels(MAIN); ax.set_ylabel("Brix"); ax.legend(fontsize=8)
ax.set_title("our error is close to 'just guess the average', far above the side noise")
save(fig, "f15_noise_floor.png")
facts["noise"] = nf

json.dump(facts, open(os.path.join(OUT, "facts.json"), "w"), indent=1)
print(json.dumps(facts, indent=1))
