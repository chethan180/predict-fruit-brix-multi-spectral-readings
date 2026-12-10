# midterm evidence: does the spectrum follow Brix inside a variety, and what do the models use?
# 1. log raw vs A(W)   2. distance between spectra vs Brix gap   3. the 2 sides of one fruit   4. SHAP
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from analysis.chance import shuffle_between_fruits
from analysis.distances import AW, PairDistances, side_differences, side_link
from analysis.importance import direction, eta2, oof_shap, variety_gap
from analysis.sessions import centre, variety_from_spectrum
from data.config import CH, NM, OUT
from models.features import make_features
from viz.evidence import plot_distance_vs_gap, plot_shap_vs_chance

warnings.filterwarnings("ignore")
OUTE = OUT + "/evidence"
os.makedirs(OUTE, exist_ok=True)
pd.set_option("display.width", 250)

d = pd.read_csv(OUT + "/week2/clean_table_steady.csv", parse_dates=["time"]).reset_index(drop=True)
log = open(OUTE + "/evidence_log.txt", "w")


def say(*a):
    print(*a, flush=True)
    print(*a, file=log, flush=True)


def groups(min_fruits=10):
    # every variety x device group with enough fruits
    out = []
    for (v, dev), x in d.groupby(["variety", "device"]):
        if x["phys_id"].nunique() >= min_fruits:
            out.append((v, dev, x.reset_index(drop=True)))
    return out


# ---------------- 1. log raw vs A(W)
say("1. log raw vs A(W)")
L = np.log10(d[["raw_" + c for c in CH]].values)
A = d[["AW_" + c for c in CH]].values
sess = np.array(d["white_ref"].astype(str).tolist())
say("inside one white session: max |centred log raw + centred A(W)| = %.2e (0 = the same up to sign)"
    % np.abs(centre(L, sess) + centre(A, sess)).max())

v = np.array(d["variety"].tolist())
g = np.array(d["phys_id"].tolist())
say("variety from the spectrum alone (logistic regression, 5 folds by fruit), % correct")
for fruit in ["Guava", "Mango"]:
    k = (d["fruit_type"] == fruit).values
    for name, X in [("log raw", L), ("A(W)", A)]:
        pred = variety_from_spectrum(X[k], v[k], g[k])
        say("   %-6s %-8s %.1f%%" % (fruit, name, 100 * np.mean(pred == v[k])))

k = (d["fruit_type"] == "Mango").values
dev = d["device"].values[k]
say("\nmango: variety vs device (scans)")
say(pd.crosstab(pd.Series(v[k], name="variety"), pd.Series(dev, name="device")).to_string())
guess = np.where(dev == 1, "Totapuri", "Neelam")
say("device alone -> variety (d1 = Totapuri, d2 = Neelam): %.1f%% correct" % (100 * np.mean(guess == v[k])))
for name, X in [("log raw", L), ("A(W)", A)]:
    pred = variety_from_spectrum(X[k], v[k], g[k])
    t = pd.DataFrame({"variety": v[k], "device": dev, "correct": pred == v[k]})
    say("%s: correct by variety x device" % name)
    say(t.groupby(["variety", "device"])["correct"].agg(["sum", "size"]).to_string())

# ---------------- 2. distance between spectra vs Brix gap, inside one variety on one device
say("\n2. every pair of files inside one variety on one device (distance = RMS of the 18 A(W), mAbs)")
rng = np.random.default_rng(0)
rows = []
for name, dv, x in groups():
    p = PairDistances(x)
    big, small = 5, 2
    if "guava" in name:
        big, small = 3, 1
    r, p_mantel = p.mantel(rng, 999)
    pos = p.big_gap(big)
    side = p.side_median()
    nn = p.nearest_gap(p.b)
    random_gap = p.B[p.other].mean()
    null_nn = []
    for i in range(199):
        null_nn.append(p.nearest_gap(rng.permutation(p.b)))
    p_nn = (np.sum(np.array(null_nn) <= nn) + 1) / 200
    rows.append([name, dv, len(x), x["phys_id"].nunique(), int(p.other.sum()), round(r, 3), round(p_mantel, 3),
                 round(p.auc(big, small), 3), len(pos), round((pos < side).mean() * 100), round(side), round(nn, 2),
                 round(random_gap, 2), round((1 - nn / random_gap) * 100), round(p_nn, 3), round(p.within_r2(), 3)])
T = pd.DataFrame(rows, columns=["variety", "device", "files", "fruits", "pairs", "mantel r", "mantel p", "AUC",
                                "big-gap pairs", "% big-gap pairs closer than 2 sides", "2 sides median (mAbs)",
                                "brix gap to nearest spectrum", "brix gap to random fruit", "% better than random",
                                "nn p", "within-group CV R2"])
T.to_csv(OUTE + "/stats_all_pairs.csv", index=False)
say("big gap = 3+ Brix for guava, 5+ for mango; p from shuffling Brix between fruits")
say(T.to_string(index=False))

# figure: the 4 biggest groups
fig_groups = []
rows = []
for name, dv in [("Red guava", 1), ("White guava", 1), ("Totapuri", 1), ("Neelam", 2)]:
    x = d[(d["variety"] == name) & (d["device"] == dv)].reset_index(drop=True)
    p = PairDistances(x)
    edges = [0, 2, 4, 6, 99]
    if "guava" in name:
        edges = [0, 1, 2, 3, 99]
    labels = []
    for i in range(3):
        labels.append("%g-%g" % (edges[i], edges[i + 1]))
    labels.append(">%g" % edges[3])
    data = p.by_gap(edges)
    fig_groups.append(("%s, device %d" % (name, dv), labels, data, p.r()))
    medians = []
    for z in data:
        medians.append(round(np.median(z)))
    rows.append([name, dv] + medians + [round(p.r(), 2)])
plot_distance_vs_gap(fig_groups, "report/figures/distance_vs_brix_gap.png")
T = pd.DataFrame(rows, columns=["variety", "device", "same fruit", "bin 1", "bin 2", "bin 3", "bin 4", "r"])
say("\nmedian distance (mAbs): 2 sides of one fruit, then different fruits by Brix gap (bins in the figure)")
say(T.to_string(index=False))

# ---------------- 3. the 2 sides of one fruit
say("\n3. side 1 minus side 2 of the same fruit on the same device: spectrum difference vs Brix difference")
rng = np.random.default_rng(0)
F = side_differences(d)
rows = []
for name in ["Guava", "Mango", "All"]:
    f = F
    if name != "All":
        f = F[F["fruit_type"] == name]
    k, r, q95, p_max, r2 = side_link(f, rng)
    rows.append([name, len(f), round(f["dbrix"].abs().mean(), 2), round(f["dbrix"].abs().max(), 1), NM[k],
                 round(r, 3), round(q95, 3), round(p_max, 3), round(r2, 3)])
T = pd.DataFrame(rows, columns=["fruits", "pairs", "mean |dBrix|", "max |dBrix|", "best band", "r at best band",
                                "95% of chance (max over 18 bands)", "p", "CV R2 of Ridge on dA (0 = predict no difference)"])
T.to_csv(OUTE + "/within_fruit_difference.csv", index=False)
say(T.to_string(index=False))
same = F[F["dbrix"].abs() < 0.2]
diff = F[F["dbrix"].abs() >= 2]
say("2 sides with almost the same Brix (|dBrix| < 0.2, %d pairs): median %.0f mAbs apart" %
    (len(same), same["mAbs apart"].median()))
say("2 sides 2+ Brix apart (%d pairs): median %.0f mAbs apart" % (len(diff), diff["mAbs apart"].median()))

# ---------------- 4. SHAP
BANDS = []
for n in NM:
    BANDS.append(str(n))

say("\n4a. extra trees on A(W) + variety: mean |SHAP| per input (Brix moved per prediction), test folds, 3 repeats")
rows = []
for fruit, x in d.groupby("fruit_type"):
    x = x.reset_index(drop=True)
    X = make_features(x, "A(W)+variety")
    names = list(BANDS)
    for q in sorted(x["variety"].unique()):
        names.append("variety: " + q)
    y = x["brix"].values.astype(float)
    imp = []
    for rep in range(3):
        sp = StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(x, x["variety"], x["phys_id"].values)
        S, pred = oof_shap(X, y, sp)
        imp.append(np.abs(S).mean(axis=0))
    imp = np.mean(imp, axis=0)
    bands = imp[:18].sum()
    variety = imp[18:].sum()
    say("%s: all variety inputs together %.2f, all 18 bands together %.2f (share of the variety %.0f%%)"
        % (fruit, variety, bands, 100 * variety / (bands + variety)))
    for i in range(len(names)):
        rows.append([fruit, names[i], round(imp[i], 4)])
pd.DataFrame(rows, columns=["fruit type", "input", "mean |SHAP|"]).to_csv(OUTE + "/shap_fruit_type.csv", index=False)

say("\n4b. extra trees on the 18 A(W) inside one variety on one device: real vs shuffled Brix (30 shuffles)")
rng = np.random.default_rng(0)
rows = []
figdata = {}
for name, dv, x in groups():
    X = x[AW].values
    y = x["brix"].values.astype(float)
    pid = x["phys_id"].values
    sp = list(GroupKFold(5).split(X, y, pid))
    S, pred = oof_shap(X, y, sp)
    real = np.abs(S).mean(axis=0)
    r2 = 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    sign = direction(X, S)
    null = []
    for i in range(30):
        Sn, pn = oof_shap(X, shuffle_between_fruits(y, pid, rng), sp)
        null.append(np.abs(Sn).mean(axis=0))
    null = np.array(null)
    q95 = np.quantile(null, 0.95, axis=0)
    p = (np.sum(null >= real, axis=0) + 1) / 31
    group = "%s d%d" % (name, dv)
    figdata[group] = (real, q95, np.median(null, axis=0), r2)
    above = []
    for k in range(18):
        if real[k] > q95[k]:
            above.append(BANDS[k])
    if len(above) == 0:
        above = ["none"]
    say("%s (%d fruits): CV R2 %.2f; total over 18 bands: real %.3f, chance median %.3f, chance 95%% %.3f; "
        "bands above chance: %s" % (group, x["phys_id"].nunique(), r2, real.sum(), np.median(null.sum(axis=1)),
                                    np.quantile(null.sum(axis=1), 0.95), ", ".join(above)))
    for k in range(18):
        rows.append([group, BANDS[k], round(real[k], 4), round(np.median(null[:, k]), 4), round(q95[k], 4),
                     round(p[k], 3), round(sign[k], 2)])
T = pd.DataFrame(rows, columns=["group", "band (nm)", "mean |SHAP| real", "chance median", "chance 95%", "p",
                                "direction (rank r of A(W) vs SHAP)"])
T.to_csv(OUTE + "/shap_within_group.csv", index=False)
plot_shap_vs_chance(figdata, BANDS, OUTE + "/shap_bands_vs_chance.png")

say("\n4c. extra trees on A(W), one model per fruit, NO variety: which wavelengths does it use?")
COLS = ["fruit", "nm", "mean |SHAP|", "% of total", "direction r"]
rows = []
for fruit in ["Guava", "Mango"]:
    x = d[d["fruit_type"] == fruit].reset_index(drop=True)
    X = x[AW].values
    y = x["brix"].values
    S = np.zeros((3, len(x), 18))
    pred = np.zeros((3, len(x)))
    for rep in range(3):
        sp = StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, x["variety"], x["phys_id"])
        S[rep], pred[rep] = oof_shap(X, y, sp, n_trees=300)
    S = S.mean(axis=0)
    p = pred.mean(axis=0)
    imp = np.abs(S).mean(axis=0)
    counts = x["variety"].value_counts()
    big = x["variety"].isin(counts[counts >= 20].index).values
    say("\n%s: RMSE %.2f; share of the prediction spread that is just the variety (eta^2): %.0f%%"
        % (fruit, np.sqrt(((p - y) ** 2).mean()), 100 * eta2(p[big], x["variety"].values[big])))
    for q, xq in x[big].groupby("variety"):
        k = xq.index.values
        say("   inside %-12s r(pred, brix) = %.2f" % (q, np.corrcoef(p[k], y[k])[0, 1]))
    sign = direction(X, S)
    this = []
    for j in np.argsort(-imp):
        this.append([fruit, NM[j], imp[j], 100 * imp[j] / imp.sum(), sign[j]])
    say(pd.DataFrame(this, columns=COLS).head(8).round(3).to_string(index=False))
    rows += this
pd.DataFrame(rows, columns=COLS).round(4).to_csv(OUTE + "/shap_no_variety.csv", index=False)

say("\ntop bands: difference between the two main varieties (in SDs) and r with Brix inside each variety")
for fruit, a, b, bands in [("Guava", "Red guava", "White guava", [705, 760, 730]),
                           ("Mango", "Neelam", "Totapuri", [900, 510, 460])]:
    xa = d[d["variety"] == a]
    xb = d[d["variety"] == b]
    for nm in bands:
        c = "AW_" + CH[NM.index(nm)]
        ra = np.corrcoef(xa[c], xa["brix"])[0, 1]
        rb = np.corrcoef(xb[c], xb["brix"])[0, 1]
        say("  %s %d nm: %s - %s = %+.2f SD | r with Brix inside %s %+.2f, inside %s %+.2f"
            % (fruit, nm, a, b, variety_gap(xa, xb, c), a, ra, b, rb))
log.close()
