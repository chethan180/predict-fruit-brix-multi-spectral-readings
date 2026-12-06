import os
import pandas as pd

from data.config import OUT
from data.loader import DataLoader
from analysis.references import ReferenceMatcher
from preprocessing.clean import Cleaner
from models.registry import MODELS
from models.validation import cross_validate, auto_select, scores, new_day, BASELINES
from viz import plots

OUT2 = OUT + "/week2"
os.makedirs(OUT2, exist_ok=True)

t = pd.read_csv(OUT + "/sample_table.csv", parse_dates=["time"])
loader = DataLoader()
cleaner = Cleaner(t, loader, ReferenceMatcher(loader))


def run(d, features):
    P = []
    for fruit in ["Guava", "Mango"]:
        P.append(cross_validate(d[d["fruit_type"] == fruit].reset_index(drop=True), features))
    return pd.concat(P, ignore_index=True)


# ---------------- 1. cleaning: drop the unstable files, or keep their steady readings
quick = {}
for name in MODELS:
    quick[name] = []
quick["PLS"] = ["A(W)"]
quick["Ridge"] = ["A(W)"]

compare = []
for option in ["drop", "steady"]:
    d = cleaner.build(unstable=option)
    d.to_csv(OUT2 + "/clean_table_" + option + ".csv", index=False)
    print("==", option, ": files", len(d), " physical fruits", d["phys_id"].nunique())
    P = run(d, quick)
    # compare on the same files: the ones that did not need repair
    R = scores(P[P["repaired"] != "steady readings"], ["fruit_type", "model"])
    R["option"] = option
    compare.append(R)
for item in cleaner.log:
    print("  ", item[0], "-", item[1])
compare = pd.concat(compare)
compare.to_csv(OUT2 + "/drop_vs_steady.csv", index=False)
print(compare.pivot_table(index=["fruit_type", "model"], columns="option", values="RMSE").to_string())

# ---------------- 2. all models on the cleaned data (with the steady readings)
features = {}
for name in MODELS:
    features[name] = ["A(W)", "SNV", "A(W)+variety"]
features["PLS"] = ["raw", "A(W)", "SNV", "A(W)+variety"]

d = cleaner.build(unstable="steady")
P = run(d, features)

spectra = P["features"].isin(["raw", "A(W)", "SNV"])
with_variety = (P["features"] == "A(W)+variety") | (P["model"] == "variety mean")
auto1, picks1 = auto_select(P, "AUTO (spectra only)", spectra)
auto2, picks2 = auto_select(P, "AUTO (with variety)", with_variety)
P = pd.concat([P, auto1, auto2], ignore_index=True)
P.drop(columns="inner_mse").to_csv(OUT2 + "/predictions.csv", index=False)

R = scores(P, ["fruit_type", "model", "features"])
R["variety"] = "all"
Rv = scores(P, ["fruit_type", "variety", "model", "features"])
R = pd.concat([R, Rv])
family = {}
for name in MODELS:
    family[name] = MODELS[name][0]
for name in BASELINES:
    family[name] = "baseline"
R["family"] = R["model"].map(family).fillna("auto")
R.to_csv(OUT2 + "/results.csv", index=False)

pd.set_option("display.width", 200)
for fruit in ["Guava", "Mango"]:
    x = R[(R["fruit_type"] == fruit) & (R["variety"] == "all")].sort_values("RMSE")
    print("\n==", fruit, "(all varieties)")
    print(x[["model", "features", "family", "RMSE", "RMSE_sd", "MAE", "R2"]].to_string(index=False))

print("\n== per variety: variety mean, best single model, AUTO with variety")
for v in ["Red guava", "White guava", "Neelam", "Totapuri", "Thai guava", "Indian"]:
    x = R[R["variety"] == v]
    base = x[x["model"] == "variety mean"]["RMSE"].iloc[0]
    best = x[~x["model"].str.startswith("AUTO")].sort_values("RMSE").iloc[0]
    auto = x[x["model"] == "AUTO (with variety)"]["RMSE"].iloc[0]
    print("%-12s n=%3d  variety mean %.2f | best %.2f (%s, %s) | AUTO+variety %.2f"
          % (v, x["n"].iloc[0], base, best["RMSE"], best["model"], best["features"], auto))

print("\n== what AUTO picked")
print(picks1.value_counts().head(6).to_string())
print(picks2.value_counts().head(6).to_string())

# ---------------- 3. new collection day: leave one scan date out, for the best models
check = [("variety mean", "-"), ("Extra trees", "A(W)+variety"), ("Random forest", "A(W)+variety"),
         ("SVR linear", "A(W)+variety"), ("Ridge", "A(W)+variety"), ("Gaussian process", "A(W)")]
days = []
for fruit in ["Guava", "Mango"]:
    x = new_day(d[d["fruit_type"] == fruit].reset_index(drop=True), check)
    x.insert(0, "fruit_type", fruit)
    days.append(x)
days = pd.concat(days)
days.to_csv(OUT2 + "/new_day.csv", index=False)
print("\n== new collection day (leave one date out)")
print(days.to_string(index=False))

plots.plot_models(R)
plots.plot_predictions(P)
