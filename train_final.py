# midterm: the final model. 10 models on A(W), one model per fruit, variety NOT given, AUTO picked in each training part
# also: the same with the variety as input, and one model for both fruits with no input (AUTO and two-stage)
import os

import numpy as np
import pandas as pd

from data.config import OUT
from models import final
from viz import plots

OUTF = OUT + "/final"
os.makedirs(OUTF, exist_ok=True)
pd.set_option("display.width", 250)

d = pd.read_csv(OUT + "/week2/clean_table_steady.csv", parse_dates=["time"])
data = final.FinalData(d)
log = open(OUTF + "/final_model_log.txt", "w")


def say(*a):
    print(*a, flush=True)
    print(*a, file=log, flush=True)


guava = np.where(data.fruit == "Guava")[0]
mango = np.where(data.fruit == "Mango")[0]
both = np.arange(len(d))


def all_jobs(splits):
    jobs = final.per_fruit_jobs("Guava", guava, splits(data, guava))
    jobs += final.per_fruit_jobs("Mango", mango, splits(data, mango))
    jobs += final.single_jobs(both, splits(data, both))
    return jobs


say("running 5 folds x 3 ...")
P, picks = final.add_auto(final.run(data, all_jobs(final.cv_splits)))
say("running new day ...")
N, picks_day = final.add_auto(final.run(data, all_jobs(final.day_splits)))
P.drop(columns="inner_mse").to_csv(OUTF + "/final_model_predictions.csv", index=False)
N.drop(columns="inner_mse").to_csv(OUTF + "/final_model_predictions_new_day.csv", index=False)

# ---------------- table with all the references, 5 folds and new day
T = final.table(P)
TN = final.table(N)
keys = ["group", "model", "input", "scope"]
T = T.merge(TN[keys + ["RMSE", "R2 vs overall avg", "R2 vs fruit avg"]], on=keys, suffixes=("", " new day"))
T.to_csv(OUTF + "/final_model_summary.csv", index=False)
say("\n== RMSE / MAE / R2; R2 vs a reference = 1 - (RMSE / reference RMSE)^2; new day = leave one date out")
for scope in final.SCOPES:
    say("\n-- " + scope)
    say(T[T["scope"] == scope].drop(columns="scope").to_string(index=False))

# ---------------- per variety
V = final.per_variety(P)
V.to_csv(OUTF + "/final_model_per_variety.csv", index=False)
say("\n== per variety (R2 inside the variety; fewer than 10 fruits = uncertain)")
show = V[V["model"].isin(["variety mean", "PLS", "AUTO no variety", "AUTO + variety", "Ridge"])]
say(show.sort_values(["variety", "model", "input"]).to_string(index=False))

# ---------------- what AUTO picked, PLS components, two-stage fruit accuracy
say("\n== AUTO picks (5 folds x 3)")
for name in picks:
    say(name, picks[name])
say("== AUTO picks (new day)")
for name in picks_day:
    say(name, picks_day[name])
pls = P[(P["model"] == "PLS") & (P["unit"] != "Both")].drop_duplicates(["unit", "features", "repeat", "fold"])
say("== PLS components picked:", pls.groupby(["unit", "features"])["params"].value_counts().to_dict())
ts = P[P["model"] == final.TWO_STAGE].drop_duplicates(["repeat", "fold"])["params"]
say("== two-stage, fruit type correct per fold:", ts.str.slice(14).astype(float).mean().round(3))

# ---------------- diagnostics figure for the final model (mean of the 3 repeats)
F = final.design(P, "AUTO no variety", "A(W)").groupby(final.INFO, as_index=False)["pred"].mean()
F["res"] = F["pred"] - F["brix"]
plots.plot_diagnostics(F, "report/figures/final_diagnostics.png")
say("\nfigure saved: report/figures/final_diagnostics.png")
log.close()
