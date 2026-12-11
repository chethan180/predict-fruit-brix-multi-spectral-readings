# midterm: does the week 2 device correction help the final setup (one model per fruit, NO variety input)?
#   none = no correction | PDS = device 2 -> device 1, each wavelength from its neighbours | DS = from all wavelengths
# the correction is learned only from fruit sides scanned on both devices (training part only, never uses Brix);
# mango has no double scans, so it uses the guava pairs (as in week 2). PDS / DS settings are picked by an inner
# grouped CV on the training part only. Inputs: A(W) and log raw.
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.config import CH, OUT
from models.baselines import MeanModel
from preprocessing.transfer import device_pairs, pair_ids, transfer_step

warnings.filterwarnings("ignore")
OUTF = OUT + "/final"
os.makedirs(OUTF, exist_ok=True)
pd.set_option("display.width", 250)

d = pd.read_csv(OUT + "/week2/clean_table_steady.csv", parse_dates=["time"]).reset_index(drop=True)
y = d["brix"].values.astype(float)
g = np.array(d["phys_id"].tolist())
v = np.array(d["variety"].tolist())
fruit = np.array(d["fruit_type"].tolist())
date = np.array(d["time"].dt.date.astype(str).tolist())
dev = d["device"].values
pair = pair_ids(d)
FEAT = {}
FEAT["A(W)"] = d[["AW_" + c for c in CH]].values
FEAT["log raw"] = np.log10(d[["raw_" + c for c in CH]].values)
log = open(OUTF + "/final_transfer_no_variety_log.txt", "w")


def say(*a):
    print(*a, flush=True)
    print(*a, file=log, flush=True)


# guava pairs in each input: the fallback for mango
guava = fruit == "Guava"
DEFAULT = {}
for inp in FEAT:
    DEFAULT[inp] = device_pairs(FEAT[inp][guava], dev[guava], pair[guava])


def make_model(name):
    if name == "Ridge":
        return RidgeCV(alphas=np.logspace(-3, 3, 13))
    return ExtraTreesRegressor(300, min_samples_leaf=3, random_state=0, n_jobs=1)


def fit_predict(model, tname, inp, rows, tr, te):
    warnings.filterwarnings("ignore")
    X = np.column_stack([FEAT[inp][rows], dev[rows], pair[rows]])
    t, grid = transfer_step(tname, DEFAULT[inp])
    pipe = make_pipeline(t, StandardScaler(), make_model(model))
    if grid:
        pipe = GridSearchCV(pipe, grid, cv=GroupKFold(5), scoring="neg_mean_squared_error")
        pipe.fit(X[tr], y[rows][tr], groups=g[rows][tr])
    else:
        pipe.fit(X[tr], y[rows][tr])
    return np.ravel(pipe.predict(X[te]))


COMBOS = []
for model in ["Extra trees", "Ridge"]:
    for tname in ["none", "PDS", "DS"]:
        for inp in FEAT:
            COMBOS.append((model, tname, inp))
REFS = ["fruit avg", "variety avg", "overall avg"]


def run(splits):
    # one prediction per scan for every (combo, repeat)
    tasks = []
    for rep, rows, tr, te in splits:
        for c in COMBOS:
            tasks.append((rep, c, rows, tr, te))
    out = Parallel(n_jobs=-1)(delayed(fit_predict)(c[0], c[1], c[2], rows, tr, te) for rep, c, rows, tr, te in tasks)
    P = {}
    for i in range(len(tasks)):
        rep, c, rows, tr, te = tasks[i]
        if c + (rep,) not in P:
            P[c + (rep,)] = np.full(len(d), np.nan)
        P[c + (rep,)][rows[te]] = out[i]
    return P


def references(splits, overall_splits):
    # no-spectrum averages on the same folds: fruit and variety average per fruit, overall average over both fruits
    R = {}
    for rep, rows, tr, te in splits:
        for name in ["fruit avg", "variety avg"]:
            if (name, rep) not in R:
                R[(name, rep)] = np.full(len(d), np.nan)
            m = MeanModel(name == "variety avg")
            m.fit(y[rows][tr], v[rows][tr])
            R[(name, rep)][rows[te]] = m.predict(v[rows][te])
    for rep, rows, tr, te in overall_splits:
        if ("overall avg", rep) not in R:
            R[("overall avg", rep)] = np.full(len(d), np.nan)
        R[("overall avg", rep)][rows[te]] = y[rows][tr].mean()
    return R


def rmse(p, k):
    return np.sqrt(((p[k] - y[k]) ** 2).mean())


def mean_rmse(P, key, k, reps):
    # RMSE of every repeat, then the average
    out = []
    for rep in range(reps):
        out.append(rmse(P[key + (rep,)], k))
    return np.mean(out)


# 5 folds by fruit x 3 repeats (same folds as the final model) and new day (leave one date out)
cv = []
cv_all = []
for rep in range(3):
    for f in ["Guava", "Mango"]:
        rows = np.where(fruit == f)[0]
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(rows, v[rows], g[rows]):
            cv.append((rep, rows, tr, te))
    rows = np.arange(len(d))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(rows, v, g):
        cv_all.append((rep, rows, tr, te))
day = []
for f in ["Guava", "Mango"]:
    rows = np.where(fruit == f)[0]
    for tr, te in LeaveOneGroupOut().split(rows, groups=date[rows]):
        day.append((0, rows, tr, te))
day_all = []
rows = np.arange(len(d))
for tr, te in LeaveOneGroupOut().split(rows, groups=date):
    day_all.append((0, rows, tr, te))

TESTS = [("5-fold CV", run(cv), references(cv, cv_all), 3), ("new day", run(day), references(day, day_all), 1)]
SCOPES = [("both fruits", np.ones(len(d), bool)), ("guava model", guava), ("mango model", ~guava)]
rows = []
for scope, k in SCOPES:
    for test, P, R, reps in TESTS:
        ref = {}
        for name in REFS:
            ref[name] = mean_rmse(R, (name,), k, reps)
        for model, tname, inp in COMBOS:
            e = mean_rmse(P, (model, tname, inp), k, reps)
            row = [scope, test, model, inp, tname, e]
            for name in ["fruit avg", "overall avg", "variety avg"]:
                row += [ref[name], 1 - (e / ref[name]) ** 2]
            rows.append(row)
T = pd.DataFrame(rows, columns=["scope", "test", "model", "input", "device correction", "RMSE",
                                "fruit avg RMSE", "R2 vs fruit avg", "overall avg RMSE", "R2 vs overall avg",
                                "variety avg RMSE", "R2 vs variety avg"]).round(3)
T.to_csv(OUTF + "/final_transfer_no_variety.csv", index=False)
say("two models (one per fruit), no variety. 5-fold CV = 5 folds by fruit x 3 repeats; new day = leave one date out")
say("R2 vs a reference = 1 - (RMSE / reference RMSE)^2")
for scope, k in SCOPES:
    for test, P, R, reps in TESTS:
        q = T[(T["scope"] == scope) & (T["test"] == test)]
        say("\n== %s, %s" % (scope, test))
        say(q.drop(columns=["scope", "test"]).to_string(index=False))
log.close()
