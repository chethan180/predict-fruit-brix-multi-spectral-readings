# the final model: 10 models, one model per fruit (or one for both fruits), AUTO picked inside each training part
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from models.baselines import MeanModel
from models.features import make_features
from models.registry import MODELS

KEEP = ["PLS", "PCR", "Ridge", "Lasso", "k nearest neighbours", "SVR rbf", "Gaussian process",
        "Random forest", "Extra trees", "Gradient boosting"]
KINDS = ["A(W)", "A(W)+variety"]
TWO_STAGE = "two-stage (logistic + PLS)"
INFO = ["fruit_type", "variety", "file", "fruit_id", "phys_id", "device", "date", "session", "brix"]


class FinalData:
    # the cleaned table as arrays, so a job only needs the row numbers
    def __init__(self, d):
        d = d.reset_index(drop=True)
        d["date"] = d["time"].dt.date.astype(str)
        d["session"] = d["white_ref"].astype(str).str.slice(11, 16) + " d" + d["device"].astype(str)
        self.d = d
        self.y = d["brix"].values.astype(float)
        self.g = np.array(d["phys_id"].tolist())
        self.v = np.array(d["variety"].tolist())
        self.fruit = np.array(d["fruit_type"].tolist())
        self.date = np.array(d["date"].tolist())
        self.X = {}
        for kind in KINDS:
            self.X[kind] = make_features(d, kind)


def grid_fit(name, X, y, g, tr, te):
    # one model, settings picked by an inner GroupKFold(5) on the training part only
    family, build, grid = MODELS[name]
    search = GridSearchCV(build(), grid, cv=GroupKFold(5), scoring="neg_mean_squared_error")
    search.fit(X[tr], y[tr], groups=g[tr])
    params = []
    for k in search.best_params_:
        params.append("%s=%s" % (k.split("__")[-1], search.best_params_[k]))
    return np.ravel(search.predict(X[te])), float(-search.best_score_), ", ".join(params)


def two_stage(data, rows, tr, te):
    # spectrum only: P(mango) from a logistic classifier, then the guava and the mango PLS, mixed by that probability
    X = data.X["A(W)"][rows]
    y = data.y[rows]
    g = data.g[rows]
    is_mango = (data.fruit[rows] == "Mango").astype(int)
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, max_iter=3000)).fit(X[tr], is_mango[tr])
    pm = clf.predict_proba(X[te])[:, 1]
    out = []
    for f in [0, 1]:
        part = tr[is_mango[tr] == f]
        out.append(grid_fit("PLS", X, y, g, part, te)[0])
    correct = np.mean((pm >= 0.5) == is_mango[te])
    return (1 - pm) * out[0] + pm * out[1], np.nan, "fruit correct %.3f" % correct


def run_job(data, job):
    warnings.filterwarnings("ignore")
    unit, rep, fold, name, kind, rows, tr, te = job
    y = data.y[rows]
    if name == TWO_STAGE:
        return two_stage(data, rows, tr, te)
    if name == "overall mean":
        return np.full(len(te), y[tr].mean()), np.nan, ""
    if name in ["fruit-type mean", "variety mean"]:
        v = data.v[rows]
        m = MeanModel(name == "variety mean")
        m.fit(y[tr], v[tr])
        return m.predict(v[te]), np.nan, ""
    return grid_fit(name, data.X[kind][rows], y, data.g[rows], tr, te)


def cv_splits(data, rows):
    # 5 folds grouped by physical fruit, stratified by variety, 3 repeats
    out = []
    for rep in range(3):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=rep)
        fold = 0
        for tr, te in cv.split(rows, data.v[rows], data.g[rows]):
            assert not set(data.g[rows][tr]) & set(data.g[rows][te])     # no fruit in both parts
            out.append((rep, fold, tr, te))
            fold += 1
    return out


def day_splits(data, rows):
    # new collection day: train on all dates but one, test on that date
    out = []
    fold = 0
    for tr, te in LeaveOneGroupOut().split(rows, groups=data.date[rows]):
        out.append((0, fold, tr, te))
        fold += 1
    return out


def per_fruit_jobs(unit, rows, splits):
    jobs = []
    for rep, fold, tr, te in splits:
        for name in ["fruit-type mean", "variety mean"]:
            jobs.append((unit, rep, fold, name, "-", rows, tr, te))
        for name in KEEP:
            for kind in KINDS:
                jobs.append((unit, rep, fold, name, kind, rows, tr, te))
    return jobs


def single_jobs(rows, splits):
    # one model for both fruits, no fruit and no variety as input
    jobs = []
    for rep, fold, tr, te in splits:
        jobs.append(("Both", rep, fold, "overall mean", "-", rows, tr, te))
        jobs.append(("Both", rep, fold, TWO_STAGE, "A(W)", rows, tr, te))
        for name in KEEP:
            jobs.append(("Both", rep, fold, name, "A(W)", rows, tr, te))
    return jobs


def run(data, jobs):
    out = Parallel(n_jobs=-1)(delayed(run_job)(data, job) for job in jobs)
    parts = []
    for i in range(len(jobs)):
        unit, rep, fold, name, kind, rows, tr, te = jobs[i]
        p = data.d.iloc[rows[te]][INFO].copy()
        p["unit"] = unit
        p["repeat"] = rep
        p["fold"] = fold
        p["model"] = name
        p["features"] = kind
        p["pred"] = out[i][0]
        p["inner_mse"] = out[i][1]
        p["params"] = out[i][2]
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def auto_pick(P, name, kind):
    # in every outer fold take the model with the lowest INNER error, so the test fold is never used
    cand = P[(P["features"] == kind) & P["model"].isin(KEEP)]
    keys = ["unit", "repeat", "fold"]
    best = cand.groupby(keys + ["model", "features"])["inner_mse"].first().reset_index()
    best = best.loc[best.groupby(keys)["inner_mse"].idxmin()]
    chosen = cand.merge(best[keys + ["model", "features"]])
    chosen["model"] = name
    return chosen, best


def add_auto(P):
    picks = {}
    parts = [P]
    for name, kind in [("AUTO no variety", "A(W)"), ("AUTO + variety", "A(W)+variety")]:
        chosen, best = auto_pick(P, name, kind)
        parts.append(chosen)
        for unit, b in best.groupby("unit"):
            picks[name + ", " + unit] = b["model"].value_counts().to_dict()
    return pd.concat(parts, ignore_index=True), picks


# ---------------- scores
SCOPES = ["Both fruits", "Guava", "Mango"]
ROWS = [("Baseline (no spectrum)", "overall mean", "single"),
        ("Baseline (no spectrum)", "fruit-type mean", "-"),
        ("Baseline (no spectrum)", "variety mean", "-")]
for m in KEEP + ["AUTO no variety"]:
    ROWS.append(("Per fruit, no variety", m, "A(W)"))
for m in KEEP + ["AUTO + variety"]:
    ROWS.append(("Per fruit, + variety", m, "A(W)+variety"))
for m in ["AUTO no variety", TWO_STAGE]:
    ROWS.append(("Single model, no input", m, "single"))


def rmse_mae_r2(x):
    # per repeat, then the mean over the repeats
    out = []
    for rep, q in x.groupby("repeat"):
        e = q["pred"] - q["brix"]
        r2 = 1 - (e ** 2).sum() / ((q["brix"] - q["brix"].mean()) ** 2).sum()
        out.append([np.sqrt((e ** 2).mean()), e.abs().mean(), r2])
    return np.mean(out, axis=0)


def design(P, model, features):
    # per fruit = guava rows from the guava model + mango rows from the mango model; single = the "Both" unit
    if features == "single" or model in ["overall mean", TWO_STAGE]:
        return P[(P["unit"] == "Both") & (P["model"] == model)]
    return P[(P["unit"] != "Both") & (P["model"] == model) & (P["features"] == features)]


def table(P):
    # R2 vs a reference = 1 - (RMSE / reference RMSE)^2
    rows = []
    for group, model, feat in ROWS:
        x = design(P, model, feat)
        for scope in SCOPES:
            q = x
            if scope != "Both fruits":
                q = x[x["fruit_type"] == scope]
            rmse, mae, r2 = rmse_mae_r2(q)
            rows.append([group, model, feat, scope, rmse, mae, r2])
    T = pd.DataFrame(rows, columns=["group", "model", "input", "scope", "RMSE", "MAE", "R2 (test mean)"])
    for scope in SCOPES:
        k = T["scope"] == scope
        ref_all = T[(T["model"] == "overall mean") & k]["RMSE"].iloc[0]
        ref_fruit = T[(T["model"] == "fruit-type mean") & k]["RMSE"].iloc[0]
        T.loc[k, "R2 vs overall avg"] = 1 - (T.loc[k, "RMSE"] / ref_all) ** 2
        T.loc[k, "R2 vs fruit avg"] = 1 - (T.loc[k, "RMSE"] / ref_fruit) ** 2
    return T.round(3)


def per_variety(P):
    # per fruit models and the baselines, R2 inside each variety; fewer than 10 fruits = uncertain
    rows = []
    for group, model, feat in ROWS:
        if group.startswith("Single") or model == "overall mean":
            continue
        x = design(P, model, feat)
        for v, q in x.groupby("variety"):
            rmse, mae, r2 = rmse_mae_r2(q)
            rows.append([model, feat, v, q["phys_id"].nunique(), len(q) // 3, rmse, mae, r2])
    V = pd.DataFrame(rows, columns=["model", "input", "variety", "fruits", "scans", "RMSE", "MAE", "R2 inside variety"])
    V = V.round(3)
    V["uncertain"] = V["fruits"] < 10
    return V
