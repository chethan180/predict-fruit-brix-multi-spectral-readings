import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold

from models.baselines import MeanModel
from models.features import make_features
from models.registry import MODELS

BASELINES = ["fruit-type mean", "variety mean"]


def fit_fold(name, kind, X, y, g, v, tr, te, models=MODELS):
    # returns test predictions and the inner CV error (on the training part only)
    warnings.filterwarnings("ignore")
    if name in BASELINES:
        err = []
        for a, b in GroupKFold(5).split(y[tr], y[tr], g[tr]):
            m = MeanModel(name == "variety mean")
            m.fit(y[tr][a], v[tr][a])
            err.append(((m.predict(v[tr][b]) - y[tr][b]) ** 2).mean())
        m = MeanModel(name == "variety mean")
        m.fit(y[tr], v[tr])
        return m.predict(v[te]), float(np.mean(err))

    family, build, grid = models[name]
    search = GridSearchCV(build(), grid, cv=GroupKFold(5), scoring="neg_mean_squared_error")
    search.fit(X[tr], y[tr], groups=g[tr])
    return np.ravel(search.predict(X[te])), float(-search.best_score_)


def job_list(features):
    jobs = [(name, "-") for name in BASELINES]
    for name in features:
        for kind in features[name]:
            jobs.append((name, kind))
    return jobs


def cross_validate(d, features, repeats=3, models=MODELS):
    # 5 folds, stratified by variety and grouped by physical fruit, repeated 3 times
    y = d["brix"].values.astype(float)
    g = d["phys_id"].values
    v = d["variety"].values
    X = {}
    for name in features:
        for kind in features[name]:
            X[kind] = make_features(d, kind)

    jobs = []
    for rep in range(repeats):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=rep)
        fold = 0
        for tr, te in cv.split(d, v, g):
            for name, kind in job_list(features):
                jobs.append((rep, fold, name, kind, tr, te))
            fold += 1

    out = Parallel(n_jobs=-1)(delayed(fit_fold)(name, kind, X.get(kind), y, g, v, tr, te, models)
                              for rep, fold, name, kind, tr, te in jobs)
    parts = []
    for i in range(len(jobs)):
        rep, fold, name, kind, tr, te = jobs[i]
        p = d.iloc[te][["fruit_type", "variety", "file", "fruit_id", "phys_id", "device", "brix", "repaired"]].copy()
        p["repeat"] = rep
        p["fold"] = fold
        p["model"] = name
        p["features"] = kind
        p["pred"] = out[i][0]
        p["inner_mse"] = out[i][1]
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def auto_select(P, name, keep):
    # in every outer fold take the model with the lowest INNER error, so the test fold is never used
    cand = P[keep]
    best = cand.groupby(["fruit_type", "repeat", "fold", "model", "features"])["inner_mse"].first().reset_index()
    best = best.loc[best.groupby(["fruit_type", "repeat", "fold"])["inner_mse"].idxmin()]
    chosen = cand.merge(best[["fruit_type", "repeat", "fold", "model", "features"]])
    picks = best["model"] + " on " + best["features"]
    chosen["model"] = name
    chosen["features"] = "auto"
    return chosen, picks


def scores(P, by):
    # RMSE, MAE and R2 for every repeat, then the average over the repeats
    rows = []
    for key, d in P.groupby(by + ["repeat"]):
        e = d["pred"] - d["brix"]
        ss = ((d["brix"] - d["brix"].mean()) ** 2).sum()
        r2 = 1 - (e ** 2).sum() / ss if ss > 0 else np.nan
        rows.append(list(key) + [len(d), d["phys_id"].nunique(), np.sqrt((e ** 2).mean()), e.abs().mean(), r2])
    R = pd.DataFrame(rows, columns=by + ["repeat", "n", "fruits", "RMSE", "MAE", "R2"])
    return R.groupby(by).agg(n=("n", "first"), fruits=("fruits", "first"), RMSE=("RMSE", "mean"),
                             RMSE_sd=("RMSE", "std"), MAE=("MAE", "mean"), R2=("R2", "mean")).reset_index().round(3)


def new_day(d, check):
    # train on all scan dates except one, test on that date: what happens on a new collection day
    y = d["brix"].values.astype(float)
    g = d["phys_id"].values
    v = d["variety"].values
    date = d["time"].dt.date.astype(str).values
    rows = []
    for name, kind in check:
        X = None if name in BASELINES else make_features(d, kind)
        splits = list(LeaveOneGroupOut().split(y, y, date))
        out = Parallel(n_jobs=-1)(delayed(fit_fold)(name, kind, X, y, g, v, tr, te) for tr, te in splits)
        pred = np.zeros(len(y))
        for i in range(len(splits)):
            pred[splits[i][1]] = out[i][0]
        rows.append([name, kind, np.sqrt(((pred - y) ** 2).mean())])
    return pd.DataFrame(rows, columns=["model", "features", "RMSE"]).round(3)
