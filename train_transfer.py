# device correction: PDS / DS learned from the fruit sides scanned on both devices,
# compared with no correction and with giving the model the device as an input
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.config import CH, OUT
from models.baselines import variety_mean
from models.validation import scores
from preprocessing.transfer import DeviceInput, PDSTransfer, apply_pds, device_pairs, fit_pds, inputs, pair_ids

OUT2 = OUT + "/week2"
os.makedirs(OUT2, exist_ok=True)

d = pd.read_csv(OUT2 + "/clean_table_steady.csv", parse_dates=["time"])
g = d[d["fruit_type"] == "Guava"]
GA, GB = device_pairs(g[["AW_" + c for c in CH]].values, g["device"].values, pair_ids(g))   # guava pairs

MODELS = {"Ridge": (lambda: Ridge(), {"ridge__alpha": list(np.logspace(-3, 3, 7))}),
          "Extra trees": (lambda: ExtraTreesRegressor(200, min_samples_leaf=3, random_state=0), {})}
TRANSFER = {"none": (lambda: DeviceInput("none"), {}),
            "device as input": (lambda: DeviceInput("offset"), {}),
            "device x wavelength": (lambda: DeviceInput("per wavelength"), {}),
            "PDS": (lambda: PDSTransfer(default=(GA, GB)),
                    {"pdstransfer__window": [1, 2], "pdstransfer__alpha": [0.01, 0.1, 1]}),
            "DS": (lambda: PDSTransfer(window=17, default=(GA, GB)), {"pdstransfer__alpha": [0.1, 1, 10]})}


def cv_splits(x):
    out = []
    for rep in range(3):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(x, x["variety"], x["phys_id"]):
            out.append((rep, tr, te))
    return out


def day_splits(x):
    date = x["time"].dt.date.astype(str).values
    return [(0, tr, te) for tr, te in LeaveOneGroupOut().split(x, groups=date)]


def transfer_check():
    # how close the two devices are on the same side after each transfer (5 folds over the pairs)
    pid = np.arange(len(GA))
    rows = []
    for name in ["none", "PDS (window 1)", "PDS (window 2)", "DS"]:
        err = np.zeros(GA.shape)
        for tr, te in GroupKFold(5).split(GA, groups=pid):
            B2 = GB[te]
            if name != "none":
                w = 17 if name == "DS" else int(name[-2])
                B2 = apply_pds(fit_pds(GA[tr], GB[tr], w, 0.1), GB[te])
            err[te] = B2 - GA[te]
        rows.append([name, np.sqrt((err ** 2).mean()) * 1000, np.abs(err.mean(axis=0)).mean() * 1000])
    return pd.DataFrame(rows, columns=["transfer", "device difference (mAbs)", "left-over shift (mAbs)"])


def fit_fold(model, transfer, X, y, grp, v, tr, te):
    warnings.filterwarnings("ignore")
    if model == "variety mean":
        return variety_mean(y, v, tr, te)
    make, grid = MODELS[model]
    tmake, tgrid = TRANSFER[transfer]
    full = dict(grid)
    full.update(tgrid)
    search = GridSearchCV(make_pipeline(tmake(), StandardScaler(), make()), full, cv=GroupKFold(5),
                          scoring="neg_mean_squared_error")
    search.fit(X[tr], y[tr], groups=grp[tr])
    return np.ravel(search.predict(X[te]))


def run(x, splits, jobs):
    X = inputs(x, True)
    y = x["brix"].values.astype(float)
    grp = x["phys_id"].values
    v = x["variety"].values
    tasks = []
    for rep, tr, te in splits:
        for model, transfer in jobs:
            tasks.append((rep, model, transfer, tr, te))
    out = Parallel(n_jobs=-1)(delayed(fit_fold)(m, t, X, y, grp, v, tr, te) for rep, m, t, tr, te in tasks)
    parts = []
    for i in range(len(tasks)):
        rep, model, transfer, tr, te = tasks[i]
        p = x.iloc[te][["fruit_type", "variety", "phys_id", "device", "brix"]].copy()
        p["repeat"] = rep
        p["model"] = model
        p["transfer"] = transfer
        p["pred"] = out[i]
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print("== how close the two devices are on the", len(GA), "guava sides scanned on both")
    print(transfer_check().round(1).to_string(index=False))

    jobs = [("variety mean", "-")]
    for m in MODELS:
        for t in TRANSFER:
            jobs.append((m, t))
    rows = []
    for fruit in ["Guava", "Mango"]:
        x = d[d["fruit_type"] == fruit].reset_index(drop=True)
        a = scores(run(x, cv_splits(x), jobs), ["fruit_type", "model", "transfer"])
        b = scores(run(x, day_splits(x), jobs), ["fruit_type", "model", "transfer"])
        a["new day RMSE"] = b["RMSE"].values
        rows.append(a)
    R = pd.concat(rows)
    R.to_csv(OUT2 + "/transfer.csv", index=False)
    print("\n== all inputs A(W) + variety; RMSE in Brix (5 folds x 3) and on a new day (leave one date out)")
    print(R[["fruit_type", "model", "transfer", "RMSE", "MAE", "R2", "new day RMSE"]].to_string(index=False))
