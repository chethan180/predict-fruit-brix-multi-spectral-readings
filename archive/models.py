import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CH = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]


def get_features(d):
    F = {}
    F["raw"] = d[["raw_" + c for c in CH]].values
    F["AW"] = d[["AW_" + c for c in CH]].values
    F["ADW"] = d[["ADW_" + c for c in CH]].values
    x = F["AW"]
    F["SNV"] = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    levels = sorted(d["variety"].unique())
    onehot = np.zeros((len(d), len(levels)))
    for i in range(len(levels)):
        onehot[:, i] = d["variety"].values == levels[i]
    F["AW+var"] = np.hstack([F["AW"], onehot])
    return F


def take(F, idx):
    out = {}
    for k in F:
        out[k] = F[k][idx]
    return out


def make_pipe(kind):
    # every step is fitted on the training part only; grids are tuned by grouped inner CV
    if kind == "PLS":
        return make_pipeline(SimpleImputer(), StandardScaler(), PLSRegression(scale=False)), \
            {"plsregression__n_components": list(range(1, 13))}
    if kind == "PCR":
        return make_pipeline(SimpleImputer(), StandardScaler(), PCA(), LinearRegression()), \
            {"pca__n_components": list(range(1, 13))}
    if kind == "Ridge":
        return make_pipeline(SimpleImputer(), StandardScaler(), Ridge()), \
            {"ridge__alpha": list(np.logspace(-2, 4, 13))}
    if kind == "KRR":
        return make_pipeline(SimpleImputer(), StandardScaler(), KernelRidge(kernel="rbf")), \
            {"kernelridge__alpha": [0.01, 0.1, 1, 10], "kernelridge__gamma": [0.005, 0.02, 0.05, 0.2]}
    if kind == "RF":
        return make_pipeline(SimpleImputer(), RandomForestRegressor(300, min_samples_leaf=5, max_features=0.5,
                                                                    random_state=0)), None


class Model:
    def __init__(self, kind, feat, centre=False):
        self.kind = kind
        self.feat = feat
        self.centre = centre   # remove the variety mean from X and y, model what is left

    def shift(self, X, var):
        mx = np.zeros(X.shape)
        my = np.zeros(len(var))
        for i in range(len(var)):
            v = var[i]
            if v in self.my:
                mx[i] = self.mx[v]
                my[i] = self.my[v]
            else:
                mx[i] = self.gx
                my[i] = self.gy
        return mx, my

    def fit(self, F, y, g, var):
        X = F[self.feat]
        self.gy = y.mean()
        self.my = {}
        self.mx = {}
        for v in np.unique(var):
            self.my[v] = y[var == v].mean()
            self.mx[v] = np.nanmean(X[var == v], axis=0)
        self.gx = np.nanmean(X, axis=0)

        if self.kind in ["mean", "variety mean"]:
            return self

        if self.centre:
            mx, my = self.shift(X, var)
            X = X - mx
            y = y - my

        pipe, grid = make_pipe(self.kind)
        if grid is None:
            self.m = pipe.fit(X, y)
        else:
            self.m = GridSearchCV(pipe, grid, cv=GroupKFold(5), scoring="neg_mean_squared_error")
            self.m.fit(X, y, groups=g)
        return self

    def predict(self, F, var):
        X = F[self.feat]
        if self.kind == "mean":
            return np.full(len(var), self.gy)
        mx, my = self.shift(X, var)
        if self.kind == "variety mean":
            return my
        if self.centre:
            return np.ravel(self.m.predict(X - mx)) + my
        return np.ravel(self.m.predict(X))


MODELS = {
    "fruit-type mean": ("mean", "AW", False),
    "variety mean": ("variety mean", "AW", False),
    "PLS raw": ("PLS", "raw", False),
    "PLS A(W)": ("PLS", "AW", False),
    "PLS A(DW)": ("PLS", "ADW", False),
    "PCR A(W)": ("PCR", "AW", False),
    "Ridge A(W)": ("Ridge", "AW", False),
    "KRR SNV": ("KRR", "SNV", False),
    "RF A(W)": ("RF", "AW", False),
    "Ridge A(W) + variety": ("Ridge", "AW+var", False),
    "Ridge A(W), variety-centred": ("Ridge", "AW", True),
    "PLS SNV, variety-centred": ("PLS", "SNV", True),
}
SPECTRA = ["PLS raw", "PLS A(W)", "PLS A(DW)", "PCR A(W)", "Ridge A(W)", "KRR SNV", "RF A(W)"]
VARIETY = ["variety mean", "Ridge A(W) + variety", "Ridge A(W), variety-centred", "PLS SNV, variety-centred"]


class Auto:
    # picks one model by grouped inner CV on the training part, so the outer score stays unbiased
    def __init__(self, names):
        self.names = names

    def fit(self, F, y, g, var):
        best = None
        best_err = None
        for name in self.names:
            err = 0
            for tr, te in GroupKFold(5).split(y, y, g):
                m = make(name).fit(take(F, tr), y[tr], g[tr], var[tr])
                err += ((m.predict(take(F, te), var[te]) - y[te]) ** 2).sum()
            if best_err is None or err < best_err:
                best = name
                best_err = err
        self.choice = best
        self.m = make(best).fit(F, y, g, var)
        return self

    def predict(self, F, var):
        return self.m.predict(F, var)


def make(name):
    if name == "AUTO spectra-only":
        return Auto(SPECTRA)
    if name == "AUTO with variety":
        return Auto(VARIETY)
    kind, feat, centre = MODELS[name]
    return Model(kind, feat, centre)


def fit_one(name, F, y, g, var, tr, te):
    m = make(name).fit(take(F, tr), y[tr], g[tr], var[tr])
    return m.predict(take(F, te), var[te]), getattr(m, "choice", "")


def run_cv(d, splits, names):
    F = get_features(d)
    y = d["brix"].values
    g = d["phys_id"].values
    var = d["variety"].values
    jobs = []
    for split, tr, te in splits:
        for name in names:
            jobs.append((split, name, tr, te))
    out = Parallel(n_jobs=-1)(delayed(fit_one)(name, F, y, g, var, tr, te) for split, name, tr, te in jobs)

    parts = []
    for i in range(len(jobs)):
        split, name, tr, te = jobs[i]
        p = d.iloc[te][["fruit_type", "file", "fruit_id", "phys_id", "subsample", "variety", "device", "time",
                        "white_ref", "brix"]].copy()
        p["split"] = split
        p["model"] = name
        p["pred"] = out[i][0]
        p["chosen"] = out[i][1]
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def score(y, p):
    e = p - y
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return np.sqrt((e ** 2).mean()), np.abs(e).mean(), r2


def summary(P, by):
    rows = []
    for key, d in P.groupby(by):
        rmse, mae, r2 = score(d["brix"].values, d["pred"].values)
        rows.append(list(key) + [len(d), rmse, mae, r2])
    return pd.DataFrame(rows, columns=by + ["n", "RMSE", "MAE", "R2"])


def grouped_splits(d, col, repeats=3):
    splits = []
    for rep in range(repeats):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=rep)
        fold = 0
        for tr, te in cv.split(d, d["variety"], d[col]):
            splits.append((str(rep) + "-" + str(fold), tr, te))
            fold += 1
    return splits


if __name__ == "__main__":
    t = pd.read_csv("outputs/subsample_table.csv", parse_dates=["time"])
    t = t[t["qc_exclude"] == False].reset_index(drop=True)
    names = list(MODELS) + ["AUTO spectra-only", "AUTO with variety"]

    # main experiment: 5 outer folds x 3 repeats, grouped by physical fruit, per fruit type
    preds = []
    for fruit in ["Guava", "Mango"]:
        d = t[t["fruit_type"] == fruit].reset_index(drop=True)
        preds.append(run_cv(d, grouped_splits(d, "phys_id"), names))
    P = pd.concat(preds, ignore_index=True)
    P["repeat"] = P["split"].str[0].astype(int)
    P["fold"] = P["split"].str[2].astype(int)
    P["residual"] = P["pred"] - P["brix"]
    P.drop(columns="split").to_csv("outputs/heldout_predictions.csv", index=False)

    # metrics for each repeat, then mean over the 3 repeats
    a = summary(P, ["fruit_type", "model", "repeat"])
    a["scope"] = "all"
    b = summary(P, ["fruit_type", "variety", "model", "repeat"]).rename(columns={"variety": "scope"})
    R = pd.concat([a, b]).groupby(["fruit_type", "scope", "model"]).agg(
        n=("n", "first"), RMSE=("RMSE", "mean"), RMSE_sd=("RMSE", "std"), MAE=("MAE", "mean"),
        R2=("R2", "mean")).reset_index().sort_values(["fruit_type", "scope", "RMSE"])
    R.round(3).to_csv("outputs/results.csv", index=False)
    print(R.round(3).to_string(index=False))
    picks = P[P["chosen"] != ""].drop_duplicates(["fruit_type", "model", "split"])
    print(picks.groupby(["fruit_type", "model"])["chosen"].value_counts())

    # robustness: wrong grouping, new collection day, other device
    rob = []
    test = ["variety mean", "PLS A(W)", "Ridge A(W)", "PLS SNV, variety-centred"]
    for fruit in ["Guava", "Mango"]:
        d = t[t["fruit_type"] == fruit].reset_index(drop=True)

        for setting, col in [("physical fruit groups", "phys_id"), ("filename fruit id groups", "fruit_id")]:
            s = summary(run_cv(d, grouped_splits(d, col), test), ["model"])
            s["test"] = "grouping"
            s["setting"] = setting
            s["fruit_type"] = fruit
            rob.append(s)

        splits = []
        for rep in range(3):
            fold = 0
            for tr, te in KFold(5, shuffle=True, random_state=rep).split(d):
                splits.append((str(rep) + "-" + str(fold), tr, te))
                fold += 1
        s = summary(run_cv(d, splits, test), ["model"])
        s["test"] = "grouping"
        s["setting"] = "no groups"
        s["fruit_type"] = fruit
        rob.append(s)

        date = d["time"].dt.date.astype(str).values
        splits = []
        for tr, te in LeaveOneGroupOut().split(d, groups=date):
            splits.append((date[te[0]], tr, te))
        s = summary(run_cv(d, splits, test), ["model"])
        s["test"] = "new day"
        s["setting"] = "leave one date out"
        s["fruit_type"] = fruit
        rob.append(s)

    d = t[t["fruit_type"] == "Guava"].reset_index(drop=True)
    dev = d["device"].values
    for a_dev, b_dev in [(1, 1), (2, 2), (1, 2), (2, 1)]:
        splits = []
        for split, tr, te in grouped_splits(d, "phys_id"):
            splits.append((split, tr[dev[tr] == a_dev], te[dev[te] == b_dev]))
        s = summary(run_cv(d, splits, test), ["model"])
        s["test"] = "device"
        s["setting"] = "train dev " + str(a_dev) + ", test dev " + str(b_dev)
        s["fruit_type"] = "Guava"
        rob.append(s)

    rob = pd.concat(rob)[["test", "fruit_type", "setting", "model", "RMSE", "R2"]].round(3)
    rob.to_csv("outputs/robustness.csv", index=False)
    print(rob.to_string(index=False))
