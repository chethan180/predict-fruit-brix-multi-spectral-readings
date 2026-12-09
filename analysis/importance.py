# SHAP: which inputs drive the extra trees predictions (a tree model, so TreeExplainer is exact and fast)
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor


def extra_trees(n):
    return ExtraTreesRegressor(n, min_samples_leaf=3, random_state=0, n_jobs=-1)


def oof_shap(X, y, splits, n_trees=200):
    # SHAP values of every row from the model that did NOT train on it, and the out-of-fold predictions
    S = np.zeros(X.shape)
    pred = np.zeros(len(y))
    for tr, te in splits:
        m = extra_trees(n_trees).fit(X[tr], y[tr])
        S[te] = shap.TreeExplainer(m).shap_values(X[te])
        pred[te] = m.predict(X[te])
    return S, pred


def direction(X, S):
    # rank r of each input against its SHAP value: > 0 = a higher input gives a higher prediction
    out = np.zeros(X.shape[1])
    for k in range(X.shape[1]):
        out[k] = stats.spearmanr(X[:, k], S[:, k])[0]
    return out


def eta2(p, variety):
    # share of the prediction spread that is just "which variety"
    pv = pd.Series(p).groupby(variety).transform("mean").values
    return ((pv - p.mean()) ** 2).sum() / ((p - p.mean()) ** 2).sum()


def variety_gap(a, b, col):
    # difference of two varieties at one input, in pooled SDs
    sd = np.sqrt((a[col].var() + b[col].var()) / 2)
    return (a[col].mean() - b[col].mean()) / sd
