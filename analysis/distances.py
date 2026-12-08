# how far apart two spectra are: RMS difference of the 18 A(W) values, in mAbs (1 mAbs = 0.001 absorbance)
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis.chance import shuffle_between_fruits
from data.config import CH

AW = ["AW_" + c for c in CH]


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))


class PairDistances:
    # every pair of files inside one group (one variety on one device)
    def __init__(self, x):
        self.X = x[AW].values
        self.b = x["brix"].values.astype(float)
        self.pid = x["phys_id"].astype(str).to_numpy(dtype=str)
        self.D = squareform(pdist(self.X)) / np.sqrt(18) * 1000
        self.B = np.abs(self.b[:, None] - self.b[None, :])
        upper = np.triu(np.ones(self.D.shape, dtype=bool), 1)
        same = self.pid[:, None] == self.pid[None, :]
        self.same = upper & same          # the 2 sides of one fruit
        self.other = upper & ~same        # 2 different fruits

    def r(self, B=None):
        # correlation between spectral distance and Brix gap, over pairs of different fruits
        if B is None:
            B = self.B
        return np.corrcoef(self.D[self.other], B[self.other])[0, 1]

    def mantel(self, rng, perms):
        # p from shuffling Brix between fruits
        r = self.r()
        null = []
        for k in range(perms):
            bs = shuffle_between_fruits(self.b, self.pid, rng)
            null.append(self.r(np.abs(bs[:, None] - bs[None, :])))
        return r, (np.sum(np.abs(null) >= abs(r)) + 1) / (perms + 1)

    def side_median(self):
        return np.median(self.D[self.same])

    def big_gap(self, big):
        return self.D[self.other & (self.B >= big)]

    def auc(self, big, small):
        # can the distance tell a big-gap pair from a small-gap pair? 0.5 = coin flip
        pos = self.big_gap(big)
        neg = self.D[self.other & (self.B < small)]
        return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])

    def nearest_gap(self, b):
        # Brix gap to the most similar spectrum of ANOTHER fruit, averaged over all files
        gaps = []
        for i in range(len(b)):
            dist = np.where(self.pid != self.pid[i], self.D[i], np.inf)
            gaps.append(abs(b[i] - b[dist.argmin()]))
        return np.mean(gaps)

    def by_gap(self, edges):
        # distances of the 2 sides of one fruit, then of different fruits in each Brix-gap bin
        out = [self.D[self.same]]
        for i in range(len(edges) - 1):
            k = self.other & (self.B >= edges[i]) & (self.B < edges[i + 1])
            out.append(self.D[k])
        return out

    def within_r2(self):
        # cross-validated R2 of Ridge inside the group, folds by physical fruit, 3 repeats
        fruits = np.unique(self.pid)
        out = []
        for rep in range(3):
            pred = np.zeros(len(self.b))
            for tr, te in KFold(5, shuffle=True, random_state=rep).split(fruits):
                a = np.isin(self.pid, fruits[tr])
                t = np.isin(self.pid, fruits[te])
                pred[t] = ridge().fit(self.X[a], self.b[a]).predict(self.X[t])
            out.append(1 - ((pred - self.b) ** 2).sum() / ((self.b - self.b.mean()) ** 2).sum())
        return np.mean(out)


def side_differences(d):
    # side 1 minus side 2 of the same fruit on the same device
    rows = []
    for (pid, dev), x in d[d["subsample"].isin([1, 2])].groupby(["phys_id", "device"]):
        if len(x) == 2:
            x = x.sort_values("subsample")
            diff = x[AW].values[0] - x[AW].values[1]
            rows.append([pid, dev, x["fruit_type"].iloc[0], x["variety"].iloc[0],
                         x["brix"].iloc[0] - x["brix"].iloc[1]] + list(diff))
    F = pd.DataFrame(rows, columns=["phys_id", "device", "fruit_type", "variety", "dbrix"] + AW)
    F["mAbs apart"] = 1000 * np.sqrt((F[AW].values ** 2).mean(axis=1))
    return F


def side_link(f, rng):
    # does the spectral difference of the 2 sides follow their Brix difference?
    # (this removes everything that belongs to the whole fruit: variety, size, skin colour, device, day)
    X = f[AW].values
    y = f["dbrix"].values
    g = f["phys_id"].values
    r = np.zeros(18)
    for k in range(18):
        r[k] = np.corrcoef(X[:, k], y)[0, 1]
    shuffles = []
    for _ in range(999):
        shuffles.append(rng.permutation(y))
    null = np.zeros(999)
    for i in range(999):
        best = 0
        for k in range(18):
            best = max(best, abs(np.corrcoef(X[:, k], shuffles[i])[0, 1]))
        null[i] = best
    p_max = (np.sum(null >= np.abs(r).max()) + 1) / 1000

    # Ridge with no intercept: swapping the 2 sides must flip the sign of the prediction
    r2s = []
    for rep in range(3):
        pred = np.zeros(len(y))
        order = rng.permutation(np.unique(g))
        fold_of = {}
        for i in range(len(order)):
            fold_of[order[i]] = i % 5
        folds = np.zeros(len(g), dtype=int)
        for i in range(len(g)):
            folds[i] = fold_of[g[i]]
        for k in range(5):
            tr = folds != k
            te = folds == k
            m = make_pipeline(StandardScaler(with_mean=False),
                              RidgeCV(alphas=np.logspace(-2, 4, 13), fit_intercept=False)).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        r2s.append(1 - ((pred - y) ** 2).sum() / (y ** 2).sum())
    k = np.abs(r).argmax()
    return k, r[k], np.quantile(null, 0.95), p_max, np.mean(r2s)
