# moving device 2 spectra onto device 1: PDS (piecewise direct standardisation) and DS (direct standardisation)
# the mapping is learned from fruit sides that were scanned on BOTH devices, it never uses the brix
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge

from data.config import CH

N_WAVE = 18


def pair_ids(d):
    # same physical fruit + same side = one pair id (device 1 and device 2 copies share it)
    key = d["phys_id"].astype(str) + "_" + d["subsample"].astype(str)
    return key.astype("category").cat.codes.values


def inputs(d, with_variety):
    # [18 A(W), variety one-hot ..., device, pair id]; the last 2 columns are only used by the transfer step
    X = d[["AW_" + c for c in CH]].values.astype(float)
    if with_variety:
        for v in sorted(d["variety"].unique()):
            X = np.column_stack([X, (d["variety"].values == v).astype(float)])
    return np.column_stack([X, d["device"].values, pair_ids(d)])


def device_pairs(X, device, pair):
    # rows of the same fruit side on device 1 (a) and device 2 (b)
    a = []
    b = []
    for p in np.unique(pair):
        i1 = np.where((pair == p) & (device == 1))[0]
        i2 = np.where((pair == p) & (device == 2))[0]
        if len(i1) > 0 and len(i2) > 0:
            a.append(i1[0])
            b.append(i2[0])
    return X[a], X[b]


def fit_pds(a, b, window, alpha):
    # for every wavelength j: device1[j] = ridge( device2[j-window .. j+window] )
    models = []
    for j in range(N_WAVE):
        lo = max(0, j - window)
        hi = min(N_WAVE, j + window + 1)
        m = Ridge(alpha=alpha).fit(b[:, lo:hi], a[:, j])
        models.append((lo, hi, m))
    return models


def apply_pds(models, S):
    out = np.zeros(S.shape)
    for j in range(N_WAVE):
        lo, hi, m = models[j]
        out[:, j] = m.predict(S[:, lo:hi])
    return out


class PDSTransfer(BaseEstimator, TransformerMixin):
    # window 1-2 = PDS (neighbouring wavelengths), window 17 = DS (all wavelengths)
    def __init__(self, window=1, alpha=0.1, default=None):
        self.window = window
        self.alpha = alpha
        self.default = default

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        a, b = device_pairs(X[:, :N_WAVE], X[:, -2], X[:, -1])
        if len(a) < 10:
            a, b = self.default            # mango has no double scans: use the guava pairs
        self.models_ = fit_pds(a, b, self.window, self.alpha)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        dev2 = X[:, -2] == 2
        if dev2.sum() > 0:
            X[dev2, :N_WAVE] = apply_pds(self.models_, X[dev2, :N_WAVE])
        return X[:, :-2]


class DeviceInput(BaseEstimator, TransformerMixin):
    # no transfer, the model gets the device instead:
    # "none" = no device info, "offset" = device as one input, "per wavelength" = also device x each wavelength
    def __init__(self, mode="none"):
        self.mode = mode

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        dev2 = (X[:, -2] == 2).astype(float)
        out = X[:, :-2]
        if self.mode in ["offset", "per wavelength"]:
            out = np.column_stack([out, dev2])
        if self.mode == "per wavelength":
            out = np.column_stack([out, X[:, :N_WAVE] * dev2[:, None]])
        return out


def transfer_step(name, default):
    # the device step of a pipeline and the settings the inner CV tries for it
    if name == "none":
        return DeviceInput("none"), {}
    if name == "PDS":
        return PDSTransfer(default=default), {"pdstransfer__window": [1, 2], "pdstransfer__alpha": [0.01, 0.1, 1]}
    return PDSTransfer(window=17, default=default), {"pdstransfer__alpha": [0.1, 1, 10]}
