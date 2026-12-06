import numpy as np

from data.config import CH

FEATURES = ["raw", "A(W)", "SNV", "A(W)+variety"]


def make_features(d, kind):
    if kind == "raw":
        return d[["raw_" + c for c in CH]].values.astype(float)
    X = d[["AW_" + c for c in CH]].values.astype(float)
    if kind.startswith("SNV"):
        # each spectrum: subtract its own mean, divide by its own sd (keeps only the shape)
        X = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
    if kind.startswith("centred"):
        # each spectrum: subtract its own mean only (removes an overall up/down shift)
        X = X - X.mean(axis=1, keepdims=True)
    if kind.endswith("+variety"):
        levels = sorted(d["variety"].unique())
        onehot = np.zeros((len(d), len(levels)))
        for i in range(len(levels)):
            onehot[:, i] = d["variety"].values == levels[i]
        X = np.hstack([X, onehot])
    return X
