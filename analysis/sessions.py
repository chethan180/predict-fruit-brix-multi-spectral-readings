# log raw vs A(W). A(W) = log10(W) - log10(I): every scan that uses the same white scan W gets the same log10(W)
# added, so inside one white-reference session the two carry the same information; they differ only between sessions
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def centre(X, groups):
    # subtract the mean of every group (here: every white-reference session)
    X = X.copy()
    for s in np.unique(groups):
        X[groups == s] -= X[groups == s].mean(axis=0)
    return X


def variety_from_spectrum(X, v, g):
    # predicted variety of every scan from the spectrum alone (logistic regression, 5 folds by physical fruit)
    pred = np.empty(len(v), dtype=object)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, v, g):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(X[tr], v[tr])
        pred[te] = clf.predict(X[te])
    return pred
