import numpy as np


class MeanModel:
    # predicts the training average, of the fruit type or of the variety
    def __init__(self, by_variety):
        self.by_variety = by_variety

    def fit(self, y, variety):
        self.mean = y.mean()
        self.means = {}
        for v in np.unique(variety):
            self.means[v] = y[variety == v].mean()

    def predict(self, variety):
        out = np.full(len(variety), self.mean)
        if self.by_variety:
            for i in range(len(variety)):
                if variety[i] in self.means:
                    out[i] = self.means[variety[i]]
        return out


def variety_mean(y, v, tr, te):
    # average brix of each variety in the training rows (unknown variety -> overall average)
    out = np.full(len(te), y[tr].mean())
    for i in range(len(te)):
        same = v[tr] == v[te][i]
        if same.sum() > 0:
            out[i] = y[tr][same].mean()
    return out
