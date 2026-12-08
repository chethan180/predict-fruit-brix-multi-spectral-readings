import numpy as np
import pandas as pd


def fruit_means(b, pid):
    # average Brix of each physical fruit, and how far each side is from its fruit average
    means = pd.Series(b).groupby(pid).mean()
    offset = b - pd.Series(pid).map(means).values
    return means, offset


def shuffle_between_fruits(b, pid, rng):
    # gives every fruit the Brix of another, random fruit; each side keeps its offset from the fruit average,
    # so the 2 sides of one fruit still move together (what chance looks like for grouped data)
    means, offset = fruit_means(b, pid)
    new = dict(zip(means.index, rng.permutation(means.values)))
    out = np.zeros(len(b))
    for i in range(len(b)):
        out[i] = new[pid[i]] + offset[i]
    return out
