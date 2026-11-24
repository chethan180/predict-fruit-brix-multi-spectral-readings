# functions on the ~30 readings inside one file
import numpy as np

from data.config import CH


def average_readings(df):
    avg = {}
    for c in CH:
        avg[c] = df[c].mean()
    return avg


def std_readings(df):
    sd = {}
    for c in CH:
        sd[c] = df[c].std()
    return sd


def cv_readings(df):
    # standard deviation as % of the average, so channels with big and small counts can be compared
    cv = {}
    for c in CH:
        cv[c] = df[c].std() / df[c].mean() * 100
    return cv


def max_jump(df):
    # biggest change between two readings next to each other, as a ratio (1 = no change)
    best = 1.0
    for c in CH:
        x = df[c].values
        for i in range(1, len(x)):
            if x[i] > 0 and x[i - 1] > 0:
                r = max(x[i], x[i - 1]) / min(x[i], x[i - 1])
                if r > best:
                    best = r
    return best


def count_zeros(df):
    return int((df[CH] == 0).sum().sum())


def count_missing(df):
    return int(df[CH].isna().sum().sum())
