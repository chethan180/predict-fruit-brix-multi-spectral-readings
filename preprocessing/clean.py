import numpy as np
import pandas as pd

from data.config import CH
from analysis.readings import average_readings, cv_readings
from analysis.references import absorbance

JUMP = 0.02         # median change between two neighbour readings, in log10 (about 5%)
MIN_READINGS = 10


def steady_readings(df):
    # cut the readings where they jump and keep the longest steady block
    x = np.log10(df[CH].clip(lower=1).values)
    blocks = []
    start = 0
    for i in range(1, len(x)):
        if np.median(np.abs(x[i] - x[i - 1])) > JUMP:
            blocks.append((start, i))
            start = i
    blocks.append((start, len(x)))
    best = blocks[0]
    for b in blocks:
        if b[1] - b[0] >= best[1] - best[0]:   # on a tie keep the later one (sensor has settled)
            best = b
    return df.iloc[best[0]:best[1]]


class Cleaner:
    def __init__(self, table, loader, matcher):
        self.t = table
        self.loader = loader
        self.matcher = matcher
        self.paths = {}
        for fruit, path in loader.fruit_files():
            self.paths[path.split("/")[-1]] = path
        self.log = []

    def recompute(self, row, df, white):
        I = average_readings(df)
        A = absorbance(I, white["avg"])
        for c in CH:
            row["raw_" + c] = I[c]
            row["AW_" + c] = A[c]
        return row

    def find_white(self, name):
        for ref in self.matcher.refs:
            if ref["file"] == name:
                return ref

    def nearest_white(self, row):
        # for a file with no earlier white: the closest one from the same device (it is a later one)
        best = None
        for ref in self.matcher.refs:
            if ref["kind"] == "white" and ref["device"] == row["device"] and ref["channel"] == row["channel"]:
                if best is None or abs(ref["time"] - row["time"]) < abs(best["time"] - row["time"]):
                    best = ref
        return best

    def build(self, unstable="steady"):
        # unstable = "drop" removes the unstable files, "steady" keeps their steady readings
        rows = []
        self.log = []
        for i in range(len(self.t)):
            row = self.t.iloc[i].to_dict()
            if row["white_tile"] or row["low_gain"]:
                continue
            row["repaired"] = ""
            if row["noisy"]:
                if unstable == "drop":
                    continue
                df = steady_readings(self.loader.read(self.paths[row["file"]]))
                cv = float(pd.Series(cv_readings(df)).median())
                if len(df) < MIN_READINGS or cv > 5:
                    continue
                row = self.recompute(row, df, self.find_white(row["white_ref"]))
                row["repaired"] = "steady readings"
                self.log.append((row["file"], "kept %d of 30 readings, CV now %.2f%%" % (len(df), cv)))
            if row["no_white_ref"]:
                df = self.loader.read(self.paths[row["file"]])
                n_all = len(df)
                df = df[(df[CH] > 0).all(axis=1)]        # drop readings with a zero channel
                white = self.nearest_white(row)
                row = self.recompute(row, df, white)
                gap = (white["time"] - row["time"]).total_seconds() / 3600
                row["white_ref"] = white["file"]
                row["repaired"] = "later white"
                self.log.append((row["file"], "kept %d of %d readings, used white taken %.0f h later"
                                 % (len(df), n_all, gap)))
            rows.append(row)
        return pd.DataFrame(rows).reset_index(drop=True)
