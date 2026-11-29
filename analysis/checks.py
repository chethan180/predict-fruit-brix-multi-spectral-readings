import numpy as np
import pandas as pd

from data.config import CH, NM


class DataChecks:
    def __init__(self, t):
        self.t = t   # one row per subsample file

    def basic(self):
        t = self.t
        out = {}
        out["files"] = len(t)
        out["rows per file"] = t["n_rows"].value_counts().to_dict()
        out["brix not constant in file"] = int((~t["brix_constant"]).sum())
        out["missing values"] = int(t["n_missing"].sum())
        out["files with a zero reading"] = int((t["n_zero"] > 0).sum())
        out["duplicate spectra"] = int(t.duplicated(subset=["raw_" + c for c in CH]).sum())
        return out

    def physical_fruits(self):
        # guava fruit N (device 1) and N+100 (device 2) are the same fruit:
        # same variety, same day and same sample_name, one id on each device. give both one id
        groups = {}
        for fid in sorted(self.t["fruit_id"].unique()):
            d = self.t[self.t["fruit_id"] == fid]
            key = (d["fruit_type"].iloc[0], d["variety"].iloc[0], str(d["time"].min().date()),
                   d["sample_name"].iloc[0])
            if key not in groups:
                groups[key] = []
            groups[key].append((fid, d["device"].iloc[0]))
        phys = {}
        for key in groups:
            ids = groups[key]
            devices = sorted([dev for fid, dev in ids])
            if len(ids) == 2 and devices == [1, 2]:
                for fid, dev in ids:
                    phys[fid] = ids[0][0]
            else:
                for fid, dev in ids:   # e.g. several mangos called "Mango" on one device: different fruits
                    phys[fid] = fid
        return phys

    def duplicate_pairs(self):
        pairs = []
        g = self.t.groupby("phys_id")["fruit_id"].unique()
        for p in g.index:
            if len(g[p]) > 1:
                a = int(g[p][0][1:])
                b = int(g[p][1][1:])
                pairs.append((g[p][0], g[p][1], abs(a - b)))
        return pairs

    def variety_counts(self):
        return self.t.groupby(["fruit_type", "variety"]).agg(
            files=("file", "size"), fruit_ids=("fruit_id", "nunique"), physical_fruits=("phys_id", "nunique"),
            brix_mean=("brix", "mean"), brix_sd=("brix", "std"), brix_min=("brix", "min"),
            brix_max=("brix", "max")).round(2)

    def reading_spread(self):
        # how much the ~30 readings inside a file differ: median CV (%) over the 18 channels
        cv = self.t["cv_median"]
        out = {}
        out["median of files"] = round(float(cv.median()), 2)
        out["90% of files below"] = round(float(cv.quantile(0.9)), 2)
        out["files over 1%"] = int((cv > 1).sum())
        out["files over 5%"] = int((cv > 5).sum())
        out["max"] = round(float(cv.max()), 1)
        out["files with a jump > 2x between two readings"] = int((self.t["max_jump"] > 2).sum())
        return out

    def white_tile(self):
        # every A(W) close to 0 -> the sensor read the white tile, not fruit
        aw = self.t[["AW_" + c for c in CH]]
        return self.t[(aw.abs() < 0.1).all(axis=1)]

    def low_gain(self):
        # ~30x darker than every other file (channel F below 500 counts)
        return self.t[self.t["raw_F"] < 500]

    def reference_gaps(self):
        t = self.t
        out = {}
        out["no white reference"] = t[t["white_ref"].isna()]["file"].tolist()
        for fruit in ["Guava", "Mango"]:
            g = t[t["fruit_type"] == fruit]["white_gap_h"]
            out[fruit + " gap hours (median, max)"] = (round(float(g.median()), 1), round(float(g.max()), 1))
        out["white refs used"] = t["white_ref"].value_counts().to_dict()
        return out

    def negative_aw(self):
        has = self.t[self.t["white_ref"].notna()]
        rows = []
        for i in range(len(CH)):
            c = CH[i]
            rows.append([c, NM[i], int((has["AW_" + c] < 0).sum()), int(has["ADW_" + c].isna().sum())])
        per_ch = pd.DataFrame(rows, columns=["channel", "nm", "AW_negative", "ADW_invalid"])
        out = {}
        out["files with any A(W) < 0"] = int((has[["AW_" + c for c in CH]] < 0).any(axis=1).sum())
        out["files with any A(D,W) invalid"] = int(has[["ADW_" + c for c in CH]].isna().any(axis=1).sum())
        out["files with a reference"] = len(has)
        return out, per_ch

    def side_differences(self):
        # brix difference between the sides of one physical fruit
        rows = []
        for v in sorted(self.t["variety"].unique()):
            d = self.t[self.t["variety"] == v].drop_duplicates(["phys_id", "subsample"])
            rng = d.groupby("phys_id")["brix"].agg(lambda s: s.max() - s.min())
            rng = rng[d.groupby("phys_id")["brix"].size() > 1]
            rows.append([v, len(rng), round(float(rng.mean()), 2), round(float(rng.max()), 2)])
        return pd.DataFrame(rows, columns=["variety", "fruits", "mean side diff", "max side diff"])

    def confounding(self):
        t = self.t
        return pd.crosstab([t["time"].dt.date.astype(str), t["device"]], t["variety"])

    def notes(self):
        return self.t["notes"].value_counts().to_dict()

    def flags(self):
        t = self.t
        f = {}
        f["no_white_ref"] = t["white_ref"].isna()
        f["white_tile"] = t.index.isin(self.white_tile().index)
        f["low_gain"] = t.index.isin(self.low_gain().index)
        f["noisy"] = t["cv_median"] > 5
        f["zero_channel"] = t["n_zero"] > 0
        f["defect_note"] = t["notes"] == "Defect"
        f["old_white_ref"] = t["white_gap_h"] > 48
        flags = pd.DataFrame(f)
        exclude = flags[["no_white_ref", "white_tile", "low_gain", "noisy", "zero_channel"]].any(axis=1)
        return flags, exclude
