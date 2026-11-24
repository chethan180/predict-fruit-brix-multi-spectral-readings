import os
import numpy as np
import pandas as pd

from data.config import CH
from analysis.readings import average_readings

np.seterr(all="ignore")


class ReferenceMatcher:
    def __init__(self, loader):
        self.refs = []
        for kind, path in loader.reference_files():
            df = loader.read(path)
            ref = {}
            ref["kind"] = kind
            ref["file"] = os.path.basename(path)
            ref["time"] = pd.to_datetime(df["received_at"]).min()
            ref["device"] = df["device_id"].iloc[0]
            ref["channel"] = df["channel_id"].iloc[0]
            ref["avg"] = average_readings(df)
            self.refs.append(ref)

    def find(self, kind, device, channel, time):
        # latest scan of this kind on the same device + channel, taken before the sample
        best = None
        for ref in self.refs:
            if ref["kind"] == kind and ref["device"] == device and ref["channel"] == channel and ref["time"] <= time:
                if best is None or ref["time"] > best["time"]:
                    best = ref
        return best


def absorbance(I, W):
    # A(W) = -log10(I / W), NaN when not defined
    A = {}
    for c in CH:
        if I[c] > 0 and W[c] > 0:
            A[c] = -np.log10(I[c] / W[c])
        else:
            A[c] = np.nan
    return A


def dark_absorbance(I, W, D):
    # A(D,W) = -log10((I - D) / (W - D)), only when both differences are positive
    A = {}
    for c in CH:
        if I[c] - D[c] > 0 and W[c] - D[c] > 0:
            A[c] = -np.log10((I[c] - D[c]) / (W[c] - D[c]))
        else:
            A[c] = np.nan
    return A
