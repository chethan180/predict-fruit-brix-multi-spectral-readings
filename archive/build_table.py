import os
import numpy as np
import pandas as pd

np.seterr(all="ignore")

ROOT = "Project_Datasets/organized_fruit_csvs"
CH = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]
NM = [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940]


def read_file(path):
    df = pd.read_csv(path)
    row = {}
    row["file"] = os.path.basename(path)
    row["n_rows"] = len(df)
    row["time"] = pd.to_datetime(df["received_at"]).min()
    row["device"] = df["device_id"].iloc[0]
    row["channel"] = df["channel_id"].iloc[0]
    row["variant_original"] = df["variant"].iloc[0]
    row["sample_name"] = df["sample_name"].iloc[0]
    row["notes"] = df["sub_sample_notes"].iloc[0]
    row["brix"] = df["brix_value"].iloc[0]
    row["brix_constant"] = df["brix_value"].nunique() == 1
    row["n_missing"] = int(df[CH].isna().sum().sum())
    row["n_zero"] = int((df[CH] == 0).sum().sum())
    row["cv_pct"] = float((df[CH].std() / df[CH].mean()).median() * 100)
    for c in CH:
        row["raw_" + c] = df[c].mean()
    return row


# white / dark scans, type taken from the filename (the metadata inside is wrong)
refs = []
for f in sorted(os.listdir(ROOT + "/reference")):
    row = read_file(ROOT + "/reference/" + f)
    row["type"] = f.split("_")[0]
    refs.append(row)
refs = pd.DataFrame(refs)


def find_ref(kind, device, channel, time):
    # latest scan of this kind on the same device + channel, taken before the sample
    best = None
    for i in range(len(refs)):
        r = refs.iloc[i]
        if r["type"] == kind and r["device"] == device and r["channel"] == channel and r["time"] <= time:
            if best is None or r["time"] > best["time"]:
                best = r
    return best


rows = []
for fruit in ["Guava", "Mango"]:
    for f in sorted(os.listdir(ROOT + "/" + fruit)):
        row = read_file(ROOT + "/" + fruit + "/" + f)
        parts = f.replace(".csv", "").split("__")  # Red_guava, fruit_0042, subsample_01
        variety = parts[0].replace("_", " ")
        if variety == "White":
            variety = "White guava"
        row["fruit_type"] = fruit
        row["variety"] = variety
        row["fruit_id"] = fruit[0] + parts[1].split("_")[1]
        row["subsample"] = int(parts[2].split("_")[1])

        for kind in ["white", "dark"]:
            r = find_ref(kind, row["device"], row["channel"], row["time"])
            if r is None:
                row[kind + "_ref"] = None
                row[kind + "_gap_h"] = np.nan
                continue
            row[kind + "_ref"] = r["file"]
            row[kind + "_gap_h"] = (row["time"] - r["time"]).total_seconds() / 3600
            for c in CH:
                row[kind + "_" + c] = r["raw_" + c]
        rows.append(row)

t = pd.DataFrame(rows)

# absorbance: A(W) = -log10(I/W), A(DW) = -log10((I-D)/(W-D)), NaN when not valid
for c in CH:
    I = t["raw_" + c]
    W = t["white_" + c]
    D = t["dark_" + c]
    t["AW_" + c] = np.where((I > 0) & (W > 0), -np.log10(I / W), np.nan)
    t["ADW_" + c] = np.where((I - D > 0) & (W - D > 0), -np.log10((I - D) / (W - D)), np.nan)

# guava fruit N (device 1) and N+100 (device 2) are the same fruit:
# same day, same sample_name, same brix. give them one physical id
first_id = {}
phys = {}
for fid in sorted(t["fruit_id"].unique()):
    d = t[t["fruit_id"] == fid].sort_values("subsample")
    key = (d["fruit_type"].iloc[0], str(d["time"].min().date()), d["sample_name"].iloc[0],
           tuple(sorted(d["brix"]))[:2])
    if key not in first_id:
        first_id[key] = fid
    phys[fid] = first_id[key]
t["phys_id"] = t["fruit_id"].map(phys)

# quality flags (rows are kept, only marked)
aw = t[["AW_" + c for c in CH]]
flags = {
    "no_white_ref": t["white_ref"].isna(),
    "white_tile": (aw.abs() < 0.1).all(axis=1),   # spectrum is the white tile, not fruit
    "low_gain": t["raw_F"] < 500,                  # dev 2, 2026-09-25 11:17-12:27, ~30x darker
    "noisy": t["cv_pct"] > 5,
    "zero_channel": t["n_zero"] > 0,
    "defect_note": t["notes"] == "Defect",
    "old_white_ref": t["white_gap_h"] > 48,
}
t["qc_flags"] = ""
for name in flags:
    t.loc[flags[name], "qc_flags"] += name + ";"
t["qc_exclude"] = (flags["no_white_ref"] | flags["white_tile"] | flags["low_gain"]
                   | flags["noisy"] | flags["zero_channel"])

keep = ["fruit_type", "variety", "variant_original", "fruit_id", "phys_id", "subsample", "file",
        "brix", "brix_constant", "n_rows", "time", "device", "channel", "white_ref", "white_gap_h",
        "dark_ref", "dark_gap_h", "notes", "qc_flags", "qc_exclude", "cv_pct"]
keep += ["raw_" + c for c in CH] + ["AW_" + c for c in CH] + ["ADW_" + c for c in CH]
os.makedirs("outputs", exist_ok=True)
t[keep].to_csv("outputs/subsample_table.csv", index=False)

has_ref = t[t["white_ref"].notna()]
print("subsamples:", len(t), " fruit ids:", t["fruit_id"].nunique(), " physical fruits:", t["phys_id"].nunique())
print("excluded:", int(t["qc_exclude"].sum()), " brix not constant:", int((~t["brix_constant"]).sum()))
print("files with negative A(W):", int((has_ref[["AW_" + c for c in CH]] < 0).any(axis=1).sum()))
print("files with invalid A(DW):", int(has_ref[["ADW_" + c for c in CH]].isna().any(axis=1).sum()))
for i in range(len(CH)):
    c = CH[i]
    print(c, NM[i], "nm  negative A(W):", int((has_ref["AW_" + c] < 0).sum()),
          " invalid A(DW):", int(has_ref["ADW_" + c].isna().sum()))
