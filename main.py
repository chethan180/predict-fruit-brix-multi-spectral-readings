import os
import pandas as pd

from data.config import CH, OUT
from data.loader import DataLoader, parse_name
from analysis.readings import average_readings, std_readings, cv_readings, max_jump, count_zeros, count_missing
from analysis.references import ReferenceMatcher, absorbance, dark_absorbance
from analysis.checks import DataChecks
from viz import plots

loader = DataLoader()
matcher = ReferenceMatcher(loader)

rows = []
raw = {}
for fruit, path in loader.fruit_files():
    df = loader.read(path)
    file = os.path.basename(path)
    raw[file] = df
    variety, fruit_no, subsample = parse_name(file)

    row = {}
    row["fruit_type"] = fruit
    row["variety"] = variety
    row["variant_original"] = df["variant"].iloc[0]
    row["fruit_id"] = fruit[0] + fruit_no
    row["subsample"] = subsample
    row["file"] = file
    row["sample_name"] = df["sample_name"].iloc[0]
    row["notes"] = df["sub_sample_notes"].iloc[0]
    row["brix"] = df["brix_value"].iloc[0]
    row["brix_constant"] = df["brix_value"].nunique() == 1
    row["n_rows"] = len(df)
    row["time"] = pd.to_datetime(df["received_at"]).min()
    row["device"] = df["device_id"].iloc[0]
    row["channel"] = df["channel_id"].iloc[0]
    row["n_missing"] = count_missing(df)
    row["n_zero"] = count_zeros(df)
    row["max_jump"] = max_jump(df)

    I = average_readings(df)
    sd = std_readings(df)
    cv = cv_readings(df)
    row["cv_median"] = float(pd.Series(cv).median())
    for c in CH:
        row["raw_" + c] = I[c]
        row["sd_" + c] = sd[c]

    W = matcher.find("white", row["device"], row["channel"], row["time"])
    D = matcher.find("dark", row["device"], row["channel"], row["time"])
    row["white_ref"] = None if W is None else W["file"]
    row["dark_ref"] = None if D is None else D["file"]
    row["white_gap_h"] = None if W is None else (row["time"] - W["time"]).total_seconds() / 3600
    if W is not None and D is not None:
        aw = absorbance(I, W["avg"])
        adw = dark_absorbance(I, W["avg"], D["avg"])
    else:
        aw = {c: None for c in CH}
        adw = {c: None for c in CH}
    for c in CH:
        row["AW_" + c] = aw[c]
        row["ADW_" + c] = adw[c]
    rows.append(row)

t = pd.DataFrame(rows)
for c in CH:
    t["AW_" + c] = t["AW_" + c].astype(float)
    t["ADW_" + c] = t["ADW_" + c].astype(float)
t["white_gap_h"] = t["white_gap_h"].astype(float)

checks = DataChecks(t)
t["phys_id"] = t["fruit_id"].map(checks.physical_fruits())
flags, exclude = checks.flags()
t = pd.concat([t, flags], axis=1)
t["exclude"] = exclude

os.makedirs(OUT, exist_ok=True)
t.to_csv(OUT + "/sample_table.csv", index=False)

# ---------------- summary of every check
lines = []


def show(title, x):
    lines.append("== " + title)
    lines.append(str(x))
    lines.append("")


show("basic", checks.basic())
show("varieties", checks.variety_counts().to_string())
pairs = checks.duplicate_pairs()
show("duplicate guava ids (pairs, id offsets)", (len(pairs), sorted(set(p[2] for p in pairs))))
show("spread of the 30 readings (CV %)", checks.reading_spread())
show("white-tile files", checks.white_tile()["file"].tolist())
lg = checks.low_gain()
show("low-gain files", (len(lg), str(lg["time"].min()), str(lg["time"].max()), lg["device"].unique().tolist()))
show("reference gaps", checks.reference_gaps())
neg, per_ch = checks.negative_aw()
show("negative / invalid absorbance", neg)
show("per channel", per_ch.to_string(index=False))
show("brix difference between sides", checks.side_differences().to_string(index=False))
show("date x device x variety", checks.confounding())
show("notes", checks.notes())
show("flags", flags.sum().to_dict())
show("kept for modelling", (int((~exclude).sum()), "files,", int(t[~exclude]["phys_id"].nunique()), "fruits"))
open(OUT + "/summary.txt", "w").write("\n".join(lines))
print("\n".join(lines))

# ---------------- figures
worst = t.sort_values("cv_median", ascending=False)["file"].iloc[0]
plots.plot_brix(t)
plots.plot_reading_spread(t, raw[worst])
plots.plot_bad_spectra(t, matcher.find("white", 1, 1, pd.Timestamp("2026-09-10", tz="Asia/Kolkata"))["avg"])
plots.plot_timeline(t, matcher.refs)
plots.plot_negative(per_ch)
