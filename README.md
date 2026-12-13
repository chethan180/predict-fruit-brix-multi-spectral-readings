# Predicting fruit Brix from multispectral readings

Put the course data in `Project_Datasets/organized_fruit_csvs/` (not in this repo), then:

```
pip install -r requirements.txt
python main.py            # week 1: data checks
python train.py           # week 2: cleaning + all models
python train_transfer.py  # week 2: device correction (PDS / DS)
python evidence.py        # midterm: log raw vs A(W), spectra vs Brix inside a variety, the 2 sides of a fruit, SHAP
python train_transfer_final.py  # midterm: PDS / DS with no variety input
python train_final.py     # midterm: final model (one per fruit, no variety), all references, diagnostics figure
```

| File | What it does |
|---|---|
| `main.py` | week 1 data checks, writes `outputs/sample_table.csv`, `outputs/summary.txt`, `outputs/figures/` |
| `data/config.py` | paths, channel letters and wavelengths |
| `data/loader.py` | finds and reads the csv files, parses the file names |
| `analysis/readings.py` | average, standard deviation, CV, jumps, zeros of the ~30 readings in a file |
| `analysis/references.py` | matches the latest earlier white/dark scan, computes A(W) and A(D,W) |
| `analysis/checks.py` | `DataChecks`: every data check (duplicates, white tile, low gain, negative absorbance, ...) |
| `preprocessing/clean.py` | removes the bad scans, keeps the steady part of unstable files |
| `preprocessing/transfer.py` | PDS / DS: moves device 2 spectra onto device 1 using fruits scanned on both |
| `models/registry.py` | the 18 models and their settings |
| `models/features.py`, `models/baselines.py` | model inputs, fruit-type and variety average |
| `models/validation.py` | 5 folds grouped by physical fruit, AUTO pick, new-day test, scores |
| `analysis/sessions.py` | log raw vs A(W): centring per white session, variety from the spectrum |
| `analysis/distances.py` | `PairDistances`: distance between spectra vs Brix gap, shuffle tests; the 2 sides of one fruit |
| `analysis/chance.py` | shuffles Brix between fruits (what chance looks like) |
| `analysis/importance.py` | SHAP on the test folds, direction of each band, variety share |
| `models/final.py` | final model: the 10 models, per fruit and single runs, two-stage, AUTO pick, tables with references |
| `viz/plots.py` | figures |
| `viz/evidence.py` | midterm evidence figures |
| `report/` | weekly and midterm reports (NeurIPS 2026 format) |

`archive/` has the earlier full modelling code, results and notes.
