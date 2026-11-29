# Predicting fruit Brix from multispectral readings

Week 1: data analysis. Put the course data in `Project_Datasets/organized_fruit_csvs/` (not in this repo), then:

```
pip install -r requirements.txt
python main.py
```

| File | What it does |
|---|---|
| `main.py` | runs everything, writes `outputs/sample_table.csv`, `outputs/summary.txt`, `outputs/figures/` |
| `data/config.py` | paths, channel letters and wavelengths |
| `data/loader.py` | finds and reads the csv files, parses the file names |
| `analysis/readings.py` | average, standard deviation, CV, jumps, zeros of the ~30 readings in a file |
| `analysis/references.py` | matches the latest earlier white/dark scan, computes A(W) and A(D,W) |
| `analysis/checks.py` | `DataChecks`: every data check (duplicates, white tile, low gain, negative absorbance, ...) |
| `viz/plots.py` | figures |
| `report/` | week 1 report (NeurIPS 2026 format) |

`archive/` has the earlier full modelling code, results and notes.
