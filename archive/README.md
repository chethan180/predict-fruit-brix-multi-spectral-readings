# Predicting fruit Brix from multispectral readings

Put the course data in `Project_Datasets/organized_fruit_csvs/` (not in this repo), then:

```
pip install -r requirements.txt
python build_table.py   # one row per subsample, reference matching, A(W), A(DW), QC flags
python models.py        # baselines + PLS/PCR/Ridge/KRR/RF, nested fruit-grouped CV, robustness
python plots.py         # figures
```

Outputs in `outputs/`: `subsample_table.csv`, `heldout_predictions.csv` (with fruit ids, repeat, fold),
`results.csv`, `robustness.csv`, `figures/`. Report: `report/`.

Note: guava fruit N (device 1) and N+100 (device 2) are the same physical fruit, so CV groups by `phys_id`.
