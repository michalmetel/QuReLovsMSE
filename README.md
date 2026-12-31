# QuReLovsMSE

Quantile Regression Losses vs. MSE: Robustness, Heteroscedasticity and Prediction Intervals.
Computer-Aided Diagnostics (DACO) 2026/27, FEUP. Maram Fourati, Michał Mętel.

## Setup

Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

macOS only: LightGBM needs OpenMP, install it once with `brew install libomp`.

## Notebooks

Run them in this order. Each later notebook loads the earlier ones with `%run`.

| Notebook | Content | Output |
|---|---|---|
| `01_synthetic_data` | Synthetic generator (homoscedastic, heteroscedastic, skewed noise) with known true quantiles; `inject_outliers` | `figures/synthetic_data.png` |
| `02_metrics` | MSE, MAE, pinball loss, coverage, interval width, crossing rate | |
| `03_linear_models` | OLS vs linear quantile regression on synthetic scenarios | `results/linear_synthetic.csv`, `figures/linear_hetero.png` |
| `04_real_datasets` | Loaders for California Housing, Concrete, Bike Sharing (hourly), Medical Cost | downloads missing files to `data/` |
| `05_eda` | Exploratory analysis of the real datasets | `figures/eda_*.png` |
| `06_tree_models` | LightGBM and quantile regression forest on synthetic scenarios | `results/trees_synthetic.csv`, `figures/trees_hetero.png` |
| `07_experiment_runner` | All model families × losses × real datasets, 5 splits | `results/real_runs.csv`, `results/real_summary.csv`, `results/real_comparison.csv`, `figures/real_coverage_width.png`, `figures/bike_coverage_by_hour.png` |
| `08_mlp` | PyTorch MLP trained with MSE or pinball loss (sklearn-style wrapper `TorchMLP`) | |
| `09_outliers_real` | Outlier experiment (0/5/10/20% corrupted training targets) on real datasets, all families, 3 splits | `results/outliers_real.csv`, `results/outliers_real_summary.csv`, `figures/outliers_real.png` |
| `10_intervals_cqr` | Light tuning of LightGBM / QRF, conditional (per-group) coverage, conformalized quantile regression vs split-conformal MSE intervals, 5 splits | `results/tuning*.csv`, `results/cqr_*.csv`, `figures/cqr_coverage.png`, `figures/bike_cqr_by_hour.png` |
| `11_rf_vs_qrf` | QRF vs an ordinary random forest with identical trees (reads saved results, runs in seconds) | `results/rf_vs_qrf.csv`, `figures/rf_vs_qrf.png` |

`07_experiment_runner` takes about 5 minutes and `09_outliers_real` about 10 minutes and `10_intervals_cqr` about 25 minutes on a laptop CPU.

## Report

`report/main.tex` (IEEE conference template, compiles on Overleaf). Upload it together with the `figures/` folder.
