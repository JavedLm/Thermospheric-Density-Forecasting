# Thermospheric Density Forecasting Baseline

[![Interactive Dashboard](https://img.shields.io/badge/Interactive_Dashboard-Open_Live-2563eb?style=for-the-badge&logo=plotly&logoColor=white)](https://javedlm.github.io/Thermospheric-Density-Forecasting/)

A reproducible, Colab-first retrospective study of three-hour-ahead thermospheric neutral density forecasting along CHAMP's trajectory under changing orbital and geomagnetic conditions, connecting aerospace drag modeling with adaptive industrial electric load forecasting under concept drift.

## Forecasting task

Predict the next three-hour mean neutral density ($\rho$, in $\text{kg/m}^3$) along CHAMP's sampled orbit using completed density history, orbit geometry, and causal solar/geomagnetic drivers. This is a trajectory-sampled forecasting benchmark rather than a fixed-altitude or global density field forecast.

The primary evaluation metric is natural-log density RMSE, stratified across **All**, **Non-storm**, and **Storm** ($K_p \ge 5$) intervals.

## Main holdout results (2008–2010)

Common cohort (`zero_delay`, `lstm_common`): **6,947 intervals**, including **34 storm intervals** ($K_p \ge 5$) across **15 occupied 7-day blocks**.

| Model | All log-RMSE | Non-storm log-RMSE | Storm log-RMSE | All MAE (kg/m^3) |
|---|---:|---:|---:|---:|
| Persistence | 0.038391 | 0.037055 | 0.148201 | 1.110496e-13 |
| Gradient boosting | 0.244472 | 0.241423 | 0.600845 | 9.095181e-13 |
| ARF frozen | 0.037873 | 0.036875 | 0.128813 | 1.165564e-13 |
| ARF online | 0.036387 | 0.035333 | 0.129170 | 1.069892e-13 |
| LSTM | 0.035701 | 0.034859 | 0.115564 | 1.096056e-13 |

* **No single model dominates every metric:** Residual LSTM achieves the lowest overall (`0.035701`) and storm (`0.115564`) log-RMSE under `zero_delay`—reducing storm log-RMSE by 22.0% vs. Persistence and 10.5% vs. online ARF—while online ARF achieves 2.4% lower overall density-scale MAE (`1.070e-13` vs. `1.096e-13`).
* **Driver reporting delay matters (`delay3h`):** Under a 3-hour geomagnetic delay, LSTM still leads overall log-RMSE (`0.036338`) and overtakes online ARF on overall MAE (`1.066e-13` vs. `1.078e-13`), while online ARF's storm log-RMSE (`0.139590`) becomes statistically worse than its frozen counterpart (`0.135414`).
* **Empirical physics benchmark (`known_trajectory`):** Evaluated separately on recorded future sample points (`7,147` intervals, `38` storm intervals), causal online EWMA calibration cuts NRLMSISE-00 overall log-RMSE by **84.0%** (`0.472212` -> `0.075327`, vs. 50.4% for fixed pretest calibration), though it still trails short-term Persistence (`0.038467`).

### Key Visualizations

> **[Open the Interactive Results Dashboard](https://javedlm.github.io/Thermospheric-Density-Forecasting/)** for hover readouts, regime comparisons, and the full canonical holdout metrics table (generated reproducibly via `python scripts/build_visualizations.py`).

![Primary 3-hour forecast benchmark](results/figures/fig1_competitive_models.png)

![Known-trajectory NRLMSISE-00 calibration and bias](results/figures/fig2_nrlmsis_calibration.png)

![Paired 7-day block-bootstrap 95% confidence intervals](results/figures/fig3_paired_bootstrap.png)

![Orbital decay and Gradient Boosting extrapolation ceiling](results/figures/fig4_orbital_shift_and_gb_ceiling.png)

## Method

* **CHAMP observations:** 119 monthly accelerometer archives (`CH_DNS_ACC_v02`, July 2000 – September 2010; March–June 2005 absent and retained as explicit gaps without interpolation). Nominal quality flags and positive finite densities only; GPS timestamps converted to UTC.
* **Resampling & coverage:** Regular 3-hour timeline requiring 95% coverage (`1,026 / 1,080` expected 10-second samples); verified against an 80% coverage sensitivity check.
* **Drivers & causal QC:** GFZ observed $F_{10.7}$ and $K_p / a_p$ plus NASA OMNI hourly $D_{st}$ aggregated to 3-hour bins. Solar bursts ($F_{10.7} > 400\text{ sfu}$) are excluded from the trailing 81-day causal mean and replaced by that causal mean when at least 77 days exist.
* **Chronological evaluation:** No random splits. Development uses 2000–2005 (train) and 2006–2007 (validation); locked models are refit on all eligible pre-2008 data and evaluated once on 2008–2010 (ending September 3, 2010 at 12:00 UTC).
* **Target formulation:** Gradient boosting predicts absolute $\ln(\rho)$, whereas LSTM and ARF predict persistence-anchored residuals $\Delta \ln(\rho)$. Consequently, the comparison reflects both architecture and target formulation under orbital decay.

## Reproduction

Use a Linux/Colab Python environment matching `requirements-colab.txt`, keeping the repository, raw data root, and reproduction workspace in separate directories:

```bash
python -m pip install -r requirements-colab.txt

python -m thermodensity inspect-inputs --config configs/final_experiment.json --data-root /path/to/CHAMP_Dataset
python -m thermodensity prepare --config configs/final_experiment.json --data-root /path/to/CHAMP_Dataset --run-dir /path/to/reproduction
python scripts/verify_prepared.py --run-dir /path/to/reproduction --data-root /path/to/CHAMP_Dataset --reference-config configs/reference_run.json
python -m thermodensity fit --run-dir /path/to/reproduction
python -m thermodensity forecast --run-dir /path/to/reproduction
python -m thermodensity report --run-dir /path/to/reproduction
```

The reference verification commands require both the raw inputs and the archived reference bundle (`docs/data_and_provenance.md`). Completed stages and checkpoints are reused automatically when their SHA-256 bindings match. Do not run multiple processes against the same workspace simultaneously.

## Results, uncertainty, and limitations

* [Scientific report](reports/short_report.md)
* [Reproduction receipt](reports/reproducibility.json)
* [Notebook organization](docs/notebooks.md)
* [Data sources and licensing](docs/data_and_provenance.md)

Key caveats:
* **Severe orbital covariate shift:** 99.88% of holdout altitude features lie below the pretest minimum (`259–348 km` vs. `348–462 km`), pushing 5.40% of `log_rho_3h` observations above the pretest maximum despite deep solar minimum.
* **Small storm sample:** The common holdout contains 34 storm intervals across 15 occupied 7-day blocks (not necessarily 15 independent storms).
* **Driver availability:** `zero_delay` assumes label and index availability at interval end; `delay3h` tests a 3-hour geomagnetic reporting lag. Neither reconstructs real-time operational forecast feeds.
* **Known-trajectory scope:** NRLMSISE-00 results assume future recorded sampling positions are known and are reported strictly separately from operational models.

## License

Code in this repository is licensed under the MIT License (`LICENSE`). Dataset and dependency licenses remain governed by their respective providers (`docs/data_and_provenance.md`).
