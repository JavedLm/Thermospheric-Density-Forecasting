# Scientific Summary

## Objective

Evaluate three-hour-ahead thermospheric neutral density forecasting and causal online adaptation under non-stationary orbital and geomagnetic regimes, connecting space-weather drag forecasting to adaptive industrial electric load forecasting under concept drift.

## Data and preprocessing

The supplied CHAMP copy contains 119 monthly archives covering July 2000 into September 2010; March–June 2005 archives are absent. The pipeline preserves a regular three-hour UTC timeline and records missing intervals explicitly rather than interpolating across gaps.

Density is aggregated from nominal, positive finite direct accelerometer measurements while retaining orbit geometry (altitude, latitude, longitude, and local solar time). The primary dataset requires 95% bin sample coverage (`1,026 / 1,080` samples); an 80% coverage sensitivity added few validation examples and produced negligible changes in evaluated boosting and LSTM metrics.

Observed $F_{10.7}$ values above 400 sfu are flagged as solar-burst outliers, excluded from the trailing 81-calendar-day mean, and replaced in daily inputs by that causal mean whenever at least 77 valid days are present. Originally missing daily values remain missing.

## Models and evaluation protocol

* **Operational models (`zero_delay` and `delay3h`):** Persistence, absolute-$\ln(\rho)$ Gradient Boosting, a 32-unit persistence-anchored residual LSTM (25 completed 3-hour steps, 3 fixed final epochs), and frozen vs. online residual Adaptive Random Forests (ARF). Online ARF updates strictly causally only after each target interval ends.
* **Separate empirical benchmark (`known_trajectory`):** NRLMSISE-00 evaluated at recorded trajectory sample points using explicit forecast forcing and a trailing (causal) 81-day solar mean—comparing raw output, pretest-only fixed log-bias calibration, and causal online EWMA calibration alongside a known-trajectory Gradient Boosting ablation.
* **Splits:** Chronological development (train 2000–2005, validate 2006–2007) followed by locked refitting on all eligible pre-2008 data and a single holdout evaluation on 2008–2010 (ending September 3, 2010 at 12:00 UTC).

## Primary holdout results (`zero_delay`, `lstm_common`)

Common cohort: **6,947 intervals** (`6,913` non-storm, **34 storm** with $K_p \ge 5$).

| Model | All log-RMSE | Non-storm log-RMSE | Storm log-RMSE | All MAE (kg/m^3) |
|---|---:|---:|---:|---:|
| Persistence | 0.038391 | 0.037055 | 0.148201 | 1.110496e-13 |
| Gradient boosting | 0.244472 | 0.241423 | 0.600845 | 9.095181e-13 |
| ARF frozen | 0.037873 | 0.036875 | 0.128813 | 1.165564e-13 |
| ARF online | 0.036387 | 0.035333 | 0.129170 | 1.069892e-13 |
| LSTM | 0.035701 | 0.034859 | 0.115564 | 1.096056e-13 |

## Three-hour geomagnetic-delay sensitivity (`delay3h`, `lstm_common`)

| Model | All log-RMSE | Non-storm log-RMSE | Storm log-RMSE | All MAE (kg/m^3) |
|---|---:|---:|---:|---:|
| Persistence | 0.038391 | 0.037055 | 0.148201 | 1.110496e-13 |
| Gradient boosting | 0.237567 | 0.234383 | 0.601660 | 8.821543e-13 |
| ARF frozen | 0.037972 | 0.036861 | 0.135414 | 1.158520e-13 |
| ARF online | 0.037310 | 0.036097 | 0.139590 | 1.078012e-13 |
| LSTM | 0.036338 | 0.035141 | 0.136780 | 1.066287e-13 |

## Separate empirical physics benchmark (`known_trajectory`, `full_tabular`)

Full tabular cohort: **7,147 intervals** (`7,109` non-storm, **38 storm**). Reported separately because future recorded spacecraft positions are assumed known.

| Model (`known_trajectory`) | All log-RMSE | Non-storm log-RMSE | Storm log-RMSE | All Mean Log Error | All MAE (kg/m^3) |
|---|---:|---:|---:|---:|---:|
| NRLMSISE-00: raw | 0.472212 | 0.472938 | 0.307812 | +0.442064 | 1.705807e-12 |
| NRLMSISE-00: fixed calibration | 0.234070 | 0.234265 | 0.194148 | +0.164999 | 6.721212e-13 |
| NRLMSISE-00: online calibration | 0.075327 | 0.074544 | 0.166267 | -0.000212 | 2.392972e-13 |
| GB: known trajectory | 0.250387 | 0.247121 | 0.605554 | -0.092645 | 9.399445e-13 |

## Paired calendar-block bootstrap uncertainty

Prespecified paired block-bootstrap analysis (2,000 resamples across 3-, 7-, and 14-day calendar blocks; negative $\Delta$ log-RMSE favors the first model). Every directional classification (`Excludes 0?`) is identical across 3-, 7-, and 14-day block lengths.

| Case | Regime | Comparison | Delta log-RMSE | 95% CI (7-day blocks) | Excludes 0? |
|---|---|---|---:|---:|:---:|
| `zero_delay` | All | LSTM minus Persistence | -0.002690 | [-0.003482, -0.001946] | Yes |
| `zero_delay` | All | ARF online minus ARF frozen | -0.001486 | [-0.002122, -0.000911] | Yes |
| `zero_delay` | All | LSTM minus ARF online | -0.000686 | [-0.001169, -0.000214] | Yes |
| `zero_delay` | Storm | LSTM minus Persistence | -0.032637 | [-0.052713, -0.017011] | Yes |
| `zero_delay` | Storm | ARF online minus ARF frozen | +0.000357 | [-0.001785, +0.003127] | No |
| `zero_delay` | Storm | LSTM minus ARF online | -0.013606 | [-0.024848, -0.004610] | Yes |
| `delay3h` | All | LSTM minus Persistence | -0.002053 | [-0.002565, -0.001589] | Yes |
| `delay3h` | All | ARF online minus ARF frozen | -0.000662 | [-0.000928, -0.000406] | Yes |
| `delay3h` | All | LSTM minus ARF online | -0.000972 | [-0.001314, -0.000637] | Yes |
| `delay3h` | Storm | LSTM minus Persistence | -0.011421 | [-0.024413, -0.000701] | Yes |
| `delay3h` | Storm | ARF online minus ARF frozen | +0.004176 | [+0.000956, +0.007497] | Yes |
| `delay3h` | Storm | LSTM minus ARF online | -0.002810 | [-0.013620, +0.008133] | No |

## Interpretation

1. **Residual LSTM vs. online ARF:** Under `zero_delay`, residual LSTM achieves the lowest overall (`0.035701`) and storm (`0.115564`) log-RMSE, with 95% block-bootstrap intervals excluding zero against Persistence, Gradient Boosting, and online ARF in both All and Storm regimes. However, online ARF achieves lower overall density-scale MAE (`1.070e-13` vs. `1.096e-13`), so no single model dominates under every metric. Under `delay3h`, LSTM's storm error increases (`0.115564` -> `0.136780`, statistically tied with online ARF), while LSTM overtakes online ARF on overall density-scale MAE (`1.066e-13` vs. `1.078e-13`).
2. **Online adaptation is regime- and model-dependent:** For NRLMSISE-00, raw empirical physics severely overpredicts density during the 2008–2010 deep solar minimum (`+0.442064` mean log error). Fixed pretest calibration cuts All log-RMSE by 50.4% (`0.472212` -> `0.234070`), and causal online EWMA calibration cuts it by 84.0% (`0.075327`, mean log error `-0.000212`), though calibrated NRLMSISE-00 still trails short-term Persistence (`0.038467` All / `0.148373` Storm on `full_tabular`). For ARF, online updating reliably improves overall and non-storm log-RMSE relative to its frozen copy, yields no significant benefit during `zero_delay` storms (`+0.000357`, CI spans zero), and **statistically degrades `delay3h` storm log-RMSE** (`+0.004176`, 7-day 95% CI `[+0.000956, +0.007497]`).
3. **Orbital covariate shift and target formulation:** Across all 38 tabular features, 27 remain 100% inside their pretest support (`0.00%` out-of-range for all geomagnetic lags, latitude, longitude, and local solar time). However, CHAMP's orbital decay places **99.88%** of test `altitude_km_mean` values below the pretest minimum (`259.39–347.81 km` vs. `347.58–461.51 km`), pushing **5.40%** of `log_rho_3h` values above the pretest maximum despite deep solar minimum (0.35% of `f107_prev_day_sfu` below the pretest minimum). Absolute-$\ln(\rho)$ Gradient Boosting collapses (`0.244472` All / `0.600845` Storm) even when supplied with oracle future trajectory geometry (`0.250387`), underscoring the combined impact of tree extrapolation limits and absolute vs. persistence-anchored residual targets.

## Limitations

* Only 34 storm intervals (`15` occupied 7-day blocks) appear in the common holdout; occupied blocks are not independent identified geomagnetic storms.
* Bootstrap intervals are nominal and conditional on the fitted models and observed period; they do not capture training-seed variability, unseen solar cycles, or multiple-comparison adjustments.
* Data-quality filtering and the March–June 2005 gap can affect regime representation.
* Historical final geomagnetic indices do not reconstruct real-time operational forecast feeds.
* Known-trajectory NRLMSISE-00 assumes future recorded sampling locations.
* ADWIN warning and drift alarms are statistical change-point triggers, not geomagnetic storm labels.

Overall, the results support regime-aware evaluation, persistence-anchored residual formulations, and realistic driver-availability assumptions rather than claiming that adaptive models universally outperform static ones.

## Reproducibility

Package-generated forecasts, online update traces, metric tables, and bootstrap intervals are checked automatically against SHA-256-verified frozen reference artifacts (`reports/reproducibility.json`). Deterministic float64 models (`Persistence`, `Gradient boosting`, `NRLMSISE-00`, `zero_delay/arf`, and `delay3h/arf` frozen) reproduce within float64 machine precision ($\le 1.4 \times 10^{-14}$ in log-density; `atol=0` in $\text{kg/m}^3$), and float32 `LSTM` forecasts reproduce within $\le 3.0 \times 10^{-8}$ in log-density. During `delay3h/arf` online replay, a single borderline ADWIN warning-detector threshold crossing (`test_warning_alarms` difference of `1`, zero drift-alarm difference) shifts peak `delay3h/arf` online log-density by `0.0287` and aggregate `rmse_log` by at most `0.00029`, with zero change to any bootstrap directional significance result. Scoped tolerances in `scripts/finalize_project.py` isolate this single ADWIN-coupled stream while keeping strict tolerances across all unaffected checks. No model was selected or retuned using reproduction checks.
