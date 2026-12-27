# Package workflow

## Scope

The package supports reference verification, result export, raw-data
preparation, and pretest fitting of seven learned models.

The end-to-end forecasting and reporting runner is still being integrated.
Do not describe the complete scientific pipeline as reproduced until its
forecast and evaluation checks pass.

## Directory separation

Keep these locations separate:

- Source repository: Python code, configuration, documentation, notebooks.
- Reference data root: original archives and frozen scientific artifacts.
- Reproduction workspace: newly prepared tables, checkpoints, and fitted models.

## Prepare

From the repository root:

    python -m thermodensity.preparation inspect-inputs --config configs/final_experiment.json --data-root /path/to/CHAMP_Dataset

    python -m thermodensity.preparation prepare --config configs/final_experiment.json --data-root /path/to/CHAMP_Dataset --run-dir /path/to/reproduction

## Verify prepared data

    python scripts/verify_prepared.py --run-dir /path/to/reproduction --data-root /path/to/CHAMP_Dataset --reference-config configs/reference_run.json

Fitting requires a successful, current reference-verification report.

## Fit pretest models

    python -m thermodensity.training fit --run-dir /path/to/reproduction

    python -m thermodensity.training status --run-dir /path/to/reproduction

This fits three boosting models, two LSTMs, and two forests using pre-2008
labels. It does not generate holdout forecasts or refit empirical-model
calibration.

Completed models are reused when their inputs, settings, implementations,
and versions match. Forest fitting resumes from package checkpoints.
An interrupted short LSTM fit restarts that model's fixed three epochs.

Only load pickle, Joblib, or model files from trusted runs.
Run one fitting process per workspace at a time.
