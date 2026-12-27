"""Internal checks shared by model interfaces."""

import numpy as np
import pandas as pd

from ..datasets import (
    HORIZON,
    _check_forecast_tables,
    _target_available,
    _utc_boundary,
)


def selected_features(features, issue_times, expected_columns=None):
    if (
        not isinstance(features.index, pd.DatetimeIndex)
        or features.index.hasnans
        or features.index.has_duplicates
        or not features.index.is_monotonic_increasing
        or str(features.index.tz) != "UTC"
        or features.columns.has_duplicates
    ):
        raise ValueError("Invalid feature schema or timeline.")

    if not isinstance(issue_times, pd.DatetimeIndex):
        raise TypeError("issue_times must be a DatetimeIndex.")

    if (
        issue_times.empty
        or issue_times.hasnans
        or issue_times.has_duplicates
        or not issue_times.is_monotonic_increasing
        or str(issue_times.tz) != "UTC"
    ):
        raise ValueError("Expected unique, ordered UTC issue times.")

    if not issue_times.isin(features.index).all():
        raise ValueError("Requested issue times are absent from the features.")

    if (
        expected_columns is not None
        and features.columns.tolist() != list(expected_columns)
    ):
        raise ValueError("Feature names or ordering differ from the fitted model.")

    selected = features.loc[issue_times]

    if not np.isfinite(selected.to_numpy()).all():
        raise ValueError("Selected features contain missing or infinite values.")

    return selected


def training_data(features, targets, issue_times, target_end_cutoff):
    _check_forecast_tables(features, targets)
    cutoff = _utc_boundary(target_end_cutoff)

    selected = selected_features(features, issue_times)

    if ((issue_times + HORIZON) > cutoff).any():
        raise ValueError("A fitting target crosses the permitted label cutoff.")

    if not _target_available(targets).loc[issue_times].all():
        raise ValueError("A selected training target is unavailable.")

    return selected, targets.loc[issue_times, "target_log_rho"]


def forecast_table(issue_times, log_predictions, prefix):
    log_predictions = np.asarray(log_predictions, dtype=np.float64)

    if log_predictions.shape != (len(issue_times),):
        raise ValueError("Unexpected prediction shape.")

    if not np.isfinite(log_predictions).all():
        raise ValueError("Nonfinite log-density predictions.")

    density = np.exp(log_predictions)

    if not np.isfinite(density).all() or (density <= 0).any():
        raise ValueError("Invalid density predictions after exponentiation.")

    result = pd.DataFrame(
        index=issue_times.rename("issue_time_utc")
    )
    result["target_end_utc"] = issue_times + HORIZON
    result[f"{prefix}_log_rho"] = log_predictions
    result[f"{prefix}_rho_kg_m3"] = density
    return result
