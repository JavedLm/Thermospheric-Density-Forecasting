"""Chronological cohorts and leakage-safe sequence preparation."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .features import _check_time_table


HORIZON = pd.Timedelta(hours=3)


def _utc_boundary(value):
    timestamp = pd.Timestamp(value)

    if pd.isna(timestamp):
        raise ValueError("A date boundary is missing.")

    if timestamp.tz is None:
        return timestamp.tz_localize("UTC")

    return timestamp.tz_convert("UTC")


def _checked_flags(flags, index):
    if not flags.index.equals(index):
        raise ValueError("Eligibility flags and input timestamps differ.")

    if flags.isna().any() or not flags.isin([True, False]).all():
        raise ValueError("Expected nonmissing boolean eligibility flags.")

    return flags.astype("boolean")


def _check_forecast_tables(features, targets):
    _check_time_table(features, "3h")

    if not features.index.equals(targets.index):
        raise ValueError("Feature and target timelines differ.")

    ends = targets["target_end_utc"]

    if not pd.api.types.is_datetime64_any_dtype(ends.dtype):
        raise TypeError("Target end times must be parsed datetimes.")

    if (
        str(ends.dt.tz) != "UTC"
        or not np.array_equal(
            ends.to_numpy(),
            (features.index + HORIZON).to_numpy(),
        )
    ):
        raise ValueError("Expected UTC target intervals ending three hours later.")

    if np.isinf(features.to_numpy()).any():
        raise ValueError("Infinite forecasting features.")

    if np.isinf(
        targets[["target_rho_kg_m3", "target_log_rho"]].to_numpy()
    ).any():
        raise ValueError("Infinite target values.")


def _target_available(targets):
    flags = targets["target_bin_usable"]

    if not flags.dropna().isin([True, False]).all():
        raise ValueError("Invalid target usability flags.")

    return (
        flags.astype("boolean").fillna(False)
        & targets["target_rho_kg_m3"].gt(0)
        & np.isfinite(
            targets[["target_rho_kg_m3", "target_log_rho"]].to_numpy()
        ).all(axis=1)
    )


def make_partition(features, targets, periods):
    """Assign whole target intervals to chronological development periods."""
    _check_forecast_tables(features, targets)

    result = pd.DataFrame(index=features.index)
    result["split"] = pd.Series(
        pd.NA, index=features.index, dtype="string"
    )

    starts = targets["target_end_utc"] - HORIZON

    for name, boundaries in periods.items():
        if len(boundaries) != 2:
            raise ValueError(f"{name}: expected two period boundaries.")

        lower, upper = map(_utc_boundary, boundaries)

        if lower >= upper:
            raise ValueError(f"{name}: reversed or empty period.")

        belongs = (
            starts.ge(lower)
            & targets["target_end_utc"].le(upper)
        )

        if result.loc[belongs, "split"].notna().any():
            raise ValueError("Development periods overlap.")

        result.loc[belongs, "split"] = name

    if result["split"].isna().any():
        raise ValueError("Some target intervals have no assigned period.")

    result["features_complete"] = np.isfinite(
        features.to_numpy()
    ).all(axis=1)
    result["target_available"] = _target_available(targets)
    result["eligible"] = (
        result["features_complete"] & result["target_available"]
    )

    return result


def sequence_eligibility(base, eligible, sequence_length=25):
    """Require consecutive, fully observed input rows for every sequence."""
    _check_time_table(base, "3h")

    if not isinstance(sequence_length, int) or sequence_length < 1:
        raise ValueError("sequence_length must be a positive integer.")

    eligible = _checked_flags(eligible, base.index)

    complete_rows = pd.Series(
        np.isfinite(base.to_numpy()).all(axis=1),
        index=base.index,
    )

    complete_windows = (
        complete_rows.astype(int)
        .rolling(sequence_length, min_periods=sequence_length)
        .sum()
        .eq(sequence_length)
    )

    return eligible & complete_windows


def make_final_cohorts(
    features,
    targets,
    eligible,
    *,
    fit_start,
    fit_target_end_cutoff,
    test_start,
    test_interval_end_limit,
    base=None,
    sequence_length=25,
):
    """Construct final fitting/testing masks without changing the timeline."""
    _check_forecast_tables(features, targets)
    eligible = _checked_flags(eligible, features.index)

    lower = _utc_boundary(fit_start)
    cutoff = _utc_boundary(fit_target_end_cutoff)
    test_lower = _utc_boundary(test_start)
    test_upper = _utc_boundary(test_interval_end_limit)

    if not lower < cutoff <= test_lower < test_upper:
        raise ValueError("Invalid final fitting/testing boundaries.")

    complete = np.isfinite(features.to_numpy()).all(axis=1)
    available = _target_available(targets)

    if (eligible & ~(complete & available)).any():
        raise ValueError("An eligible row has incomplete inputs or targets.")

    result = pd.DataFrame(index=features.index)
    result["target_end_utc"] = targets["target_end_utc"]

    result["fit_tabular"] = (
        eligible
        & (features.index >= lower)
        & targets["target_end_utc"].le(cutoff)
    )
    result["test_tabular"] = (
        eligible
        & (features.index >= test_lower)
        & targets["target_end_utc"].le(test_upper)
    )

    if base is not None:
        if not base.index.equals(features.index):
            raise ValueError("Base-feature timeline differs.")

        result["fit_lstm"] = sequence_eligibility(
            base, result["fit_tabular"], sequence_length
        )
        result["test_lstm"] = sequence_eligibility(
            base, result["test_tabular"], sequence_length
        )

    return result


def sequence_positions(base, issue_times, sequence_length=25):
    """Return positions ordered oldest-to-newest within each input window."""
    _check_time_table(base, "3h")

    if not isinstance(sequence_length, int) or sequence_length < 1:
        raise ValueError("sequence_length must be a positive integer.")

    if not isinstance(issue_times, pd.DatetimeIndex):
        raise TypeError("issue_times must be a DatetimeIndex.")

    if (
        issue_times.empty
        or issue_times.hasnans
        or issue_times.has_duplicates
        or not issue_times.is_monotonic_increasing
        or str(issue_times.tz) != "UTC"
    ):
        raise ValueError("Expected nonempty, unique, ordered UTC issue times.")

    ends = base.index.get_indexer(issue_times)

    if (ends < 0).any():
        raise ValueError("An issue timestamp is absent from the input timeline.")

    if (ends < sequence_length - 1).any():
        raise ValueError("Insufficient history for a requested sequence.")

    return (
        ends[:, None]
        - np.arange(sequence_length - 1, -1, -1)[None, :]
    )


def fit_sequence_scaler(
    base,
    fit_issue_times,
    *,
    target_end_cutoff,
    sequence_length=25,
):
    """Fit once on unique historical rows used by fitting sequences."""
    positions = sequence_positions(base, fit_issue_times, sequence_length)
    cutoff = _utc_boundary(target_end_cutoff)

    if ((fit_issue_times + HORIZON) > cutoff).any():
        raise ValueError("A fitting target crosses the scaler's label cutoff.")

    unique_rows = np.unique(positions.ravel())
    values = base.to_numpy(dtype=np.float64)[unique_rows]

    if not np.isfinite(values).all():
        raise ValueError("Scaler-fitting history contains missing or infinite inputs.")

    scaler = StandardScaler()
    scaler.fit(values)
    return scaler


def make_sequence_inputs(base, issue_times, scaler, sequence_length=25):
    """Transform input windows with an already fitted scaler."""
    check_is_fitted(scaler)

    if scaler.n_features_in_ != base.shape[1]:
        raise ValueError("Scaler and feature dimensions differ.")

    positions = sequence_positions(base, issue_times, sequence_length)
    windows = base.to_numpy(dtype=np.float64)[positions]

    if not np.isfinite(windows).all():
        raise ValueError("Sequence contains missing or infinite inputs.")

    transformed = scaler.transform(
        windows.reshape(-1, base.shape[1])
    ).reshape(windows.shape).astype(np.float32)

    anchor = base.loc[
        issue_times, "log_rho_3h"
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(transformed).all() or not np.isfinite(anchor).all():
        raise ValueError("Invalid transformed inputs or density anchor.")

    return transformed, anchor


def residual_targets(base, targets, issue_times):
    """Return next log-density minus the latest completed-bin log-density."""
    _check_forecast_tables(base, targets)
    sequence_positions(base, issue_times, sequence_length=1)

    if not _target_available(targets).loc[issue_times].all():
        raise ValueError("A requested residual target is unavailable.")

    anchor = base.loc[
        issue_times, "log_rho_3h"
    ].to_numpy(dtype=np.float64)

    future = targets.loc[
        issue_times, "target_log_rho"
    ].to_numpy(dtype=np.float64)

    result = (future - anchor).astype(np.float32).reshape(-1, 1)

    if not np.isfinite(result).all():
        raise ValueError("Invalid residual target values.")

    return result
