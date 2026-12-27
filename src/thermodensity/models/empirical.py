"""Known-trajectory NRLMSISE forecasting and causal bias calibration."""

from collections import deque

import numpy as np
import pandas as pd
from pymsis import msis

from ..data.champ import MEAN_FIELDS, _check_timestamps, summarize_month
from ..features import _check_time_table, _require_dates
from ..datasets import HORIZON, _utc_boundary
from ._common import forecast_table


AP_COLUMNS = [
    "ap_daily_forecast",
    "ap_current_forecast",
    "ap_minus_3h",
    "ap_minus_6h",
    "ap_minus_9h",
    "ap_mean_minus_12_to_33h",
    "ap_mean_minus_36_to_57h",
]

DRIVER_COLUMNS = [
    "f107_prev_day_sfu", "f107_81d_mean_sfu",
] + AP_COLUMNS

GEOMETRY_FIELDS = {
    output: source
    for output, source in MEAN_FIELDS.items()
    if output != "rho_3h_kg_m3"
}

STAT_COLUMNS = [
    "n_samples", "msis_sum", "observed_sum",
] + [f"{name}_sum" for name in GEOMETRY_FIELDS]


def _check_issues(index):
    if (
        not isinstance(index, pd.DatetimeIndex)
        or index.empty
        or index.hasnans
        or index.has_duplicates
        or not index.is_monotonic_increasing
        or str(index.tz) != "UTC"
        or not index.equals(index.floor("3h"))
    ):
        raise ValueError("Expected unique, ordered, three-hour UTC issue times.")


def prepare_forcing(issue_times, geomagnetic, solar_qc):
    """Build the frozen zero-delay, persistence-forced empirical inputs."""
    _check_issues(issue_times)
    _check_time_table(geomagnetic, "3h")
    _check_time_table(solar_qc, "1D")

    source_days = issue_times.normalize() - pd.Timedelta(days=1)
    _require_dates(solar_qc, source_days, "Solar forcing dates")

    daily = solar_qc.reindex(source_days)
    forcing = pd.DataFrame(index=issue_times.rename("issue_time_utc"))

    forcing["f107_prev_day_sfu"] = daily["f107_model_sfu"].to_numpy()
    forcing["f107_81d_mean_sfu"] = daily["f107_81d_mean_sfu"].to_numpy()
    forcing["f107_81d_n_days"] = daily["f107_81d_n_days"].to_numpy()
    forcing["f107_source_day_utc"] = source_days

    history = []

    for offset in range(19):
        times = issue_times - pd.Timedelta(hours=3 * offset)
        _require_dates(geomagnetic, times, "Historical ap timestamps")
        history.append(geomagnetic["ap"].reindex(times).to_numpy())

    ap = np.column_stack(history)

    if (
        not np.isfinite(ap).all()
        or (ap < 0).any()
        or (ap > 400).any()
    ):
        raise ValueError("Invalid or missing ap history.")

    completed_today = (issue_times.hour // 3).to_numpy()
    observed_sum = np.zeros(len(issue_times))

    for offset in range(7):
        observed_sum += np.where(
            completed_today > offset, ap[:, offset], 0.0
        )

    forcing["ap_daily_forecast"] = (
        observed_sum + (8 - completed_today) * ap[:, 0]
    ) / 8

    forcing["ap_current_forecast"] = ap[:, 0]
    forcing["ap_minus_3h"] = ap[:, 0]
    forcing["ap_minus_6h"] = ap[:, 1]
    forcing["ap_minus_9h"] = ap[:, 2]
    forcing["ap_mean_minus_12_to_33h"] = ap[:, 3:11].mean(axis=1)
    forcing["ap_mean_minus_36_to_57h"] = ap[:, 11:19].mean(axis=1)

    forcing["f107_raw_prev_day_sfu"] = daily["f107_raw_obs_sfu"].to_numpy()
    forcing["f107_prev_day_replaced"] = daily["daily_value_replaced"].to_numpy()
    forcing["f107_81d_burst_days"] = daily["f107_81d_burst_days"].to_numpy()

    return forcing


def predict_point_density(points, forcing, setup):
    """Evaluate mass density at supplied recorded positions using explicit drivers."""
    _check_timestamps(points)
    _check_time_table(forcing, "3h")

    if setup["ap_column_order"] != AP_COLUMNS:
        raise ValueError("Unexpected storm-time ap input ordering.")

    issues = points.index.floor("3h")
    _require_dates(forcing, issues, "Pointwise forecast forcing")
    drivers = forcing.reindex(issues)

    geometry = points[["longitude_deg", "latitude_deg", "altitude_m"]]

    if not np.isfinite(geometry.to_numpy()).all():
        raise ValueError("Nonfinite point geometry.")

    if (
        not points["longitude_deg"].between(-180, 360).all()
        or not points["latitude_deg"].between(-90, 90).all()
        or points["altitude_m"].le(0).any()
    ):
        raise ValueError("Out-of-range point geometry.")

    if not np.isfinite(drivers[DRIVER_COLUMNS].to_numpy()).all():
        raise ValueError("Incomplete empirical-model forcing.")

    solar = drivers[["f107_prev_day_sfu", "f107_81d_mean_sfu"]]

    if (
        solar.le(0).to_numpy().any()
        or solar.gt(400).to_numpy().any()
        or not drivers["f107_81d_n_days"].ge(77).all()
        or drivers[AP_COLUMNS].lt(0).to_numpy().any()
        or drivers[AP_COLUMNS].gt(400).to_numpy().any()
    ):
        raise ValueError("Forcing violates the frozen input-quality policy.")

    output = msis.calculate(
        dates=points.index.tz_localize(None).to_numpy(dtype="datetime64[ns]"),
        lons=(points["longitude_deg"].to_numpy() + 180) % 360 - 180,
        lats=points["latitude_deg"].to_numpy(),
        alts=points["altitude_m"].to_numpy() / 1000,
        f107s=drivers["f107_prev_day_sfu"].to_numpy(),
        f107as=drivers["f107_81d_mean_sfu"].to_numpy(),
        aps=drivers[AP_COLUMNS].to_numpy(),
        version=setup["version"],
        geomagnetic_activity=setup["geomagnetic_activity"],
    )

    if output.shape != (len(points), 11):
        raise ValueError("Unexpected empirical-model output shape.")

    density = output[:, msis.Variable.MASS_DENSITY].astype(float)

    if not np.isfinite(density).all() or (density <= 0).any():
        raise ValueError("Invalid modeled mass density.")

    return pd.Series(density, index=points.index, name="msis_rho_kg_m3")


def trajectory_statistics(frame, issue_times, forcing, setup):
    """Return additive bin contributions for a selected part of one archive."""
    _check_timestamps(frame)
    _check_issues(issue_times)

    selected = frame.loc[frame.index.floor("3h").isin(issue_times)]

    empty = pd.DataFrame(
        columns=STAT_COLUMNS,
        index=pd.DatetimeIndex([], tz="UTC", name="issue_time_utc"),
        dtype=float,
    )

    if selected.empty:
        return empty

    summary = summarize_month(selected).statistics
    summary.index = summary.index - HORIZON

    valid = (
        selected["flag_rho"].eq(0)
        & np.isfinite(selected["rho_kg_m3"])
        & selected["rho_kg_m3"].gt(0)
    )
    points = selected.loc[valid]

    if points.empty:
        return empty

    modeled = predict_point_density(points, forcing, setup)
    grouped = modeled.groupby(modeled.index.floor("3h")).agg(["sum", "count"])
    source = summary.reindex(grouped.index)

    np.testing.assert_array_equal(
        grouped["count"].to_numpy(),
        source["n_valid"].to_numpy(),
    )

    result = pd.DataFrame(index=grouped.index)
    result.index.name = "issue_time_utc"
    result["n_samples"] = grouped["count"]
    result["msis_sum"] = grouped["sum"]
    result["observed_sum"] = source["rho_kg_m3"]

    for output, source_column in GEOMETRY_FIELDS.items():
        result[f"{output}_sum"] = source[source_column]

    return result[STAT_COLUMNS]


def _check_raw_forecasts(raw):
    _check_issues(raw.index)

    if not np.array_equal(
        raw["target_end_utc"].to_numpy(),
        (raw.index + HORIZON).to_numpy(),
    ):
        raise ValueError("Incorrect empirical forecast horizon.")

    if not np.isfinite(raw["msis_log_rho"].to_numpy()).all():
        raise ValueError("Invalid raw log-density forecasts.")


def fit_log_bias(raw, observed_log, *, target_end_cutoff):
    """Estimate one log-bias using only labels ending by the stated cutoff."""
    _check_raw_forecasts(raw)
    cutoff = _utc_boundary(target_end_cutoff)

    if not raw["target_end_utc"].le(cutoff).all():
        raise ValueError("Calibration targets cross the fitting cutoff.")

    if observed_log.index.has_duplicates:
        raise ValueError("Duplicate observed-label timestamps.")

    labels = observed_log.reindex(raw.index)

    if not np.isfinite(labels.to_numpy()).all():
        raise ValueError("Missing calibration labels.")

    return float((raw["msis_log_rho"] - labels).mean())


def calibrate_online(raw, observed_log, initial_bias, alpha=0.05):
    """Apply fixed and causal EWMA corrections without fitting on future labels."""
    _check_raw_forecasts(raw)

    if not np.isfinite(initial_bias) or not 0 < alpha <= 1:
        raise ValueError("Invalid online calibration settings.")

    if (
        observed_log.index.has_duplicates
        or not raw.index.isin(observed_log.index).all()
    ):
        raise ValueError("Missing or duplicate observed-label timestamps.")

    bias = float(initial_bias)
    pending = deque()
    records = []
    updates = []
    latest_label_end = pd.NaT

    for issue, row in raw.iterrows():
        while pending and pending[0]["available_at"] <= issue:
            completed = pending.popleft()
            observed = float(observed_log.at[completed["source_issue"]])

            if not np.isfinite(observed):
                raise ValueError("An available label is invalid.")

            residual = completed["raw_log"] - observed
            previous = bias
            bias = (1 - alpha) * bias + alpha * residual

            if not np.isfinite(bias):
                raise ValueError("Nonfinite calibration state.")

            latest_label_end = completed["available_at"]

            updates.append({
                "source_issue_utc": completed["source_issue"],
                "label_available_utc": completed["available_at"],
                "applied_at_issue_utc": issue,
                "raw_log_residual": residual,
                "bias_before": previous,
                "bias_after": bias,
            })

        raw_log = float(row["msis_log_rho"])

        records.append({
            "issue_time_utc": issue,
            "bias_used": bias,
            "updates_used": len(updates),
            "latest_label_end_utc": latest_label_end,
            "msis_online_log_rho": raw_log - bias,
        })

        pending.append({
            "source_issue": issue,
            "available_at": row["target_end_utc"],
            "raw_log": raw_log,
        })

    trace = pd.DataFrame(records).set_index("issue_time_utc")
    trace["latest_label_end_utc"] = pd.to_datetime(
        trace["latest_label_end_utc"], utc=True
    )

    predictions = forecast_table(
        raw.index,
        raw["msis_log_rho"].to_numpy() - initial_bias,
        "msis_cal",
    )
    online = forecast_table(
        raw.index,
        trace["msis_online_log_rho"].to_numpy(),
        "msis_online",
    )
    predictions = predictions.join(
        online.drop(columns="target_end_utc"),
        validate="one_to_one",
    )

    update_columns = [
        "source_issue_utc", "label_available_utc", "applied_at_issue_utc",
        "raw_log_residual", "bias_before", "bias_after",
    ]
    update_table = pd.DataFrame(updates, columns=update_columns)

    if (
        len(updates) != len(raw) - 1
        or len(pending) != 1
    ):
        raise ValueError("Unexpected online update counts.")

    if len(update_table) and not update_table["label_available_utc"].le(
        update_table["applied_at_issue_utc"]
    ).all():
        raise ValueError("A label was consumed before availability.")

    state = {
        "bias_as_of_last_forecast": bias,
        "state_as_of_issue_utc": raw.index[-1].isoformat(),
        "updates_applied": len(updates),
        "pending_labels_not_yet_used": len(pending),
    }

    return predictions, trace, update_table, state
