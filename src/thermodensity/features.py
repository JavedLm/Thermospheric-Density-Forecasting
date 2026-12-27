"""Coverage screening and causal CHAMP forecasting features."""

import numpy as np
import pandas as pd


DENSITY_FEATURES = [
    "log_rho_3h",
    "altitude_km_mean",
    "latitude_deg_mean",
    "abs_latitude_deg_mean",
    "lst_sin_mean",
    "lst_cos_mean",
    "longitude_sin_mean",
    "longitude_cos_mean",
]

GEOMAG_FEATURES = ["kp", "ap", "dst_mean_nt"]
LAG_FEATURES = ["log_rho_3h"] + GEOMAG_FEATURES
DEFAULT_LAGS = (3, 6, 12, 24, 48, 72)


def _check_time_table(table, cadence):
    if (
        table.empty
        or not isinstance(table.index, pd.DatetimeIndex)
        or table.columns.has_duplicates
    ):
        raise ValueError("Expected a nonempty time-indexed table.")

    if (
        table.index.hasnans
        or table.index.has_duplicates
        or not table.index.is_monotonic_increasing
        or str(table.index.tz) != "UTC"
    ):
        raise ValueError("Expected unique, ordered UTC timestamps.")

    if not table.index.to_series().diff().dropna().eq(
        pd.Timedelta(cadence)
    ).all():
        raise ValueError(f"Expected a complete {cadence} timeline.")

    if not table.index.equals(table.index.floor(cadence)):
        raise ValueError(f"Timestamps must align to {cadence} boundaries.")


def _require_dates(table, dates, description):
    missing = dates.difference(table.index)
    if len(missing):
        raise ValueError(
            f"{description}: {len(missing)} required timestamps are absent."
        )


def screen_density(density, minimum_coverage=0.95):
    """Mask insufficiently covered measurements without removing timestamps."""
    _check_time_table(density, "3h")

    if not np.isfinite(minimum_coverage) or not 0 < minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be in (0, 1].")

    counts = density[["n_raw", "n_valid"]]

    if (
        not np.isfinite(counts.to_numpy()).all()
        or counts.lt(0).to_numpy().any()
        or not counts.mod(1).eq(0).to_numpy().all()
        or density["n_valid"].gt(density["n_raw"]).any()
    ):
        raise ValueError("Invalid observation counts.")

    if not np.allclose(
        density["sample_coverage"],
        density["n_valid"] / 1080,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError("Coverage does not match the nominal sample counts.")

    minimum_samples = int(np.ceil(minimum_coverage * 1080))
    usable = density["n_valid"].ge(minimum_samples)
    measurement_columns = ["rho_3h_kg_m3"] + DENSITY_FEATURES

    accepted = density.loc[usable, measurement_columns]

    if (
        not np.isfinite(accepted.to_numpy()).all()
        or accepted["rho_3h_kg_m3"].le(0).any()
    ):
        raise ValueError("An accepted bin contains invalid measurements.")

    if not np.allclose(
        accepted["log_rho_3h"],
        np.log(accepted["rho_3h_kg_m3"]),
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("Density and log-density columns disagree.")

    result = density.copy()
    result["bin_usable"] = usable
    result.loc[~usable, measurement_columns] = np.nan
    return result


def solar_quality_control(solar, burst_threshold=400.0, minimum_days=77):
    """Construct the documented causal solar proxy; preserve missing days."""
    _check_time_table(solar, "1D")

    if (
        not np.isfinite(burst_threshold)
        or burst_threshold <= 0
        or not isinstance(minimum_days, int)
        or not 1 <= minimum_days <= 81
    ):
        raise ValueError("Invalid solar quality-control parameters.")

    flux = solar["f107_obs_sfu"]

    if np.isinf(flux.to_numpy()).any() or flux.dropna().le(0).any():
        raise ValueError("Unexpected infinite or nonpositive source flux.")

    burst = flux.gt(burst_threshold)
    screened = flux.mask(burst)

    result = pd.DataFrame(index=solar.index)
    result["f107_raw_obs_sfu"] = flux
    result["burst_flag"] = burst
    result["f107_81d_n_days"] = screened.rolling(81, min_periods=1).count()
    result["f107_81d_burst_days"] = (
        burst.astype(int).rolling(81, min_periods=1).sum()
    )
    result["f107_81d_mean_sfu"] = screened.rolling(
        81, min_periods=minimum_days
    ).mean()

    result["f107_model_sfu"] = flux.where(
        ~burst, result["f107_81d_mean_sfu"]
    )
    result["daily_value_replaced"] = (
        burst & result["f107_model_sfu"].notna()
    )

    return result


def combine_geomagnetic(kp_ap, dst):
    """Combine already processed, interval-end-labelled driver tables."""
    _check_time_table(kp_ap, "3h")
    _check_time_table(dst, "3h")

    if not kp_ap.index.equals(dst.index):
        raise ValueError("Kp/ap and Dst timelines differ.")

    result = kp_ap[["kp", "ap"]].join(
        dst[["dst_mean_nt"]],
        validate="one_to_one",
    )

    if np.isinf(result.to_numpy()).any():
        raise ValueError("Infinite geomagnetic measurements.")

    for column, maximum in [("kp", 9), ("ap", 400)]:
        values = result[column].dropna()
        if not values.between(0, maximum).all():
            raise ValueError(f"Out-of-range {column} values.")

    return result


def build_base_features(
    screened_density,
    geomagnetic,
    solar_qc,
    geomagnetic_delay_hours=0,
):
    """Align measurements assumed available at each forecast issue time."""
    _check_time_table(screened_density, "3h")
    _check_time_table(geomagnetic, "3h")
    _check_time_table(solar_qc, "1D")

    if (
        not isinstance(geomagnetic_delay_hours, int)
        or geomagnetic_delay_hours < 0
        or geomagnetic_delay_hours % 3
    ):
        raise ValueError("Geomagnetic delay must be a nonnegative multiple of 3.")

    issues = screened_density.index.rename("issue_time_utc")
    geomag_times = issues - pd.Timedelta(hours=geomagnetic_delay_hours)
    solar_days = issues.normalize() - pd.Timedelta(days=1)

    _require_dates(geomagnetic, geomag_times, "Geomagnetic inputs")
    _require_dates(solar_qc, solar_days, "Solar inputs")

    result = screened_density[DENSITY_FEATURES].copy()
    result.index = issues

    for column in GEOMAG_FEATURES:
        result[column] = (
            geomagnetic[column].reindex(geomag_times).to_numpy()
        )

    result["f107_prev_day_sfu"] = (
        solar_qc["f107_model_sfu"].reindex(solar_days).to_numpy()
    )

    audit = pd.DataFrame(index=issues)
    audit["geomag_source_end_utc"] = geomag_times
    audit["f107_source_day_utc"] = solar_days

    return result, audit


def add_lags(
    base,
    lag_hours=DEFAULT_LAGS,
    geomagnetic_history=None,
    geomagnetic_delay_hours=0,
):
    """Add exact-time lags, preserving missing values and the full timeline.

    By default, lag lookups use the base-table timeline. Supplying complete
    geomagnetic history reproduces the reporting-delay experiment's driver
    lookups, including history before the density table begins.
    """
    _check_time_table(base, "3h")
    lag_hours = tuple(lag_hours)

    if (
        len(set(lag_hours)) != len(lag_hours)
        or any(
            not isinstance(hours, int) or hours <= 0 or hours % 3
            for hours in lag_hours
        )
    ):
        raise ValueError("Lags must be distinct positive multiples of 3 hours.")

    if (
        not isinstance(geomagnetic_delay_hours, int)
        or geomagnetic_delay_hours < 0
        or geomagnetic_delay_hours % 3
    ):
        raise ValueError("Invalid geomagnetic delay.")

    if geomagnetic_history is not None:
        _check_time_table(geomagnetic_history, "3h")

        source_times = base.index - pd.Timedelta(
            hours=geomagnetic_delay_hours
        )
        _require_dates(
            geomagnetic_history, source_times, "Current geomagnetic history"
        )

        if not np.allclose(
            base[GEOMAG_FEATURES].to_numpy(),
            geomagnetic_history.reindex(source_times)[GEOMAG_FEATURES].to_numpy(),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        ):
            raise ValueError("Base drivers disagree with the supplied history.")

    result = base.copy()

    for hours in lag_hours:
        source_times = base.index - pd.Timedelta(hours=hours)
        lagged = base[LAG_FEATURES].reindex(source_times).copy()
        lagged.index = base.index

        if geomagnetic_history is not None:
            driver_times = source_times - pd.Timedelta(
                hours=geomagnetic_delay_hours
            )
            _require_dates(
                geomagnetic_history, driver_times, "Lagged geomagnetic history"
            )

            for column in GEOMAG_FEATURES:
                lagged[column] = (
                    geomagnetic_history[column].reindex(driver_times).to_numpy()
                )

        result = result.join(
            lagged.add_suffix(f"_lag{hours}h"),
            validate="one_to_one",
        )

    for days_before in [2, 3]:
        source_times = base.index - pd.Timedelta(days=days_before - 1)
        result[f"f107_day_minus_{days_before}_sfu"] = (
            base["f107_prev_day_sfu"].reindex(source_times).to_numpy()
        )

    return result


def build_targets(screened_density, geomagnetic, storm_threshold=5.0):
    """Keep future observations separate from forecasting features."""
    _check_time_table(screened_density, "3h")
    _check_time_table(geomagnetic, "3h")

    if not np.isfinite(storm_threshold) or not 0 <= storm_threshold <= 9:
        raise ValueError("Invalid Kp storm threshold.")

    issues = screened_density.index.rename("issue_time_utc")
    target_ends = issues + pd.Timedelta(hours=3)

    _require_dates(geomagnetic, target_ends, "Target activity labels")

    future = screened_density.reindex(target_ends)
    result = pd.DataFrame(index=issues)

    result["target_end_utc"] = target_ends
    result["target_rho_kg_m3"] = future["rho_3h_kg_m3"].to_numpy()
    result["target_log_rho"] = future["log_rho_3h"].to_numpy()
    result["target_bin_usable"] = pd.array(
        future["bin_usable"], dtype="boolean"
    )

    result["target_kp"] = geomagnetic["kp"].reindex(target_ends).to_numpy()
    result["target_is_storm"] = (
        result["target_kp"].ge(storm_threshold)
        .astype("boolean")
        .where(result["target_kp"].notna())
    )

    return result
