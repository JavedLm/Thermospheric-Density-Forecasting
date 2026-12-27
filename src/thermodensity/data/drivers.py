"""Readers for the inspected GFZ and hourly OMNI products."""

from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..features import _check_time_table, _require_dates


def read_gfz(path, start="2000-01-01", end="2010-12-31"):
    """Return interval-end Kp/ap and daily observed F10.7 tables."""
    kp_columns = [f"Kp{i}" for i in range(1, 9)]
    ap_columns = [f"ap{i}" for i in range(1, 9)]

    names = [
        "year", "month", "day", "days", "days_midday",
        "bartels_rotation", "bartels_day",
    ] + kp_columns + ap_columns + [
        "Ap_daily", "sunspot_number",
        "f107_obs_sfu", "f107_adj_sfu", "definitive_flag",
    ]

    table = pd.read_csv(
        path, sep=r"\s+", comment="#", header=None,
        encoding="utf-8-sig",
    )

    if table.empty or table.shape[1] != len(names):
        raise ValueError("Expected the inspected 28-column GFZ format.")

    table.columns = names
    table = table.apply(pd.to_numeric, errors="raise")
    table.index = pd.DatetimeIndex(
        pd.to_datetime(
            table[["year", "month", "day"]],
            utc=True,
            errors="raise",
        ),
        name="date_utc",
    )

    if (
        table.index.hasnans
        or table.index.has_duplicates
        or not table.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid GFZ date ordering.")

    expected = pd.date_range(start, end, freq="D", tz="UTC")
    if expected.empty:
        raise ValueError("Empty GFZ date selection.")

    _require_dates(table, expected, "GFZ calendar")
    table = table.reindex(expected)
    table.index.name = "date_utc"
    _check_time_table(table, "1D")

    columns = kp_columns + ap_columns + ["f107_obs_sfu"]
    table[columns] = table[columns].replace(-1, np.nan)

    if np.isinf(table[columns].to_numpy()).any():
        raise ValueError("Infinite GFZ driver values.")

    if (
        table[kp_columns].lt(0).to_numpy().any()
        or table[kp_columns].gt(9).to_numpy().any()
        or table[ap_columns].lt(0).to_numpy().any()
        or table[ap_columns].gt(400).to_numpy().any()
        or table["f107_obs_sfu"].dropna().le(0).any()
    ):
        raise ValueError("Unexpected GFZ driver ranges.")

    if not table["definitive_flag"].isin([1, 2]).all():
        raise ValueError("Selected GFZ Kp values are not definitive.")

    parts = []

    for interval in range(1, 9):
        part = table[[f"Kp{interval}", f"ap{interval}"]].copy()
        part.columns = ["kp", "ap"]
        part.index = part.index + pd.Timedelta(hours=3 * interval)
        parts.append(part)

    geomagnetic = pd.concat(parts).sort_index()
    geomagnetic.index.name = "bin_end_utc"

    solar = table[["f107_obs_sfu"]].copy()

    _check_time_table(geomagnetic, "3h")
    return geomagnetic, solar


def read_omni_dst(paths):
    """Read complete annual hourly OMNI files, preserving missing Dst."""
    paths = list(paths)

    if not paths:
        raise ValueError("At least one annual OMNI file is required.")

    parts = []

    for supplied_path in paths:
        path = Path(supplied_path)
        match = re.fullmatch(r"omni2_(\d{4})\.dat", path.name)

        if match is None:
            raise ValueError(f"Unexpected annual OMNI filename: {path.name}")

        year = int(match.group(1))
        table = pd.read_csv(path, sep=r"\s+", header=None, encoding="utf-8")

        if (
            table.empty
            or table.shape[1] not in {55, 56}
            or table.isna().to_numpy().any()
        ):
            raise ValueError(f"{path.name}: invalid OMNI record layout.")

        selected = table.iloc[:, [0, 1, 2, 40]].copy()
        selected.columns = ["year", "day_of_year", "hour", "dst_nt"]
        selected = selected.apply(pd.to_numeric, errors="raise")

        if (
            not np.isfinite(selected.to_numpy()).all()
            or not selected.mod(1).eq(0).to_numpy().all()
        ):
            raise ValueError(f"{path.name}: invalid integer fields.")

        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        stop = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")

        if (
            not selected["year"].eq(year).all()
            or not selected["day_of_year"].between(1, (stop - start).days).all()
            or not selected["hour"].between(0, 23).all()
        ):
            raise ValueError(f"{path.name}: invalid timestamp fields.")

        elapsed = (
            (selected["day_of_year"] - 1) * 24 + selected["hour"]
        )
        index = pd.DatetimeIndex(
            start + pd.to_timedelta(elapsed, unit="h"),
            name="hour_start_utc",
        )

        expected = pd.date_range(
            start, stop, freq="h", inclusive="left"
        )

        if not index.equals(expected):
            raise ValueError(f"{path.name}: incomplete or unordered hourly records.")

        result = selected[["dst_nt"]].copy()
        result.index = index
        result["dst_nt"] = result["dst_nt"].replace(99999, np.nan)
        parts.append(result)

    hourly = pd.concat(parts).sort_index()
    _check_time_table(hourly, "1h")
    return hourly


def aggregate_dst(hourly):
    """Require three valid hourly measurements per three-hour mean."""
    _check_time_table(hourly, "1h")

    if np.isinf(hourly["dst_nt"].to_numpy()).any():
        raise ValueError("Infinite hourly Dst values.")

    result = hourly.resample(
        "3h", closed="left", label="right", origin="start_day"
    ).agg(
        dst_mean_nt=("dst_nt", "mean"),
        dst_n_valid_hours=("dst_nt", "count"),
    )

    result.index.name = "bin_end_utc"
    result["dst_usable"] = result["dst_n_valid_hours"].eq(3)
    result.loc[~result["dst_usable"], "dst_mean_nt"] = np.nan

    if result["dst_n_valid_hours"].sum() != hourly["dst_nt"].notna().sum():
        raise ValueError("Dst aggregation failed count conservation.")

    return result
