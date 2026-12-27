"""Read monthly CHAMP density archives and form UTC three-hour averages."""

from dataclasses import dataclass
from datetime import timezone
from pathlib import Path, PurePosixPath
from typing import Sequence
from zipfile import ZipFile

import numpy as np
import pandas as pd
from astropy.time import Time


COLUMNS = [
    "date", "time", "time_system",
    "altitude_m", "longitude_deg", "latitude_deg",
    "local_solar_time_h", "argument_latitude_deg",
    "rho_kg_m3", "rho_orbit_mean_kg_m3",
    "flag_rho", "flag_rho_orbit_mean",
]

MEAN_FIELDS = {
    "rho_3h_kg_m3": "rho_kg_m3",
    "altitude_km_mean": "altitude_km",
    "latitude_deg_mean": "latitude_deg",
    "abs_latitude_deg_mean": "abs_latitude_deg",
    "lst_sin_mean": "lst_sin",
    "lst_cos_mean": "lst_cos",
    "longitude_sin_mean": "longitude_sin",
    "longitude_cos_mean": "longitude_cos",
}

RESAMPLE_OPTIONS = {
    "rule": "3h",
    "closed": "left",
    "label": "right",
    "origin": "start_day",
}

EXPECTED_SAMPLES = 1080


@dataclass(frozen=True)
class MonthlySummary:
    statistics: pd.DataFrame
    first_timestamp: pd.Timestamp
    last_timestamp: pd.Timestamp


def _check_timestamps(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError("No observations found.")

    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("Expected a DatetimeIndex.")

    if (
        frame.index.hasnans
        or frame.index.has_duplicates
        or not frame.index.is_monotonic_increasing
        or str(frame.index.tz) != "UTC"
    ):
        raise ValueError("Expected unique, ordered, nonmissing UTC timestamps.")


def read_month(path: str | Path) -> pd.DataFrame:
    """Read one monthly ZIP without extracting or modifying its contents."""
    path = Path(path)
    expected_name = path.stem + ".txt"

    with ZipFile(path) as archive:
        matches = [
            entry.filename
            for entry in archive.infolist()
            if not entry.is_dir()
            and PurePosixPath(entry.filename).name == expected_name
            and not any(
                part in {"__MACOSX", "_MACOSX"}
                for part in PurePosixPath(entry.filename).parts
            )
        ]

        if len(matches) != 1:
            raise ValueError(
                f"{path.name}: expected one {expected_name}; found {matches}"
            )

        with archive.open(matches[0]) as handle:
            frame = pd.read_csv(
                handle,
                sep=r"\s+",
                comment="#",
                header=None,
                encoding="utf-8-sig",
            )

    if frame.empty or frame.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: unexpected shape {frame.shape}.")

    frame.columns = COLUMNS

    for column in COLUMNS[3:]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    if not frame["time_system"].eq("GPS").all():
        raise ValueError(f"{path.name}: unexpected or missing time system.")

    for flag in ["flag_rho", "flag_rho_orbit_mean"]:
        unknown = frame[flag].notna() & ~frame[flag].isin([0, 1])
        if unknown.any():
            raise ValueError(f"{path.name}: unexpected {flag} values.")

    gps_calendar = pd.to_datetime(
        frame["date"] + " " + frame["time"],
        format="%Y-%m-%d %H:%M:%S.%f",
        errors="raise",
    )

    if gps_calendar.isna().any():
        raise ValueError(f"{path.name}: missing timestamps.")

    gps_seconds = (
        gps_calendar - pd.Timestamp("1980-01-06")
    ).dt.total_seconds().to_numpy()

    frame.index = pd.DatetimeIndex(
        Time(gps_seconds, format="gps").utc.to_datetime(
            timezone=timezone.utc,
            leap_second_strict="raise",
        ),
        name="timestamp_utc",
    )

    _check_timestamps(frame)

    median_step = (
        frame.index.to_series().diff().dt.total_seconds().median()
    )

    if not np.isclose(median_step, 10.0):
        raise ValueError(
            f"{path.name}: unexpected median cadence {median_step} seconds."
        )

    return frame.drop(columns=["date", "time", "time_system"])


def summarize_month(frame: pd.DataFrame) -> MonthlySummary:
    """Return additive sums/counts; retain bins with no valid density."""
    _check_timestamps(frame)

    valid = (
        frame["flag_rho"].eq(0)
        & np.isfinite(frame["rho_kg_m3"])
        & frame["rho_kg_m3"].gt(0)
    )

    columns = [
        "rho_kg_m3", "altitude_m", "longitude_deg",
        "latitude_deg", "local_solar_time_h",
    ]
    retained = frame.loc[valid, columns]

    if not np.isfinite(retained.to_numpy()).all():
        raise ValueError("Nonfinite geometry in nominal density observations.")

    if (
        retained["altitude_m"].le(0).any()
        or not retained["latitude_deg"].between(-90, 90).all()
        or not retained["longitude_deg"].between(-180, 360).all()
        or not retained["local_solar_time_h"].between(0, 24).all()
    ):
        raise ValueError("Out-of-range geometry in retained observations.")

    # Keep the raw timeline while removing invalid observations' contributions.
    values = frame[columns].copy()
    values.loc[~valid, :] = np.nan

    values["altitude_km"] = values["altitude_m"] / 1000
    values["abs_latitude_deg"] = values["latitude_deg"].abs()

    lst_angle = 2 * np.pi * values["local_solar_time_h"] / 24
    values["lst_sin"] = np.sin(lst_angle)
    values["lst_cos"] = np.cos(lst_angle)

    lon_angle = np.deg2rad(values["longitude_deg"])
    values["longitude_sin"] = np.sin(lon_angle)
    values["longitude_cos"] = np.cos(lon_angle)

    statistics = (
        values[list(MEAN_FIELDS.values())]
        .resample(**RESAMPLE_OPTIONS)
        .sum()
    )

    statistics["n_raw"] = frame.resample(**RESAMPLE_OPTIONS).size()
    statistics["n_valid"] = (
        values["rho_kg_m3"].resample(**RESAMPLE_OPTIONS).count()
    )
    statistics.index.name = "bin_end_utc"

    if (
        statistics["n_raw"].sum() != len(frame)
        or statistics["n_valid"].sum() != valid.sum()
    ):
        raise ValueError("Monthly aggregation failed count conservation.")

    return MonthlySummary(
        statistics=statistics,
        first_timestamp=frame.index[0],
        last_timestamp=frame.index[-1],
    )


def merge_summaries(summaries: Sequence[MonthlySummary]) -> pd.DataFrame:
    """Combine nonoverlapping archives before calculating final means."""
    if not summaries:
        raise ValueError("At least one monthly summary is required.")

    ordered = sorted(summaries, key=lambda item: item.first_timestamp)

    for previous, current in zip(ordered, ordered[1:]):
        if current.first_timestamp <= previous.last_timestamp:
            raise ValueError("Source observations overlap between summaries.")

    expected_raw = sum(
        item.statistics["n_raw"].sum() for item in ordered
    )
    expected_valid = sum(
        item.statistics["n_valid"].sum() for item in ordered
    )

    combined = (
        pd.concat([item.statistics for item in ordered])
        .groupby(level=0, sort=True)
        .sum()
    )

    timeline = pd.date_range(
        combined.index.min(),
        combined.index.max(),
        freq="3h",
        name="bin_end_utc",
    )
    combined = combined.reindex(timeline, fill_value=0)

    result = combined[["n_raw", "n_valid"]].astype("int64").copy()

    if (
        result["n_raw"].sum() != expected_raw
        or result["n_valid"].sum() != expected_valid
        or result["n_valid"].gt(result["n_raw"]).any()
    ):
        raise ValueError("Combined aggregation failed count conservation.")

    denominator = combined["n_valid"].replace(0, np.nan)

    for output_name, source_name in MEAN_FIELDS.items():
        result[output_name] = combined[source_name] / denominator

    result["sample_coverage"] = result["n_valid"] / EXPECTED_SAMPLES
    result["log_rho_3h"] = np.log(result["rho_3h_kg_m3"])

    return result
