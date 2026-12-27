"""Paired forecasting metrics and occupied-calendar-block uncertainty."""

import warnings

import numpy as np
import pandas as pd

from .datasets import HORIZON, _utc_boundary


def _check_labels(table):
    if (
        table.empty
        or not isinstance(table.index, pd.DatetimeIndex)
        or table.index.hasnans
        or table.index.has_duplicates
        or not table.index.is_monotonic_increasing
        or str(table.index.tz) != "UTC"
    ):
        raise ValueError("Invalid evaluation timeline.")

    if not np.array_equal(
        table["target_end_utc"].to_numpy(),
        (table.index + HORIZON).to_numpy(),
    ):
        raise ValueError("Incorrect evaluation target horizon.")

    columns = ["target_log_rho", "target_kp"]

    if not np.isfinite(table[columns].to_numpy()).all():
        raise ValueError("Invalid evaluation labels.")

    if not table["target_kp"].between(0, 9).all():
        raise ValueError("Invalid target activity levels.")


def metrics_by_regime(table, model_prefixes, storm_threshold=5.0):
    """Score all models on identical rows; empty regimes have undefined metrics."""
    _check_labels(table)

    if not 0 <= storm_threshold <= 9:
        raise ValueError("Invalid storm threshold.")

    required = ["target_rho_kg_m3"] + [
        f"{prefix}_{suffix}"
        for prefix in model_prefixes.values()
        for suffix in ["rho_kg_m3", "log_rho"]
    ]

    if not np.isfinite(table[required].to_numpy()).all():
        raise ValueError("Invalid prediction or density values.")

    for prefix in ["target"] + list(model_prefixes.values()):
        density = table[f"{prefix}_rho_kg_m3"]
        if density.le(0).any():
            raise ValueError("Nonpositive density in evaluation.")

        if not np.allclose(
            table[f"{prefix}_log_rho"],
            np.log(density),
            rtol=0,
            atol=1e-10,
        ):
            raise ValueError("Density and log-density columns disagree.")

    groups = {
        "All": table,
        "Non-storm": table.loc[table["target_kp"] < storm_threshold],
        "Storm": table.loc[table["target_kp"] >= storm_threshold],
    }
    rows = []

    for name, prefix in model_prefixes.items():
        for regime, group in groups.items():
            row = {
                "model": name,
                "regime": regime,
                "n_examples": len(group),
                "mae_kg_m3": np.nan,
                "rmse_kg_m3": np.nan,
                "rmse_log": np.nan,
                "mean_log_error": np.nan,
            }

            if group.empty:
                warnings.warn(
                    f"{regime}: no examples; metrics are undefined.",
                    stacklevel=2,
                )
            else:
                error = (
                    group[f"{prefix}_rho_kg_m3"]
                    - group["target_rho_kg_m3"]
                )
                log_error = (
                    group[f"{prefix}_log_rho"]
                    - group["target_log_rho"]
                )

                row.update({
                    "mae_kg_m3": error.abs().mean(),
                    "rmse_kg_m3": np.sqrt(np.mean(error**2)),
                    "rmse_log": np.sqrt(np.mean(log_error**2)),
                    "mean_log_error": log_error.mean(),
                })

            rows.append(row)

    return pd.DataFrame(rows).set_index(["model", "regime"])


def paired_block_bootstrap(
    frames,
    model_columns,
    settings,
    *,
    anchor,
    display_names=None,
    storm_threshold=5.0,
):
    """Resample paired occupied time blocks, separately within each regime."""
    if not frames or not model_columns:
        raise ValueError("At least one case and model are required.")

    if not 0 <= storm_threshold <= 9:
        raise ValueError("Invalid storm threshold.")

    display_names = display_names or {}
    first = next(iter(frames.values()))
    _check_labels(first)

    for table in frames.values():
        _check_labels(table)

        if not table.index.equals(first.index):
            raise ValueError("Bootstrap cases have different cohorts.")

        if not np.array_equal(
            table[["target_log_rho", "target_kp"]].to_numpy(),
            first[["target_log_rho", "target_kp"]].to_numpy(),
        ):
            raise ValueError("Bootstrap cases have different observed labels.")

        if not np.isfinite(table[list(model_columns.values())].to_numpy()).all():
            raise ValueError("Invalid bootstrap predictions.")

    anchor = _utc_boundary(anchor)
    if (first.index < anchor).any():
        raise ValueError("Forecasts precede the bootstrap anchor.")

    block_days = sorted(set(
        [settings["primary_block_days"]]
        + settings["sensitivity_block_days"]
    ))

    replicates = settings["replicates"]
    minimum_blocks = settings["minimum_blocks"]

    if (
        not isinstance(replicates, int)
        or replicates < 1
        or not isinstance(minimum_blocks, int)
        or minimum_blocks < 2
        or any(not isinstance(days, int) or days < 1 for days in block_days)
    ):
        raise ValueError("Invalid bootstrap settings.")

    pairs = settings["primary_pairs"]

    for candidate, reference in pairs:
        if candidate not in model_columns or reference not in model_columns:
            raise ValueError("Unknown bootstrap comparison model.")

    errors = pd.DataFrame({
        f"{case}|{model}": table[column] - table["target_log_rho"]
        for case, table in frames.items()
        for model, column in model_columns.items()
    })

    columns = errors.columns.tolist()
    positions = {name: position for position, name in enumerate(columns)}

    masks = {
        "All": pd.Series(True, index=first.index),
        "Non-storm": first["target_kp"] < storm_threshold,
        "Storm": first["target_kp"] >= storm_threshold,
    }

    rng = np.random.default_rng(settings["seed"])
    rows = []
    counts_report = []

    for days in block_days:
        width = pd.Timedelta(days=days)

        for regime, mask in masks.items():
            selected = errors.loc[mask]
            losses = selected.pow(2)
            losses["n_forecasts"] = 1
            block_ids = (selected.index - anchor) // width
            statistics = losses.groupby(block_ids, sort=True).sum()

            n_blocks = len(statistics)
            n_forecasts = len(selected)
            point = np.full(len(columns), np.nan)
            boot = None

            if n_forecasts:
                counts = statistics["n_forecasts"].to_numpy(dtype=np.int64)
                sums = statistics[columns].to_numpy(dtype=float)
                point = np.sqrt(sums.sum(axis=0) / counts.sum())

                if counts.sum() != n_forecasts:
                    raise ValueError("Bootstrap aggregation lost observations.")

                if n_blocks >= minimum_blocks:
                    draws = rng.integers(
                        0, n_blocks, size=(replicates, n_blocks)
                    )
                    boot = np.sqrt(
                        sums[draws].sum(axis=1)
                        / counts[draws].sum(axis=1)[:, None]
                    )

            if n_blocks < minimum_blocks:
                warnings.warn(
                    f"{regime}, {days} days: uncertainty unavailable.",
                    stacklevel=2,
                )
            elif n_blocks < settings["warn_below_blocks"]:
                warnings.warn(
                    f"{regime}, {days} days: only {n_blocks} occupied blocks.",
                    stacklevel=2,
                )

            counts_report.append({
                "block_days": days,
                "regime": regime,
                "n_forecasts": n_forecasts,
                "occupied_blocks": n_blocks,
            })

            for case in frames:
                for candidate, reference in pairs:
                    c = positions[f"{case}|{candidate}"]
                    r = positions[f"{case}|{reference}"]
                    low, high = np.nan, np.nan
                    contains_zero = pd.NA
                    status = "insufficient_blocks"

                    if boot is not None:
                        low, high = np.quantile(
                            boot[:, c] - boot[:, r], [0.025, 0.975]
                        )
                        contains_zero = bool(low <= 0 <= high)
                        status = "estimated"

                    rows.append({
                        "case": case,
                        "block_days": days,
                        "regime": regime,
                        "comparison": (
                            f"{display_names.get(candidate, candidate)} minus "
                            f"{display_names.get(reference, reference)}"
                        ),
                        "candidate": candidate,
                        "reference": reference,
                        "n_forecasts": n_forecasts,
                        "occupied_blocks": n_blocks,
                        "delta_log_rmse": point[c] - point[r],
                        "interval_95_low": low,
                        "interval_95_high": high,
                        "interval_contains_zero": contains_zero,
                        "status": status,
                    })

    return pd.DataFrame(rows), pd.DataFrame(counts_report)
