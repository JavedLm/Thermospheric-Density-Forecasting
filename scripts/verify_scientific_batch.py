"""Verify driver, empirical-model, and evaluation modules against the reference."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from thermodensity.data.champ import read_month
from thermodensity.data.drivers import read_gfz, read_omni_dst, aggregate_dst
from thermodensity.features import combine_geomagnetic, solar_quality_control
from thermodensity.models.empirical import (
    DRIVER_COLUMNS,
    prepare_forcing,
    trajectory_statistics,
    fit_log_bias,
    calibrate_online,
)
from thermodensity.evaluation import (
    metrics_by_regime,
    paired_block_bootstrap,
)
from thermodensity.reference import ReferenceVerifier, read_json


def read_table(path, index_column="issue_time_utc"):
    table = pd.read_csv(path, index_col=index_column)
    table.index = pd.to_datetime(table.index, utc=True, errors="raise")

    for column in [
        "target_end_utc", "f107_source_day_utc", "latest_label_end_utc"
    ]:
        if column in table:
            table[column] = pd.to_datetime(
                table[column], utc=True, errors="raise"
            )

    return table


def compare(actual, expected, rtol=1e-10, atol=0):
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
        check_freq=False,
        check_exact=False,
        rtol=rtol,
        atol=atol,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--reference-config", required=True)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    reference = read_json(args.reference_config)
    verifier = ReferenceVerifier(args.data_root, reference["recorded_data_root"])

    protocol_path = verifier.check(reference["files"]["protocol"])
    protocol = read_json(protocol_path)
    final_dir = protocol_path.parent

    inventory = read_json(verifier.check(reference["files"]["inventory"]))
    scoring_path = verifier.check(reference["files"]["scoring_manifest"])
    evaluation_dir = scoring_path.parent

    for package, installed in {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pymsis": version("pymsis"),
        "astropy": version("astropy"),
    }.items():
        if installed != protocol["environment_versions"][package]:
            raise RuntimeError(f"Restore the frozen {package} version.")

    processed = data_root / "thermosphere_processed"
    raw_drivers = data_root / "drivers_raw"

    kp_ap, solar = read_gfz(
        raw_drivers / "Kp_ap_Ap_SN_F107_since_1932.txt"
    )

    compare(
        kp_ap,
        read_table(
            processed / "gfz_kp_ap_3h_2000_2010.csv",
            "bin_end_utc",
        ),
    )
    compare(
        solar,
        read_table(
            processed / "gfz_f107_daily_2000_2010.csv",
            "date_utc",
        ),
    )

    hourly = read_omni_dst([
        raw_drivers / f"omni2_{year}.dat"
        for year in range(2000, 2011)
    ])
    dst = aggregate_dst(hourly)

    compare(
        hourly,
        read_table(
            processed / "omni_dst_hourly_2000_2010.csv",
            "hour_start_utc",
        ),
    )
    compare(
        dst,
        read_table(
            processed / "omni_dst_3h_2000_2010.csv",
            "bin_end_utc",
        ),
    )

    print("GFZ, hourly Dst, and three-hour Dst reference checks passed.", flush=True)

    known_records = protocol["datasets"]["known_trajectory"]
    known_features = read_table(verifier.check(known_records["features"]))
    targets = read_table(verifier.check(known_records["targets"]))

    rebuilt_forcing = prepare_forcing(
        known_features.index,
        combine_geomagnetic(kp_ap, dst),
        solar_quality_control(solar),
    )

    stored_forcing = read_table(
        verifier.check(protocol["supporting_sources"]["msis_forcing"])
    )

    compare(
        rebuilt_forcing[stored_forcing.columns],
        stored_forcing,
        rtol=1e-12,
        atol=1e-12,
    )

    print("Complete empirical-driver table matches the reference.", flush=True)

    known_prediction_dir = final_dir / "test_predictions" / "known_trajectory"
    raw_summary = read_json(known_prediction_dir / "nrlmsis_raw_summary.json")

    raw_forecasts = read_table(verifier.check({
        "path": raw_summary["forecast_path"],
        "sha256": raw_summary["forecast_sha256"],
    }))

    probe = raw_forecasts.index[0]
    frame = read_month(
        data_root / "CHAMP_data_v02" / f"CH_DNS_ACC_{probe:%Y-%m}_v02.zip"
    )

    if (
        probe < frame.index.min()
        or probe + pd.Timedelta(hours=3) > frame.index.max()
    ):
        raise ValueError("Chosen reference bin crosses the archive boundary.")

    statistics = trajectory_statistics(
        frame,
        pd.DatetimeIndex([probe]),
        rebuilt_forcing,
        protocol["model_settings"]["nrlmsis"],
    )

    if not statistics.index.equals(pd.DatetimeIndex([probe])):
        raise ValueError("Unexpected trajectory verification bin.")

    count = int(statistics.at[probe, "n_samples"])

    if count != int(raw_forecasts.at[probe, "n_target_samples"]):
        raise ValueError("Trajectory sample count differs.")

    np.testing.assert_allclose(
        statistics.at[probe, "msis_sum"] / count,
        raw_forecasts.at[probe, "msis_rho_kg_m3"],
        rtol=1e-6,
        atol=0,
    )

    np.testing.assert_allclose(
        statistics.at[probe, "observed_sum"] / count,
        targets.at[probe, "target_rho_kg_m3"],
        rtol=1e-9,
        atol=0,
    )

    del frame
    print("One complete NRLMSIS trajectory bin matches the reference.", flush=True)

    support = protocol["supporting_sources"]
    pretest = pd.concat([
        read_table(verifier.check(support["msis_pretest_train"])),
        read_table(verifier.check(support["msis_pretest_validation"])),
    ]).sort_index()

    coefficient = fit_log_bias(
        pretest,
        targets["target_log_rho"],
        target_end_cutoff=protocol["fit_target_end_cutoff_utc"],
    )

    calibration = read_json(
        verifier.check(inventory["nrlmsis_calibration"])
    )

    np.testing.assert_allclose(
        coefficient,
        calibration["mean_pretest_log_error"],
        rtol=1e-12,
        atol=1e-12,
    )

    alpha = protocol["model_settings"]["nrlmsis_calibration"]["online_alpha"]

    predictions, trace, updates, state = calibrate_online(
        raw_forecasts,
        targets["target_log_rho"],
        coefficient,
        alpha,
    )

    summary = read_json(known_prediction_dir / "nrlmsis_summary.json")

    expected_predictions = read_table(verifier.check({
        "path": str(known_prediction_dir / "nrlmsis.csv"),
        "sha256": summary["forecast_sha256"],
    }))

    compare(
        predictions,
        expected_predictions[predictions.columns],
        rtol=1e-10,
        atol=0,
    )

    expected_trace = read_table(verifier.check({
        "path": str(known_prediction_dir / "nrlmsis_online_trace.csv"),
        "sha256": summary["trace_sha256"],
    }))
    compare(trace, expected_trace, rtol=1e-10, atol=1e-12)

    update_path = verifier.check({
        "path": str(known_prediction_dir / "nrlmsis_update_audit.csv"),
        "sha256": summary["update_audit_sha256"],
    })
    expected_updates = pd.read_csv(update_path)

    for column in [
        "source_issue_utc", "label_available_utc", "applied_at_issue_utc"
    ]:
        expected_updates[column] = pd.to_datetime(
            expected_updates[column], utc=True, errors="raise"
        )

    compare(updates, expected_updates, rtol=1e-10, atol=1e-12)

    if state["updates_applied"] != summary["label_updates_applied"]:
        raise ValueError("Online empirical update count differs.")

    print("Pretest bias and complete online empirical replay match.", flush=True)

    # Ensure calibration cannot fit labels from after the pretest cutoff.
    try:
        fit_log_bias(
            raw_forecasts.iloc[:1],
            targets["target_log_rho"],
            target_end_cutoff=protocol["fit_target_end_cutoff_utc"],
        )
    except ValueError as error:
        if "cutoff" not in str(error):
            raise
    else:
        raise AssertionError("Calibration accepted post-cutoff labels.")

    # A changed future label must not affect earlier synthetic forecasts.
    toy_ids = pd.date_range(
        "2008-01-01", periods=8, freq="3h", tz="UTC",
        name="issue_time_utc",
    )
    toy = pd.DataFrame({
        "target_end_utc": toy_ids + pd.Timedelta(hours=3),
        "msis_log_rho": -27.0,
    }, index=toy_ids)

    labels = pd.Series(-27.0, index=toy_ids)
    altered = labels.copy()
    altered.iloc[3] += 0.25

    original = calibrate_online(toy, labels, coefficient, alpha)[0]
    changed = calibrate_online(toy, altered, coefficient, alpha)[0]

    np.testing.assert_allclose(
        original["msis_online_log_rho"].iloc[:4],
        changed["msis_online_log_rho"].iloc[:4],
        rtol=0,
        atol=0,
    )
    np.testing.assert_allclose(
        changed["msis_online_log_rho"].iloc[4]
        - original["msis_online_log_rho"].iloc[4],
        alpha * 0.25,
        rtol=0,
        atol=1e-12,
    )

    print("Calibration cutoff and synthetic causality checks passed.", flush=True)

    tabular_models = {
        "Persistence": "persistence",
        "Gradient boosting": "gb",
        "ARF frozen": "arf_frozen",
        "ARF online": "arf_online",
    }
    common_models = {**tabular_models, "LSTM": "lstm"}
    known_models = {
        "GB: known trajectory": "gb",
        "NRLMSISE-00: raw": "msis",
        "NRLMSISE-00: fixed calibration": "msis_cal",
        "NRLMSISE-00: online calibration": "msis_online",
    }

    comparisons = [
        ("zero_delay", "full_tabular", tabular_models),
        ("zero_delay", "lstm_common", common_models),
        ("delay3h", "full_tabular", tabular_models),
        ("delay3h", "lstm_common", common_models),
        ("known_trajectory", "full_tabular", known_models),
    ]

    expected_metrics = pd.read_csv(
        verifier.check(reference["files"]["test_metrics"]),
        index_col=["case", "cohort", "model", "regime"],
    )

    common_frames = {}

    for case, cohort, models in comparisons:
        table = read_table(evaluation_dir / f"{case}_{cohort}.csv")
        metrics = metrics_by_regime(table, models)

        expected = expected_metrics.xs(
            (case, cohort), level=["case", "cohort"]
        )

        compare(metrics, expected, rtol=1e-9, atol=0)

        if cohort == "lstm_common":
            common_frames[case] = table

    print("All five final metric tables match the frozen results.", flush=True)

    model_columns = {
        "persistence": "persistence_log_rho",
        "gradient_boosting": "gb_log_rho",
        "lstm": "lstm_log_rho",
        "arf_frozen": "arf_frozen_log_rho",
        "arf_online": "arf_online_log_rho",
    }
    display_names = {
        "persistence": "Persistence",
        "gradient_boosting": "GB",
        "lstm": "LSTM",
        "arf_frozen": "ARF frozen",
        "arf_online": "ARF online",
    }

    intervals, counts = paired_block_bootstrap(
        common_frames,
        model_columns,
        protocol["uncertainty"],
        anchor=protocol["test_start_utc"],
        display_names=display_names,
    )

    expected_intervals = pd.read_csv(
        verifier.check(reference["files"]["paired_intervals"])
    )
    expected_counts = pd.read_csv(
        verifier.check(reference["files"]["block_counts"])
    )

    compare(intervals, expected_intervals, rtol=1e-9, atol=1e-12)
    compare(counts, expected_counts)

    print(json.dumps({
        "driver_readers": "passed",
        "empirical_forcing": "passed",
        "single_trajectory_bin": "passed",
        "pretest_bias_calibration": "passed",
        "online_empirical_forecasts_compared": len(predictions),
        "online_update_audit": "passed",
        "metric_tables_compared": len(comparisons),
        "bootstrap_intervals_compared": len(intervals),
        "models_retrained": False,
        "reference_files_modified": False,
    }, indent=2))


if __name__ == "__main__":
    main()
