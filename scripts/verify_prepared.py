"""Verify cleanly prepared datasets against the frozen reference."""

from pathlib import Path
from importlib.metadata import version
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from thermodensity._pipeline_io import (
    read_json,
    read_time_csv,
    save_json,
    sha256_file,
    verified_artifact,
)
from thermodensity.preparation import _code_signature
from thermodensity.reference import ReferenceVerifier


BOOLEAN_COLUMNS = {
    "eligible", "features_complete", "target_available",
    "target_bin_usable", "target_is_storm", "bin_usable",
    "burst_flag", "daily_value_replaced", "f107_prev_day_replaced",
    "dst_usable", "fit_tabular", "test_tabular",
    "fit_lstm", "test_lstm", "reference_eligible",
    "msis_drivers_complete",
}

EXACT_NUMERIC_COLUMNS = {
    "n_raw", "n_valid", "dst_n_valid_hours",
    "f107_81d_n_days", "f107_81d_burst_days",
}


def load_time(path, index_column="issue_time_utc"):
    header = pd.read_csv(path, nrows=0)
    dtype = {
        column: "boolean"
        for column in header.columns
        if column in BOOLEAN_COLUMNS
    }

    table = read_time_csv(
        path,
        index_column=index_column,
        dtype=dtype,
    )

    for column in ["geomag_source_end_utc", "f107_source_day_utc"]:
        if column in table:
            table[column] = pd.to_datetime(
                table[column], utc=True, errors="raise"
            )

    return table


def index_digest(index):
    text = "\n".join(timestamp.isoformat() for timestamp in index)
    return hashlib.sha256(text.encode()).hexdigest()


def compare_tables(actual, expected, label):
    if not actual.index.equals(expected.index):
        raise ValueError(f"{label}: timestamps differ.")

    if actual.columns.tolist() != expected.columns.tolist():
        raise ValueError(f"{label}: columns or their order differ.")

    for column in expected.columns:
        left = actual[column]
        right = expected[column]

        exact = (
            column in BOOLEAN_COLUMNS
            or column in EXACT_NUMERIC_COLUMNS
            or not pd.api.types.is_numeric_dtype(right.dtype)
            or pd.api.types.is_integer_dtype(right.dtype)
        )

        if exact:
            pd.testing.assert_series_equal(
                left,
                right,
                check_dtype=False,
                check_freq=False,
                check_exact=True,
                obj=f"{label}/{column}",
            )
        else:
            # Density values are tiny: never use a large absolute tolerance.
            density_units = "rho" in column and "log" not in column

            pd.testing.assert_series_equal(
                left,
                right,
                check_dtype=False,
                check_freq=False,
                check_exact=False,
                rtol=1e-9 if density_units else 1e-10,
                atol=0 if density_units else 1e-10,
                obj=f"{label}/{column}",
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--reference-config", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    reference_config_path = Path(args.reference_config).resolve()

    manifest_path = run_dir / "prepared_manifest.json"
    binding_path = run_dir / "run_binding.json"

    manifest = read_json(manifest_path)
    binding = read_json(binding_path)
    reference = read_json(reference_config_path)

    if (
        manifest["schema_version"] != 1
        or manifest["stage"] != "raw_to_features_v1"
        or manifest["binding_sha256"] != sha256_file(binding_path)
        or binding["package_source_sha256"] != _code_signature()
        or Path(binding["data_root"]).resolve() != data_root
    ):
        raise ValueError("Preparation binding or implementation differs.")

    for package, installed in {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": version("scikit-learn"),
        "astropy": version("astropy"),
        "pymsis": version("pymsis"),
    }.items():
        if installed != binding["versions"][package]:
            raise RuntimeError(f"Restore the preparation version of {package}.")

    verifier = ReferenceVerifier(
        data_root,
        reference["recorded_data_root"],
    )

    protocol_path = verifier.check(reference["files"]["protocol"])
    protocol = read_json(protocol_path)
    inventory = read_json(verifier.check(reference["files"]["inventory"]))
    scoring = read_json(verifier.check(reference["files"]["scoring_manifest"]))

    protocol_id = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()[:16]

    if (
        protocol_id != reference["reference_protocol_id"]
        or binding["configuration"]["reference_protocol_id"] != protocol_id
    ):
        raise ValueError("Reference protocol identifiers differ.")

    scientific_keys = [
        "fit_start_utc",
        "fit_target_end_cutoff_utc",
        "test_start_utc",
        "test_interval_end_limit_utc",
        "forecast_horizon_hours",
        "density_min_coverage",
        "model_settings",
        "metrics",
        "uncertainty",
        "environment_versions",
    ]

    for key in scientific_keys:
        if binding["configuration"][key] != protocol[key]:
            raise ValueError(f"Prepared configuration changed the frozen {key}.")

    for record in manifest["artifacts"].values():
        verified_artifact(record, run_dir)

    compared = []
    ancillary_reference_hashes = {}

    def compare_registered_artifact(name, reference_record, index_column):
        actual = load_time(
            verified_artifact(manifest["artifacts"][name], run_dir),
            index_column,
        )
        expected = load_time(
            verifier.check(reference_record),
            index_column,
        )
        compare_tables(actual, expected, name)
        compared.append(name)

    compare_registered_artifact(
        "screened_density",
        protocol["supporting_sources"]["density_reference"],
        "bin_end_utc",
    )
    compare_registered_artifact(
        "solar_daily_qc",
        protocol["supporting_sources"]["solar_quality_control"],
        "date_utc",
    )
    compare_registered_artifact(
        "msis_forcing",
        protocol["supporting_sources"]["msis_forcing"],
        "issue_time_utc",
    )

    # These original intermediate tables supplement the frozen registrations.
    ancillary = [
        ("raw_density", "champ_density_3h.csv", "bin_end_utc"),
        ("gfz_kp_ap_3h", "gfz_kp_ap_3h_2000_2010.csv", "bin_end_utc"),
        ("gfz_f107_daily", "gfz_f107_daily_2000_2010.csv", "date_utc"),
        ("dst_hourly", "omni_dst_hourly_2000_2010.csv", "hour_start_utc"),
        ("dst_3h", "omni_dst_3h_2000_2010.csv", "bin_end_utc"),
    ]

    for artifact_name, filename, index_column in ancillary:
        original_path = data_root / "thermosphere_processed" / filename
        original_hash = sha256_file(original_path)

        actual = load_time(
            verified_artifact(
                manifest["artifacts"][artifact_name], run_dir
            ),
            index_column,
        )
        expected = load_time(original_path, index_column)

        compare_tables(actual, expected, artifact_name)

        if sha256_file(original_path) != original_hash:
            raise ValueError(f"Reference changed during verification: {filename}")

        ancillary_reference_hashes[filename] = original_hash
        compared.append(artifact_name)

    case_summaries = []

    if set(manifest["datasets"]) != set(protocol["datasets"]):
        raise ValueError("Prepared experiment cases differ from the protocol.")

    for case, reference_records in protocol["datasets"].items():
        prepared_records = manifest["datasets"][case]

        roles = ["features", "targets", "partition"]
        if "base_features" in reference_records:
            roles.append("base_features")

        for role in roles:
            actual = load_time(
                verified_artifact(prepared_records[role], run_dir)
            )
            expected = load_time(
                verifier.check(reference_records[role])
            )

            compare_tables(actual, expected, f"{case}/{role}")
            compared.append(f"{case}/{role}")

        actual_cohort = load_time(
            verified_artifact(prepared_records["cohorts"], run_dir)
        )
        reference_cohort_path = protocol_path.parent / "cohorts" / f"{case}.csv"
        reference_cohort = load_time(reference_cohort_path)

        compare_tables(
            actual_cohort,
            reference_cohort,
            f"{case}/cohorts",
        )
        compared.append(f"{case}/cohorts")

        # Bind the cohort masks to registered fit and forecast metadata.
        families = [("tabular", "gradient_boosting", "tabular_static")]

        if "base_features" in reference_records:
            families.append(("lstm", "lstm", "lstm_static"))

        for family, model_name, component in families:
            fit_ids = actual_cohort.index[
                actual_cohort[f"fit_{family}"]
            ]
            test_ids = actual_cohort.index[
                actual_cohort[f"test_{family}"]
            ]

            model_entry = inventory["models"][case][model_name]
            model_metadata = read_json(
                verifier.check(model_entry["metadata"])
            )
            model_binding = model_metadata["binding"]

            if (
                model_binding["protocol_id"] != protocol_id
                or model_binding["case"] != case
                or model_binding["fit_examples"] != len(fit_ids)
                or model_binding["fit_index_sha256"] != index_digest(fit_ids)
            ):
                raise ValueError(f"{case}/{family}: fitting cohort differs.")

            source = scoring["forecast_sources"][f"{case}/{component}"]
            forecast_metadata = read_json(verifier.check({
                "path": source["metadata_path"],
                "sha256": source["metadata_sha256"],
            }))

            if (
                forecast_metadata["binding"]["protocol_id"] != protocol_id
                or forecast_metadata["binding"]["case"] != case
                or forecast_metadata["n_forecasts"] != len(test_ids)
                or forecast_metadata["binding"]["test_index_sha256"]
                != index_digest(test_ids)
            ):
                raise ValueError(f"{case}/{family}: holdout cohort differs.")

        row = {
            "case": case,
            "pretest_tabular": int(actual_cohort["fit_tabular"].sum()),
            "test_tabular": int(actual_cohort["test_tabular"].sum()),
        }

        if "fit_lstm" in actual_cohort:
            row["pretest_lstm"] = int(actual_cohort["fit_lstm"].sum())
            row["test_lstm"] = int(actual_cohort["test_lstm"].sum())

        case_summaries.append(row)
        print(f"{case}: all prepared tables and cohorts match.", flush=True)

    for case, delay in [("zero_delay", 0), ("delay3h", 3)]:
        timing = load_time(
            verified_artifact(
                manifest["artifacts"][f"{case}_timing"], run_dir
            )
        )

        np.testing.assert_array_equal(
            timing["geomag_source_end_utc"].to_numpy(),
            (timing.index - pd.Timedelta(hours=delay)).to_numpy(),
        )
        np.testing.assert_array_equal(
            timing["f107_source_day_utc"].to_numpy(),
            (timing.index.normalize() - pd.Timedelta(days=1)).to_numpy(),
        )

    # Recheck registered prepared artifacts before marking verification complete.
    for record in manifest["artifacts"].values():
        verified_artifact(record, run_dir)

    report = {
        "status": "passed",
        "reference_protocol_id": protocol_id,
        "prepared_manifest_sha256": sha256_file(manifest_path),
        "run_binding_sha256": sha256_file(binding_path),
        "reference_config_sha256": sha256_file(reference_config_path),
        "verifier_sha256": sha256_file(Path(__file__)),
        "package_source_sha256": _code_signature(),
        "tables_compared": compared,
        "ancillary_reference_sha256": ancillary_reference_hashes,
        "case_summary": case_summaries,
        "timestamps_counts_and_flags": "exact comparison",
        "density_comparison": "relative tolerance 1e-9; absolute tolerance zero",
        "other_floats": "relative and absolute tolerances 1e-10",
        "models_trained": False,
        "test_scores_calculated": False,
    }

    report_path = run_dir / "reference_verification.json"
    save_json(report_path, report)

    print(json.dumps({
        "status": report["status"],
        "tables_compared": len(compared),
        "case_summary": case_summaries,
        "verification_report": str(report_path),
        "models_trained": False,
        "test_scores_calculated": False,
    }, indent=2))


if __name__ == "__main__":
    main()
