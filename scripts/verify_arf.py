"""Verify ARF checkpoint recovery and frozen-reference online replay."""

import argparse
import gc
import json
import pickle
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from thermodensity.models.arf import (
    fit_arf,
    predict_arf,
    replay_online_arf,
)
from thermodensity.reference import ReferenceVerifier, read_json


def read_table(path, dtype=None):
    table = pd.read_csv(path, index_col="issue_time_utc", dtype=dtype)
    table.index = pd.to_datetime(table.index, utc=True, errors="raise")

    for column in ["target_end_utc", "latest_label_end_utc"]:
        if column in table:
            table[column] = pd.to_datetime(
                table[column], utc=True, errors="raise"
            )

    return table


class SimulatedInterruption(RuntimeError):
    pass


def stop_after_eight(completed, total):
    if completed == 8:
        raise SimulatedInterruption("Checkpoint saved; simulating interruption.")


def synthetic_checks(settings):
    issues = pd.date_range(
        "1999-01-01", periods=32, freq="3h",
        tz="UTC", name="issue_time_utc",
    )

    X = pd.DataFrame({
        "log_rho_3h": -27.0 + np.arange(32) * 0.001,
        "driver": np.arange(32, dtype=float) % 5,
    }, index=issues)

    target_log = X["log_rho_3h"] + 0.002 * X["driver"]

    targets = pd.DataFrame({
        "target_end_utc": issues + pd.Timedelta(hours=3),
        "target_log_rho": target_log,
        "target_rho_kg_m3": np.exp(target_log),
        "target_bin_usable": True,
    }, index=issues)

    cutoff = targets["target_end_utc"].max()

    uninterrupted = fit_arf(
        X, targets, issues, settings,
        target_end_cutoff=cutoff,
    )

    with TemporaryDirectory() as directory:
        fitting_checkpoint = Path(directory) / "fit.pkl"

        try:
            fit_arf(
                X, targets, issues, settings,
                target_end_cutoff=cutoff,
                checkpoint_path=fitting_checkpoint,
                checkpoint_every=8,
                progress=stop_after_eight,
            )
        except SimulatedInterruption:
            pass
        else:
            raise AssertionError("The fitting interruption did not occur.")

        resumed = fit_arf(
            X, targets, issues, settings,
            target_end_cutoff=cutoff,
            checkpoint_path=fitting_checkpoint,
            checkpoint_every=8,
        )

        expected = predict_arf(
            uninterrupted, X, issues, feature_columns=X.columns
        )
        actual = predict_arf(
            resumed, X, issues, feature_columns=X.columns
        )

        pd.testing.assert_frame_equal(actual, expected)

        stream_X = X.copy()
        stream_X.index = issues + pd.Timedelta(days=20)
        stream_issues = stream_X.index.delete([4, 10])
        labels = stream_X["log_rho_3h"] + 0.003

        baseline = replay_online_arf(
            uninterrupted, stream_X, labels, stream_issues,
            feature_columns=stream_X.columns,
        )

        online_checkpoint = Path(directory) / "online.pkl"

        try:
            replay_online_arf(
                uninterrupted, stream_X, labels, stream_issues,
                feature_columns=stream_X.columns,
                checkpoint_path=online_checkpoint,
                checkpoint_every=8,
                progress=stop_after_eight,
            )
        except SimulatedInterruption:
            pass
        else:
            raise AssertionError("The online interruption did not occur.")

        recovered = replay_online_arf(
            uninterrupted, stream_X, labels, stream_issues,
            feature_columns=stream_X.columns,
            checkpoint_path=online_checkpoint,
            checkpoint_every=8,
        )

        for original, restored in zip(baseline[:3], recovered[:3]):
            pd.testing.assert_frame_equal(original, restored)

        probe = stream_issues[5]
        available_at = probe + pd.Timedelta(hours=3)
        changed_labels = labels.copy()
        changed_labels.at[probe] += 0.25

        changed = replay_online_arf(
            uninterrupted, stream_X, changed_labels, stream_issues,
            feature_columns=stream_X.columns,
        )

        protected = stream_issues < available_at

        np.testing.assert_allclose(
            baseline[0].loc[protected, "arf_online_log_rho"],
            changed[0].loc[protected, "arf_online_log_rho"],
            rtol=0,
            atol=0,
        )

        original_updates = baseline[2].set_index("source_issue_utc")
        changed_updates = changed[2].set_index("source_issue_utc")

        np.testing.assert_allclose(
            changed_updates.at[probe, "observed_delta_log"]
            - original_updates.at[probe, "observed_delta_log"],
            0.25,
            rtol=0,
            atol=1e-12,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--reference-config", required=True)
    args = parser.parse_args()

    reference = read_json(args.reference_config)
    verifier = ReferenceVerifier(args.data_root, reference["recorded_data_root"])

    protocol = read_json(verifier.check(reference["files"]["protocol"]))
    inventory = read_json(verifier.check(reference["files"]["inventory"]))
    scoring = read_json(verifier.check(reference["files"]["scoring_manifest"]))

    for package, installed in {
        "river": version("river"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": version("scipy"),
    }.items():
        if installed != protocol["environment_versions"][package]:
            raise RuntimeError(f"Restore the frozen {package} version.")

    settings = protocol["model_settings"]["arf"]
    synthetic_checks(settings)

    print("Synthetic fitting interruption/resume: passed")
    print("Synthetic online interruption/resume: passed")
    print("Synthetic future-label causality check: passed")

    summaries = []

    for case in ["zero_delay", "delay3h"]:
        records = protocol["datasets"][case]
        features = read_table(verifier.check(records["features"]))
        targets = read_table(
            verifier.check(records["targets"]),
            dtype={"target_bin_usable": "boolean"},
        )

        model_entry = inventory["models"][case]["arf"]
        metadata = read_json(verifier.check(model_entry["metadata"]))

        checkpoint = verifier.check(
            model_entry["artifacts"]["arf_training_state.pkl"]
        )

        # Load only the user's own checksum-verified reference checkpoint.
        with checkpoint.open("rb") as handle:
            original_state = pickle.load(handle)

        if (
            original_state["binding"] != metadata["binding"]
            or metadata["binding"]["protocol_id"] != reference["reference_protocol_id"]
            or metadata["binding"]["case"] != case
            or metadata["binding"]["feature_columns"] != features.columns.tolist()
            or original_state["processed_rows"] != metadata["binding"]["fit_examples"]
            or pd.Timestamp(original_state["last_target_end_utc"])
            > pd.Timestamp(protocol["fit_target_end_cutoff_utc"])
        ):
            raise ValueError("Incompatible reference forest.")

        source = scoring["forecast_sources"][f"{case}/arf"]

        expected = read_table(verifier.check({
            "path": source["csv_path"],
            "sha256": source["csv_sha256"],
        }))

        forecast_metadata = read_json(verifier.check({
            "path": source["metadata_path"],
            "sha256": source["metadata_sha256"],
        }))

        source_directory = PurePosixPath(source["metadata_path"]).parent

        expected_trace = read_table(verifier.check({
            "path": str(source_directory / "arf_trace.csv"),
            "sha256": forecast_metadata["trace_sha256"],
        }))

        initial_model = original_state["model"]

        actual, trace, updates, state = replay_online_arf(
            initial_model,
            features,
            targets["target_log_rho"],
            expected.index,
            feature_columns=metadata["binding"]["feature_columns"],
        )

        if (
            not actual.index.equals(expected.index)
            or not actual["target_end_utc"].equals(expected["target_end_utc"])
        ):
            raise ValueError("Replayed forecast timestamps differ.")

        prediction_columns = [
            "arf_frozen_log_rho", "arf_frozen_rho_kg_m3",
            "arf_online_log_rho", "arf_online_rho_kg_m3",
        ]

        np.testing.assert_allclose(
            actual[prediction_columns],
            expected[prediction_columns],
            rtol=1e-10,
            atol=0,
        )

        for actual_column, expected_column in [
            ("updates_used", "updates_used"),
            ("latest_label_end_utc", "latest_label_end_utc"),
            ("drift_alarms", "test_drift_alarms"),
            ("warning_alarms", "test_warning_alarms"),
        ]:
            pd.testing.assert_series_equal(
                trace[actual_column],
                expected_trace[expected_column],
                check_names=False,
                check_dtype=False,
            )

        expected_update_path = verifier.check({
            "path": str(source_directory / "arf_update_audit.csv"),
            "sha256": forecast_metadata["update_audit_sha256"],
        })
        expected_updates = pd.read_csv(expected_update_path)

        for column in [
            "source_issue_utc", "label_available_utc", "applied_at_issue_utc"
        ]:
            expected_updates[column] = pd.to_datetime(
                expected_updates[column], utc=True, errors="raise"
            )

        pd.testing.assert_frame_equal(
            updates,
            expected_updates,
            check_dtype=False,
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )

        summaries.append({
            "case": case,
            "forecasts_compared": len(actual),
            "completed_label_updates_replayed": state["updates_used"],
            "pending_labels": len(state["pending"]),
            "forecast_equivalence": "passed",
            "state_trace_equivalence": "passed",
            "update_audit_equivalence": "passed",
        })

        print(f"{case}: reference replay passed.", flush=True)
        del initial_model, original_state, state
        gc.collect()

    print(json.dumps({
        "reference_checks": summaries,
        "real_pretest_forests_refitted": False,
        "performance_scores_recalculated": False,
        "original_artifacts_modified": False,
    }, indent=2))


if __name__ == "__main__":
    main()
