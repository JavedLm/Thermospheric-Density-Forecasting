"""Verify packaged cohorts and sequence preparation against reference artifacts."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

from thermodensity.datasets import (
    fit_sequence_scaler,
    make_final_cohorts,
    make_partition,
    make_sequence_inputs,
    residual_targets,
    sequence_eligibility,
)
from thermodensity.reference import ReferenceVerifier, read_json


def read_table(path, dtype=None):
    table = pd.read_csv(path, index_col="issue_time_utc", dtype=dtype)
    table.index = pd.to_datetime(table.index, utc=True, errors="raise")

    if "target_end_utc" in table:
        table["target_end_utc"] = pd.to_datetime(
            table["target_end_utc"], utc=True, errors="raise"
        )

    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--reference-config", required=True)
    args = parser.parse_args()

    reference = read_json(args.reference_config)
    verifier = ReferenceVerifier(args.data_root, reference["recorded_data_root"])

    protocol_path = verifier.check(reference["files"]["protocol"])
    protocol = read_json(protocol_path)
    inventory = read_json(verifier.check(reference["files"]["inventory"]))

    for package, installed in {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }.items():
        if installed != protocol["environment_versions"][package]:
            raise RuntimeError(f"Restore the frozen {package} version.")

    sequence_length = protocol["model_settings"]["lstm"]["settings"][
        "sequence_length"
    ]
    summary = []

    for case, records in protocol["datasets"].items():
        features = read_table(verifier.check(records["features"]))
        targets = read_table(
            verifier.check(records["targets"]),
            dtype={"target_bin_usable": "boolean"},
        )
        partition = read_table(
            verifier.check(records["partition"]),
            dtype={"eligible": "boolean"},
        )
        config = read_json(verifier.check(records["config"]))

        rebuilt_partition = make_partition(
            features,
            targets,
            config["split_target_interval_boundaries_utc"],
        )

        columns = [
            "split", "features_complete", "target_available", "eligible"
        ]

        pd.testing.assert_frame_equal(
            rebuilt_partition[columns],
            partition[columns],
            check_dtype=False,
        )

        base = None
        cohort_types = {
            "fit_tabular": "boolean",
            "test_tabular": "boolean",
        }

        if "base_features" in records:
            base = read_table(verifier.check(records["base_features"]))
            cohort_types.update({
                "fit_lstm": "boolean",
                "test_lstm": "boolean",
            })

        expected_cohort = read_table(
            protocol_path.parent / "cohorts" / f"{case}.csv",
            dtype=cohort_types,
        )

        cohort = make_final_cohorts(
            features,
            targets,
            rebuilt_partition["eligible"],
            fit_start=protocol["fit_start_utc"],
            fit_target_end_cutoff=protocol["fit_target_end_cutoff_utc"],
            test_start=protocol["test_start_utc"],
            test_interval_end_limit=protocol["test_interval_end_limit_utc"],
            base=base,
            sequence_length=sequence_length,
        )

        pd.testing.assert_frame_equal(
            cohort,
            expected_cohort,
            check_dtype=False,
        )

        row = {
            "case": case,
            "development_partition": "passed",
            "final_cohorts": "passed",
            "fit_tabular": int(cohort["fit_tabular"].sum()),
            "test_tabular": int(cohort["test_tabular"].sum()),
        }

        if base is not None:
            fit_ids = base.index[cohort["fit_lstm"]]
            test_ids = base.index[cohort["test_lstm"]]

            scaler = fit_sequence_scaler(
                base,
                fit_ids,
                target_end_cutoff=protocol["fit_target_end_cutoff_utc"],
                sequence_length=sequence_length,
            )

            scaler_record = inventory["models"][case]["lstm"]["artifacts"][
                "lstm_scaler.joblib"
            ]

            # Load only the user's own checksum-verified reference artifact.
            reference_scaler = joblib.load(verifier.check(scaler_record))

            for attribute in ["mean_", "var_", "scale_"]:
                np.testing.assert_allclose(
                    getattr(scaler, attribute),
                    getattr(reference_scaler, attribute),
                    rtol=1e-12,
                    atol=1e-12,
                )

            np.testing.assert_array_equal(
                scaler.n_samples_seen_,
                reference_scaler.n_samples_seen_,
            )

            X, anchors = make_sequence_inputs(
                base, test_ids, scaler, sequence_length
            )

            ends = base.index.get_indexer(test_ids)
            positions = (
                ends[:, None]
                - np.arange(sequence_length - 1, -1, -1)[None, :]
            )

            windows = base.to_numpy(dtype=np.float64)[positions]

            reference_X = reference_scaler.transform(
                windows.reshape(-1, base.shape[1])
            ).reshape(windows.shape).astype(np.float32)

            np.testing.assert_allclose(
                X, reference_X, rtol=1e-6, atol=1e-6
            )

            np.testing.assert_array_equal(
                anchors,
                base.loc[test_ids, "log_rho_3h"].to_numpy(dtype=np.float64),
            )

            training_targets = residual_targets(base, targets, fit_ids)

            expected_targets = (
                targets.loc[fit_ids, "target_log_rho"].to_numpy(dtype=np.float64)
                - base.loc[fit_ids, "log_rho_3h"].to_numpy(dtype=np.float64)
            ).astype(np.float32).reshape(-1, 1)

            np.testing.assert_array_equal(training_targets, expected_targets)

            # Fitting a scaler using test-labelled examples must be rejected.
            try:
                fit_sequence_scaler(
                    base,
                    test_ids[:1],
                    target_end_cutoff=protocol["fit_target_end_cutoff_utc"],
                    sequence_length=sequence_length,
                )
            except ValueError as error:
                if "cutoff" not in str(error):
                    raise
            else:
                raise AssertionError("A scaler fit crossed the label cutoff.")

            # Find a window with a missing input and verify rejection.
            all_eligible = pd.Series(True, index=base.index)
            complete = sequence_eligibility(
                base, all_eligible, sequence_length
            )
            has_history = np.arange(len(base)) >= sequence_length - 1
            invalid_ids = base.index[
                has_history & ~complete.to_numpy(dtype=bool)
            ]

            if invalid_ids.empty:
                raise AssertionError("No missing-input window found for the check.")

            try:
                make_sequence_inputs(
                    base, invalid_ids[:1], scaler, sequence_length
                )
            except ValueError as error:
                if "missing or infinite" not in str(error):
                    raise
            else:
                raise AssertionError("A missing-input sequence was accepted.")

            row.update({
                "fit_lstm": len(fit_ids),
                "test_lstm": len(test_ids),
                "scaler_reference_comparison": "passed",
                "sequence_tensor_comparison": "passed",
                "residual_target_comparison": "passed",
                "cutoff_and_missing_input_guards": "passed",
            })

        summary.append(row)

    print(json.dumps({
        "experiments": summary,
        "models_trained": False,
        "test_scores_calculated": False,
        "original_artifacts_modified": False,
    }, indent=2))


if __name__ == "__main__":
    main()
