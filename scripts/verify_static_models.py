"""Verify static-model interfaces against frozen forecast artifacts."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf

from thermodensity.models.boosting import fit_boosting, predict_boosting
from thermodensity.models.lstm import fit_lstm, predict_lstm
from thermodensity.reference import ReferenceVerifier, read_json


def read_table(path, dtype=None):
    table = pd.read_csv(path, index_col="issue_time_utc", dtype=dtype)
    table.index = pd.to_datetime(table.index, utc=True, errors="raise")

    if "target_end_utc" in table:
        table["target_end_utc"] = pd.to_datetime(
            table["target_end_utc"], utc=True, errors="raise"
        )

    return table


def check_forecasts(actual, expected, prefix, tolerance):
    if not actual.index.equals(expected.index):
        raise ValueError("Forecast issue times differ.")

    if not actual["target_end_utc"].equals(expected["target_end_utc"]):
        raise ValueError("Forecast target times differ.")

    for suffix in ["log_rho", "rho_kg_m3"]:
        column = f"{prefix}_{suffix}"
        np.testing.assert_allclose(
            actual[column],
            expected[column],
            rtol=tolerance,
            atol=0,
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
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "tensorflow": tf.__version__,
    }.items():
        if installed != protocol["environment_versions"][package]:
            raise RuntimeError(f"Restore the frozen {package} version.")

    cutoff = protocol["fit_target_end_cutoff_utc"]
    summary = []

    def saved_forecasts(case, component):
        record = scoring["forecast_sources"][f"{case}/{component}"]

        path = verifier.check({
            "path": record["csv_path"],
            "sha256": record["csv_sha256"],
        })

        metadata = read_json(verifier.check({
            "path": record["metadata_path"],
            "sha256": record["metadata_sha256"],
        }))

        if (
            metadata["binding"]["protocol_id"] != reference["reference_protocol_id"]
            or metadata["binding"]["case"] != case
        ):
            raise ValueError("Forecast metadata belongs to another experiment.")

        return read_table(path)

    for case in ["zero_delay", "delay3h", "known_trajectory"]:
        records = protocol["datasets"][case]
        features = read_table(verifier.check(records["features"]))
        targets = read_table(
            verifier.check(records["targets"]),
            dtype={"target_bin_usable": "boolean"},
        )

        entry = inventory["models"][case]["gradient_boosting"]
        metadata = read_json(verifier.check(entry["metadata"]))

        if metadata["binding"]["feature_columns"] != features.columns.tolist():
            raise ValueError("Frozen boosting feature order differs.")

        # Load only the user's own checksum-verified model.
        model = joblib.load(
            verifier.check(entry["artifacts"]["gradient_boosting.joblib"])
        )

        expected = saved_forecasts(case, "tabular_static")
        actual = predict_boosting(model, features, expected.index)

        check_forecasts(actual, expected, "gb", tolerance=1e-10)

        try:
            fit_boosting(
                features,
                targets,
                expected.index[:1],
                protocol["model_settings"]["gradient_boosting"],
                target_end_cutoff=cutoff,
            )
        except ValueError as error:
            if "cutoff" not in str(error):
                raise
        else:
            raise AssertionError("Boosting accepted labels after the fit cutoff.")

        summary.append({
            "case": case,
            "model": "gradient_boosting",
            "forecasts_compared": len(expected),
            "prediction_equivalence": "passed",
            "fitting_cutoff_guard": "passed",
        })

        del model

    for case in ["zero_delay", "delay3h"]:
        records = protocol["datasets"][case]

        base = read_table(verifier.check(records["base_features"]))
        targets = read_table(
            verifier.check(records["targets"]),
            dtype={"target_bin_usable": "boolean"},
        )

        entry = inventory["models"][case]["lstm"]
        metadata = read_json(verifier.check(entry["metadata"]))

        scaler = joblib.load(
            verifier.check(entry["artifacts"]["lstm_scaler.joblib"])
        )

        tf.keras.backend.clear_session()
        model = tf.keras.models.load_model(
            verifier.check(entry["artifacts"]["lstm_model.keras"]),
            compile=False,
        )

        expected = saved_forecasts(case, "lstm_static")
        settings = protocol["model_settings"]["lstm"]["settings"]

        actual = predict_lstm(
            model,
            scaler,
            base,
            expected.index,
            feature_columns=metadata["binding"]["feature_columns"],
            sequence_length=settings["sequence_length"],
            batch_size=256,
        )

        check_forecasts(actual, expected, "lstm", tolerance=1e-6)

        try:
            fit_lstm(
                base,
                targets,
                expected.index[:1],
                settings,
                epochs=protocol["model_settings"]["lstm"]["fixed_epochs"],
                target_end_cutoff=cutoff,
                verbose=0,
            )
        except ValueError as error:
            if "cutoff" not in str(error):
                raise
        else:
            raise AssertionError("LSTM accepted labels after the fit cutoff.")

        summary.append({
            "case": case,
            "model": "lstm",
            "forecasts_compared": len(expected),
            "prediction_equivalence": "passed",
            "fitting_cutoff_guard": "passed",
        })

        del model, scaler

    print(json.dumps({
        "static_model_checks": summary,
        "models_retrained": False,
        "performance_scores_recalculated": False,
        "original_artifacts_modified": False,
    }, indent=2))


if __name__ == "__main__":
    main()
