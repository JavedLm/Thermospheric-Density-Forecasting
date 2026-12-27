"""Pretest model fitting in a verified package-owned workspace."""

from importlib.metadata import version
from pathlib import Path

import argparse
import gc
import hashlib
import json
import pickle

import joblib
import numpy as np
import pandas as pd

from ._pipeline_io import (
    artifact_record,
    read_json,
    read_time_csv,
    save_csv,
    save_json,
    sha256_file,
    verified_artifact,
)
from .datasets import sequence_eligibility
from .preparation import _code_signature


MODEL_PLAN = {
    "zero_delay": ["gradient_boosting", "lstm", "arf"],
    "delay3h": ["gradient_boosting", "lstm", "arf"],
    "known_trajectory": ["gradient_boosting"],
}

BOOLEAN_COLUMNS = {
    "eligible", "features_complete", "target_available",
    "target_bin_usable", "target_is_storm",
    "reference_eligible", "msis_drivers_complete",
    "fit_tabular", "test_tabular", "fit_lstm", "test_lstm",
}


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _index_digest(index):
    text = "\n".join(timestamp.isoformat() for timestamp in index)
    return hashlib.sha256(text.encode()).hexdigest()


def _context(run_dir):
    run = Path(run_dir).expanduser().resolve()
    manifest_path = run / "prepared_manifest.json"
    binding_path = run / "run_binding.json"
    verification_path = run / "reference_verification.json"

    if not verification_path.is_file():
        raise FileNotFoundError(
            "Preparation has not been verified. Complete Packaging Cell R first."
        )

    manifest = read_json(manifest_path)
    binding = read_json(binding_path)
    verification = read_json(verification_path)
    config = binding["configuration"]

    repository = Path(__file__).resolve().parents[2]
    data_root = Path(binding["data_root"]).resolve()

    for protected in [repository, data_root]:
        if run.is_relative_to(protected) or protected.is_relative_to(run):
            raise ValueError("The model workspace overlaps protected source data.")

    checksums = {
        "prepared_manifest": sha256_file(manifest_path),
        "run_binding": sha256_file(binding_path),
        "verification": sha256_file(verification_path),
    }

    if (
        verification["status"] != "passed"
        or verification["prepared_manifest_sha256"]
        != checksums["prepared_manifest"]
        or verification["run_binding_sha256"] != checksums["run_binding"]
        or manifest["binding_sha256"] != checksums["run_binding"]
        or verification["reference_protocol_id"] != config["reference_protocol_id"]
        or verification["package_source_sha256"] != binding["package_source_sha256"]
        or binding["package_source_sha256"] != _code_signature()
    ):
        raise ValueError("Preparation verification is missing, stale, or incompatible.")

    verifier_path = repository / "scripts" / "verify_prepared.py"

    if sha256_file(verifier_path) != verification["verifier_sha256"]:
        raise ValueError(
            "The preparation verifier changed. Rerun verification before fitting."
        )

    for record in manifest["artifacts"].values():
        verified_artifact(record, run)

    if set(manifest["datasets"]) != set(MODEL_PLAN):
        raise ValueError("Unexpected prepared experiment cases.")

    return {
        "run": run,
        "manifest": manifest,
        "config": config,
        "checksums": checksums,
    }


def _check_context_unchanged(context):
    run = context["run"]

    for key, filename in {
        "prepared_manifest": "prepared_manifest.json",
        "run_binding": "run_binding.json",
        "verification": "reference_verification.json",
    }.items():
        if sha256_file(run / filename) != context["checksums"][key]:
            raise ValueError(f"Workspace control file changed: {filename}")

    for record in context["manifest"]["artifacts"].values():
        verified_artifact(record, run)


def _read_registered(context, record):
    path = verified_artifact(record, context["run"])
    header = pd.read_csv(path, nrows=0)

    dtype = {
        column: "boolean"
        for column in header.columns
        if column in BOOLEAN_COLUMNS
    }

    return read_time_csv(path, dtype=dtype)


def _case_data(context, case):
    records = context["manifest"]["datasets"][case]

    data = {
        "features": _read_registered(context, records["features"]),
        "targets": _read_registered(context, records["targets"]),
        "partition": _read_registered(context, records["partition"]),
        "cohorts": _read_registered(context, records["cohorts"]),
        "base": None,
    }

    if "base_features" in records:
        data["base"] = _read_registered(context, records["base_features"])

    X = data["features"]
    targets = data["targets"]
    partition = data["partition"]
    cohorts = data["cohorts"]

    for table in [targets, partition, cohorts]:
        if not table.index.equals(X.index):
            raise ValueError(f"{case}: prepared timelines differ.")

    if partition["eligible"].isna().any():
        raise ValueError("Missing eligibility flags.")

    config = context["config"]
    start = pd.Timestamp(config["fit_start_utc"])
    cutoff = pd.Timestamp(config["fit_target_end_cutoff_utc"])

    expected_fit = (
        partition["eligible"]
        & (X.index >= start)
        & targets["target_end_utc"].le(cutoff)
    )

    if (
        cohorts["fit_tabular"].isna().any()
        or not cohorts["fit_tabular"].eq(expected_fit).all()
    ):
        raise ValueError("The fitting mask violates the verified date boundaries.")

    if not np.array_equal(
        targets["target_end_utc"].to_numpy(),
        (X.index + pd.Timedelta(hours=3)).to_numpy(),
    ):
        raise ValueError("Unexpected target horizon.")

    if data["base"] is not None:
        base = data["base"]

        if (
            not base.index.equals(X.index)
            or base.columns.tolist() != config["features"]["base_columns"]
        ):
            raise ValueError("Unexpected base-feature schema.")

        sequence_length = config["model_settings"]["lstm"]["settings"][
            "sequence_length"
        ]

        expected_sequences = sequence_eligibility(
            base, expected_fit, sequence_length
        )

        if (
            cohorts["fit_lstm"].isna().any()
            or not cohorts["fit_lstm"].eq(expected_sequences).all()
        ):
            raise ValueError("The LSTM fitting cohort changed.")

    case_config = read_json(
        verified_artifact(records["config"], context["run"])
    )

    if (
        case_config["case"] != case
        or case_config["feature_columns"] != X.columns.tolist()
    ):
        raise ValueError("Case configuration and feature columns disagree.")

    return data


def _versions(config, model_name):
    packages = ["numpy", "pandas", "scipy", "scikit-learn"]

    if model_name == "lstm":
        packages.append("tensorflow")
    elif model_name == "arf":
        packages.append("river")

    result = {}

    for package in packages:
        actual = version(package)
        expected = config["environment_versions"][package]

        if actual != expected:
            raise RuntimeError(
                f"{package}: found {actual}; expected {expected}."
            )

        result[package] = actual

    result["joblib"] = version("joblib")
    return result


def _implementation(model_name):
    module_name = {
        "gradient_boosting": "boosting",
        "lstm": "lstm",
        "arf": "arf",
    }[model_name]

    root = Path(__file__).parent
    names = [
        "training.py",
        "_pipeline_io.py",
        "reference.py",
        "features.py",
        "datasets.py",
        "models/_common.py",
        f"models/{module_name}.py",
    ]

    return {name: sha256_file(root / name) for name in names}


def _save_joblib(value, path):
    temporary = path.with_suffix(path.suffix + ".part")
    joblib.dump(value, temporary, compress=3)
    temporary.replace(path)


def _load_model(context, model_name, artifacts):
    paths = {
        role: verified_artifact(record, context["run"])
        for role, record in artifacts.items()
    }

    if model_name == "gradient_boosting":
        return joblib.load(paths["model"]), None

    if model_name == "lstm":
        import tensorflow as tf

        tf.keras.backend.clear_session()
        model = tf.keras.models.load_model(paths["model"], compile=False)
        scaler = joblib.load(paths["scaler"])
        return model, scaler

    if model_name == "arf":
        with paths["training_state"].open("rb") as handle:
            state = pickle.load(handle)
        return state["model"], None

    raise ValueError(f"Unsupported model: {model_name}")


def _probe(model_name, model, scaler, data, issue_times, config):
    if model_name == "gradient_boosting":
        from .models.boosting import predict_boosting

        result = predict_boosting(
            model, data["features"], issue_times
        )
        return result["gb_log_rho"].to_numpy()

    if model_name == "lstm":
        from .models.lstm import predict_lstm

        result = predict_lstm(
            model,
            scaler,
            data["base"],
            issue_times,
            feature_columns=config["features"]["base_columns"],
            sequence_length=config["model_settings"]["lstm"]["settings"][
                "sequence_length"
            ],
        )
        return result["lstm_log_rho"].to_numpy()

    from .models.arf import predict_arf

    result = predict_arf(
        model,
        data["features"],
        issue_times,
        feature_columns=data["features"].columns,
    )
    return result["arf_frozen_log_rho"].to_numpy()


def _fit_one(context, case, model_name, data):
    config = context["config"]
    family = "lstm" if model_name == "lstm" else "tabular"

    fit_ids = data["features"].index[
        data["cohorts"][f"fit_{family}"]
    ]

    if fit_ids.empty:
        raise ValueError(f"{case}/{model_name}: no fitting examples.")

    feature_columns = (
        data["base"].columns.tolist()
        if model_name == "lstm"
        else data["features"].columns.tolist()
    )

    binding = {
        "stage": "package_pretest_fit_v1",
        "reference_protocol_id": config["reference_protocol_id"],
        "case": case,
        "model": model_name,
        "settings": config["model_settings"][model_name],
        "fit_examples": len(fit_ids),
        "fit_index_sha256": _index_digest(fit_ids),
        "feature_columns": feature_columns,
        "last_fit_target_end_utc": data["targets"].loc[
            fit_ids, "target_end_utc"
        ].max().isoformat(),
        "workspace_checksums": context["checksums"],
        "implementation_sha256": _implementation(model_name),
        "versions": _versions(config, model_name),
    }

    model_dir = (
        context["run"] / "models" / case
        / model_name / _digest(binding)[:16]
    )
    model_dir.mkdir(parents=True, exist_ok=True)

    binding_path = model_dir / "binding.json"
    metadata_path = model_dir / "model.json"

    if binding_path.is_file():
        if read_json(binding_path) != binding:
            raise ValueError("Existing model binding differs.")
    else:
        if any(model_dir.iterdir()):
            raise FileExistsError("Unrecognized nonempty model directory.")
        save_json(binding_path, binding)

    positions = np.unique([0, len(fit_ids) // 2, len(fit_ids) - 1])
    probe_ids = fit_ids[positions]

    if metadata_path.is_file():
        metadata = read_json(metadata_path)

        if metadata["binding"] != binding:
            raise ValueError("Completed model metadata differs.")

        model, scaler = _load_model(
            context, model_name, metadata["artifacts"]
        )
        status = "reused"
    else:
        print(f"Fitting {case}/{model_name}...", flush=True)
        artifact_paths = {}
        details = {}
        scaler = None
        cutoff = config["fit_target_end_cutoff_utc"]

        if model_name == "gradient_boosting":
            from .models.boosting import fit_boosting

            model = fit_boosting(
                data["features"],
                data["targets"],
                fit_ids,
                config["model_settings"]["gradient_boosting"],
                target_end_cutoff=cutoff,
            )

            artifact_paths["model"] = model_dir / "model.joblib"
            _save_joblib(model, artifact_paths["model"])
            details["iterations"] = int(model.n_iter_)

        elif model_name == "lstm":
            from .models.lstm import fit_lstm

            settings = config["model_settings"]["lstm"]

            model, scaler, history = fit_lstm(
                data["base"],
                data["targets"],
                fit_ids,
                settings["settings"],
                epochs=settings["fixed_epochs"],
                target_end_cutoff=cutoff,
                verbose=2,
            )

            artifact_paths = {
                "model": model_dir / "model.keras",
                "scaler": model_dir / "scaler.joblib",
                "history": model_dir / "history.csv",
            }

            temporary_model = model_dir / "model.part.keras"
            model.save(temporary_model)
            temporary_model.replace(artifact_paths["model"])

            _save_joblib(scaler, artifact_paths["scaler"])
            save_csv(history, artifact_paths["history"])
            details["epochs"] = len(history)

        elif model_name == "arf":
            from .models.arf import fit_arf

            checkpoint = model_dir / "training_state.pkl"

            def progress(completed, total):
                print(
                    f"  {case}/arf: saved {completed:,}/{total:,} labels",
                    flush=True,
                )

            model = fit_arf(
                data["features"],
                data["targets"],
                fit_ids,
                config["model_settings"]["arf"],
                target_end_cutoff=cutoff,
                checkpoint_path=checkpoint,
                checkpoint_every=2000,
                progress=progress,
            )

            artifact_paths["training_state"] = checkpoint
            details = {
                "trees": len(model),
                "pretest_drift_alarms": int(model.n_drifts_detected()),
                "pretest_warning_alarms": int(model.n_warnings_detected()),
            }
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        original_probe = _probe(
            model_name, model, scaler, data, probe_ids, config
        )

        if not np.isfinite(original_probe).all():
            raise ValueError("Invalid pretest probe predictions.")

        artifacts = {
            role: artifact_record(path, context["run"])
            for role, path in artifact_paths.items()
        }

        del model, scaler
        gc.collect()

        model, scaler = _load_model(context, model_name, artifacts)

        restored_probe = _probe(
            model_name, model, scaler, data, probe_ids, config
        )

        np.testing.assert_allclose(
            restored_probe,
            original_probe,
            rtol=1e-6 if model_name == "lstm" else 0,
            atol=1e-7 if model_name == "lstm" else 1e-12,
        )

        _check_context_unchanged(context)

        metadata = {
            "binding": binding,
            "artifacts": artifacts,
            "probe_issue_times": [
                timestamp.isoformat() for timestamp in probe_ids
            ],
            "probe_log_predictions": original_probe.astype(float).tolist(),
            "details": details,
            "reload_verified": True,
        }

        save_json(metadata_path, metadata)
        status = "fitted"

    restored_probe = _probe(
        model_name, model, scaler, data, probe_ids, config
    )

    np.testing.assert_allclose(
        restored_probe,
        metadata["probe_log_predictions"],
        rtol=1e-6 if model_name == "lstm" else 0,
        atol=1e-7 if model_name == "lstm" else 1e-12,
    )

    if _implementation(model_name) != binding["implementation_sha256"]:
        raise ValueError("Fitting implementation changed during execution.")

    summary = {
        "case": case,
        "model": model_name,
        "fit_examples": len(fit_ids),
        "input_features": len(feature_columns),
        "status": status,
        "reload_verified": True,
        **metadata["details"],
    }

    model_record = {
        "metadata": artifact_record(metadata_path, context["run"]),
        "artifacts": metadata["artifacts"],
    }

    print(f"{case}/{model_name}: {status} and verified.", flush=True)
    del model, scaler
    gc.collect()

    return model_record, summary


def fit_pretest(run_dir):
    context = _context(run_dir)

    inventory = {
        "stage": "package_pretest_models_v1",
        "reference_protocol_id": context["config"]["reference_protocol_id"],
        "workspace_checksums": context["checksums"],
        "models": {},
    }
    summaries = []

    for case, model_names in MODEL_PLAN.items():
        data = _case_data(context, case)
        inventory["models"][case] = {}

        for model_name in model_names:
            record, summary = _fit_one(
                context, case, model_name, data
            )
            inventory["models"][case][model_name] = record
            summaries.append(summary)

        del data
        gc.collect()

    _check_context_unchanged(context)

    save_json(context["run"] / "model_inventory.json", inventory)
    save_csv(
        pd.DataFrame(summaries),
        context["run"] / "model_fit_summary.csv",
    )

    return {
        "status": "complete",
        "run_directory": str(context["run"]),
        "learned_models": len(summaries),
        "models": summaries,
        "test_predictions_generated": False,
        "test_scores_calculated": False,
    }


def inspect_models(run_dir):
    context = _context(run_dir)
    inventory = read_json(context["run"] / "model_inventory.json")

    if inventory["workspace_checksums"] != context["checksums"]:
        raise ValueError("Model inventory belongs to different prepared inputs.")

    if set(inventory["models"]) != set(MODEL_PLAN):
        raise ValueError("Model inventory is incomplete.")

    summaries = []

    for case, names in MODEL_PLAN.items():
        if set(inventory["models"][case]) != set(names):
            raise ValueError(f"Missing or unexpected models for {case}.")

        for model_name in names:
            record = inventory["models"][case][model_name]
            metadata = read_json(
                verified_artifact(record["metadata"], context["run"])
            )

            if (
                metadata["binding"]["case"] != case
                or metadata["binding"]["model"] != model_name
                or metadata["binding"]["workspace_checksums"]
                != context["checksums"]
                or metadata["artifacts"] != record["artifacts"]
            ):
                raise ValueError("Model metadata and inventory disagree.")

            for artifact in record["artifacts"].values():
                verified_artifact(artifact, context["run"])

            summaries.append({
                "case": case,
                "model": model_name,
                "fit_examples": metadata["binding"]["fit_examples"],
                "artifact_checksums_verified": True,
            })

    return {
        "status": "verified",
        "learned_models": len(summaries),
        "models": summaries,
        "test_predictions_generated": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Fit or inspect pretest models in a verified workspace."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    for name in ["fit", "status"]:
        command = commands.add_parser(name)
        command.add_argument("--run-dir", required=True)

    args = parser.parse_args(argv)

    if args.command == "fit":
        result = fit_pretest(args.run_dir)
    else:
        result = inspect_models(args.run_dir)

    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
