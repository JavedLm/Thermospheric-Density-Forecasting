"""Forecast generation using verified package-owned datasets and models."""

from pathlib import Path
from importlib.metadata import version

import argparse
import gc
import hashlib
import json

import numpy as np
import pandas as pd

from ._pipeline_io import (
    artifact_record, contained_path, read_json, read_time_csv,
    save_csv, save_json, sha256_file, verified_artifact,
)
from .training import (
    MODEL_PLAN, _context, _case_data, _load_model,
    _implementation, _versions, _check_context_unchanged,
)


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _index_digest(index):
    text = "\n".join(timestamp.isoformat() for timestamp in index)
    return hashlib.sha256(text.encode()).hexdigest()


def _implementation_signature():
    root = Path(__file__).parent
    names = [
        "forecasting.py", "training.py", "_pipeline_io.py",
        "reference.py", "features.py", "datasets.py",
        "data/champ.py", "models/_common.py",
        "models/boosting.py", "models/lstm.py",
        "models/arf.py", "models/empirical.py",
    ]
    return {name: sha256_file(root / name) for name in names}


def _test_ids(context, data, family="tabular"):
    ids = data["features"].index[
        data["cohorts"][f"test_{family}"]
    ]
    config = context["config"]
    ends = data["targets"].loc[ids, "target_end_utc"]

    if (
        ids.empty
        or not (ids >= pd.Timestamp(config["test_start_utc"])).all()
        or not ends.le(
            pd.Timestamp(config["test_interval_end_limit_utc"])
        ).all()
        or not np.array_equal(
            ends.to_numpy(),
            (ids + pd.Timedelta(hours=3)).to_numpy(),
        )
    ):
        raise ValueError("Invalid locked test cohort.")

    return ids


def _model(context, inventory, case, name, data):
    record = inventory["models"][case][name]
    metadata = read_json(
        verified_artifact(record["metadata"], context["run"])
    )
    binding = metadata["binding"]

    family = "lstm" if name == "lstm" else "tabular"
    fit_ids = data["features"].index[
        data["cohorts"][f"fit_{family}"]
    ]

    expected_columns = (
        data["base"].columns.tolist()
        if name == "lstm"
        else data["features"].columns.tolist()
    )

    if (
        binding["case"] != case
        or binding["model"] != name
        or binding["workspace_checksums"] != context["checksums"]
        or binding["settings"] != context["config"]["model_settings"][name]
        or binding["fit_examples"] != len(fit_ids)
        or binding["fit_index_sha256"] != _index_digest(fit_ids)
        or binding["feature_columns"] != expected_columns
        or binding["implementation_sha256"] != _implementation(name)
        or binding["versions"] != _versions(context["config"], name)
        or metadata["artifacts"] != record["artifacts"]
    ):
        raise ValueError(f"Incompatible fitted model: {case}/{name}")

    return _load_model(context, name, record["artifacts"])


def _save_tables(context, directory, tables):
    records = {}

    for name, table in tables.items():
        path = directory / f"{name}.csv"
        save_csv(table, path)
        records[name] = artifact_record(path, context["run"])

    return records


def _component(context, stage, stage_id, case, name, calculate):
    directory = stage / case / name
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "component.json"

    binding = {
        "stage_id": stage_id,
        "case": case,
        "component": name,
    }

    if manifest_path.is_file():
        manifest = read_json(manifest_path)

        if manifest["binding"] != binding:
            raise ValueError("Forecast component binding differs.")

        for record in manifest["artifacts"].values():
            verified_artifact(record, context["run"])

        print(f"{case}/{name}: reused verified component.", flush=True)
        return manifest["artifacts"]

    artifacts = calculate(directory)

    for record in artifacts.values():
        verified_artifact(record, context["run"])

    save_json(manifest_path, {
        "binding": binding,
        "artifacts": artifacts,
    })

    print(f"{case}/{name}: generated and saved.", flush=True)
    return artifacts


def _static(context, inventory, case, data, directory):
    from .models.boosting import predict_boosting

    ids = _test_ids(context, data)
    model, _ = _model(context, inventory, case, "gradient_boosting", data)
    predictions = predict_boosting(model, data["features"], ids)

    if case != "known_trajectory":
        predictions["persistence_log_rho"] = data["features"].loc[
            ids, "log_rho_3h"
        ]
        predictions["persistence_rho_kg_m3"] = np.exp(
            predictions["persistence_log_rho"]
        )

    del model
    return _save_tables(context, directory, {"predictions": predictions})


def _lstm(context, inventory, case, data, directory):
    from .models.lstm import predict_lstm

    ids = _test_ids(context, data, "lstm")
    model, scaler = _model(context, inventory, case, "lstm", data)

    predictions = predict_lstm(
        model,
        scaler,
        data["base"],
        ids,
        feature_columns=data["base"].columns,
        sequence_length=context["config"]["model_settings"]["lstm"][
            "settings"
        ]["sequence_length"],
    )

    del model, scaler
    gc.collect()

    return _save_tables(context, directory, {"predictions": predictions})


def _arf(context, inventory, case, data, directory):
    from .models.arf import replay_online_arf

    ids = _test_ids(context, data)
    model, _ = _model(context, inventory, case, "arf", data)
    checkpoint = directory / "online_state.pkl"

    def progress(completed, total):
        print(
            f"  {case}/arf: saved {completed:,}/{total:,} forecasts",
            flush=True,
        )

    predictions, trace, updates, state = replay_online_arf(
        model,
        data["features"],
        data["targets"]["target_log_rho"],
        ids,
        feature_columns=data["features"].columns,
        checkpoint_path=checkpoint,
        checkpoint_every=1000,
        progress=progress,
    )

    records = _save_tables(context, directory, {
        "predictions": predictions,
        "trace": trace,
        "updates": updates.set_index("source_issue_utc"),
    })
    records["state"] = artifact_record(checkpoint, context["run"])

    summary_path = directory / "summary.json"
    save_json(summary_path, {
        "n_forecasts": len(ids),
        "updates_applied": state["updates_used"],
        "pending_labels": len(state["pending"]),
        "state_as_of_issue_utc": ids[-1].isoformat(),
        "test_drift_alarms": int(trace["drift_alarms"].iloc[-1]),
        "test_warning_alarms": int(trace["warning_alarms"].iloc[-1]),
    })
    records["summary"] = artifact_record(summary_path, context["run"])

    del model, state
    gc.collect()
    return records


def _empirical(context, data, directory):
    from .data.champ import read_month
    from .models.empirical import (
        GEOMETRY_FIELDS, STAT_COLUMNS,
        trajectory_statistics, fit_log_bias, calibrate_online,
    )

    config = context["config"]

    for package in ["pymsis", "astropy"]:
        if version(package) != config["environment_versions"][package]:
            raise RuntimeError(f"Restore the frozen {package} version.")

    run = context["run"]
    preparation_binding = read_json(run / "run_binding.json")
    source_root = Path(preparation_binding["data_root"])
    source_hashes = preparation_binding["source_sha256"]

    fit_ids = data["features"].index[data["cohorts"]["fit_tabular"]]
    test_ids = _test_ids(context, data)
    all_ids = fit_ids.append(test_ids)

    if all_ids.has_duplicates or not all_ids.is_monotonic_increasing:
        raise ValueError("Empirical fit/test cohorts overlap or are unordered.")

    forcing = read_time_csv(
        verified_artifact(
            context["manifest"]["artifacts"]["msis_forcing"], run
        )
    )
    density_reference = read_time_csv(
        verified_artifact(
            context["manifest"]["artifacts"]["screened_density"], run
        ),
        index_column="bin_end_utc",
    )

    raw_relative = Path(config["data"]["raw_density_subdirectory"])
    months = pd.period_range(
        config["inputs"]["density_first_month"],
        config["inputs"]["density_last_month"],
        freq="M",
    )

    archives = []

    for month in months:
        relative = (
            raw_relative / f"CH_DNS_ACC_{month}_v02.zip"
        ).as_posix()

        if relative in source_hashes:
            archives.append(relative)
        elif str(month) not in config["data"]["missing_months_in_supplied_copy"]:
            raise ValueError(f"Unregistered required archive: {relative}")

    parts = []
    archive_audit = []
    checkpoint_dir = directory / "monthly_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for number, relative in enumerate(archives, start=1):
        path = contained_path(source_root, relative)
        expected_hash = source_hashes[relative]

        if sha256_file(path) != expected_hash:
            raise ValueError(f"Source archive changed: {relative}")

        metadata_path = checkpoint_dir / f"{path.stem}.json"
        statistics_path = checkpoint_dir / f"{path.stem}.csv"

        if metadata_path.is_file():
            metadata = read_json(metadata_path)

            if metadata["source_sha256"] != expected_hash:
                raise ValueError("Empirical checkpoint source differs.")

            verified_artifact(metadata["statistics"], run)
            status = "reused"
        else:
            print(
                f"Empirical [{number}/{len(archives)}]: {path.name}",
                flush=True,
            )

            frame = read_month(path)
            statistics = trajectory_statistics(
                frame,
                all_ids,
                forcing,
                config["model_settings"]["nrlmsis"],
            )
            del frame

            if sha256_file(path) != expected_hash:
                raise ValueError(f"Archive changed while reading: {relative}")

            save_csv(statistics, statistics_path)
            metadata = {
                "archive": relative,
                "source_sha256": expected_hash,
                "statistics": artifact_record(statistics_path, run),
            }
            save_json(metadata_path, metadata)
            status = "calculated"

        # Empty months are legitimate, so use a reader that permits zero rows.
        part = pd.read_csv(statistics_path, index_col="issue_time_utc")
        part.index = pd.to_datetime(part.index, utc=True, errors="raise")
        part = part.astype(float)

        if (
            part.columns.tolist() != STAT_COLUMNS
            or part.index.hasnans
            or part.index.has_duplicates
            or not part.index.is_monotonic_increasing
            or not part.index.isin(all_ids).all()
            or not np.isfinite(part.to_numpy()).all()
            or part["n_samples"].le(0).any()
            or not part["n_samples"].mod(1).eq(0).all()
        ):
            raise ValueError(f"Invalid empirical statistics: {relative}")

        parts.append(part)
        archive_audit.append({
            "archive": relative,
            "source_sha256": expected_hash,
            "selected_samples": int(part["n_samples"].sum()),
        })

        print(
            f"  {status}: {int(part['n_samples'].sum()):,} samples",
            flush=True,
        )

    combined = pd.concat(parts).groupby(level=0, sort=True).sum()

    if (
        len(all_ids.difference(combined.index))
        or len(combined.index.difference(all_ids))
    ):
        raise ValueError("Empirical forecast coverage differs.")

    combined = combined.reindex(all_ids)
    counts = combined["n_samples"]
    ends = all_ids + pd.Timedelta(hours=3)

    np.testing.assert_array_equal(
        counts.to_numpy(),
        density_reference.reindex(ends)["n_valid"].to_numpy(),
    )

    np.testing.assert_allclose(
        combined["observed_sum"] / counts,
        data["targets"].loc[all_ids, "target_rho_kg_m3"],
        rtol=1e-9,
        atol=0,
    )

    for name in GEOMETRY_FIELDS:
        np.testing.assert_allclose(
            combined[f"{name}_sum"] / counts,
            data["features"].loc[all_ids, f"known_target_{name}"],
            rtol=1e-8,
            atol=1e-9,
        )

    raw = pd.DataFrame(index=all_ids.rename("issue_time_utc"))
    raw["target_end_utc"] = ends
    raw["msis_rho_kg_m3"] = combined["msis_sum"] / counts
    raw["msis_log_rho"] = np.log(raw["msis_rho_kg_m3"])
    raw["n_target_samples"] = counts.astype("int64")

    if (
        not np.isfinite(raw[["msis_rho_kg_m3", "msis_log_rho"]].to_numpy()).all()
        or raw["msis_rho_kg_m3"].le(0).any()
    ):
        raise ValueError("Invalid aggregated empirical forecasts.")

    pretest = raw.loc[fit_ids].copy()
    raw_test = raw.loc[test_ids].copy()

    bias = fit_log_bias(
        pretest,
        data["targets"]["target_log_rho"],
        target_end_cutoff=config["fit_target_end_cutoff_utc"],
    )
    alpha = config["model_settings"]["nrlmsis_calibration"]["online_alpha"]

    corrected, trace, updates, state = calibrate_online(
        raw_test,
        data["targets"]["target_log_rho"],
        bias,
        alpha,
    )

    predictions = raw_test.join(
        corrected.drop(columns="target_end_utc"),
        validate="one_to_one",
    )
    predictions["f107_81d_n_days"] = forcing.loc[
        test_ids, "f107_81d_n_days"
    ]

    records = _save_tables(context, directory, {
        "pretest_raw": pretest,
        "predictions": predictions,
        "trace": trace,
        "updates": updates.set_index("source_issue_utc"),
        "archive_audit": pd.DataFrame(archive_audit).set_index("archive"),
    })

    calibration_path = directory / "calibration.json"
    save_json(calibration_path, {
        "fit_examples": len(fit_ids),
        "fit_index_sha256": _index_digest(fit_ids),
        "last_fit_target_end_utc": pretest["target_end_utc"].max().isoformat(),
        "mean_pretest_log_error": bias,
        "density_multiplier": float(np.exp(-bias)),
        "online_alpha": alpha,
        "raw_pretest_forecasts": records["pretest_raw"],
        "target_source": context["manifest"]["datasets"]["known_trajectory"][
            "targets"
        ],
    })
    records["calibration"] = artifact_record(calibration_path, run)

    state_path = directory / "online_state.json"
    save_json(state_path, state)
    records["state"] = artifact_record(state_path, run)

    print(
        f"Empirical reconstruction verified: {len(fit_ids):,} pretest, "
        f"{len(test_ids):,} test forecasts.",
        flush=True,
    )

    return records


def forecast(run_dir):
    context = _context(run_dir)
    run = context["run"]
    inventory_path = run / "model_inventory.json"

    if not inventory_path.is_file():
        raise FileNotFoundError("Complete model fitting before forecasting.")

    inventory = read_json(inventory_path)

    if inventory["workspace_checksums"] != context["checksums"]:
        raise ValueError("Models belong to different prepared inputs.")

    if set(inventory["models"]) != set(MODEL_PLAN):
        raise ValueError("Model inventory is incomplete.")

    for case, names in MODEL_PLAN.items():
        if set(inventory["models"][case]) != set(names):
            raise ValueError(f"Missing fitted models: {case}")

    binding = {
        "stage": "package_forecasts_v1",
        "workspace_checksums": context["checksums"],
        "model_inventory_sha256": sha256_file(inventory_path),
        "implementation_sha256": _implementation_signature(),
    }

    stage_id = _digest(binding)[:16]
    stage = run / "forecast_runs" / stage_id
    stage.mkdir(parents=True, exist_ok=True)
    save_json(stage / "binding.json", binding)

    cases = {}

    for case in MODEL_PLAN:
        data = _case_data(context, case)
        cases[case] = {}

        cases[case]["tabular_static"] = _component(
            context, stage, stage_id, case, "tabular_static",
            lambda directory: _static(
                context, inventory, case, data, directory
            ),
        )

        if case != "known_trajectory":
            cases[case]["lstm_static"] = _component(
                context, stage, stage_id, case, "lstm_static",
                lambda directory: _lstm(
                    context, inventory, case, data, directory
                ),
            )
            cases[case]["arf"] = _component(
                context, stage, stage_id, case, "arf",
                lambda directory: _arf(
                    context, inventory, case, data, directory
                ),
            )

        del data
        gc.collect()

    data = _case_data(context, "known_trajectory")
    cases["known_trajectory"]["nrlmsis"] = _component(
        context, stage, stage_id, "known_trajectory", "nrlmsis",
        lambda directory: _empirical(context, data, directory),
    )

    _check_context_unchanged(context)

    if (
        sha256_file(inventory_path) != binding["model_inventory_sha256"]
        or _implementation_signature() != binding["implementation_sha256"]
    ):
        raise ValueError("Models or forecast implementation changed during execution.")

    manifest = {
        "binding": binding,
        "stage_id": stage_id,
        "cases": cases,
        "aggregate_scores_calculated": False,
    }

    manifest_path = stage / "forecast_manifest.json"
    save_json(manifest_path, manifest)
    save_json(run / "latest_forecasts.json", {
        "manifest": artifact_record(manifest_path, run),
    })

    return {
        "status": "complete",
        "forecast_manifest": str(manifest_path),
        "cases": list(cases),
        "aggregate_scores_calculated": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)

    print(json.dumps(forecast(args.run_dir), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
