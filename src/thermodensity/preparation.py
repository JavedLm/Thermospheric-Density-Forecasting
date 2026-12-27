"""Resumable raw-to-feature preparation for the frozen CHAMP experiment."""

from importlib.metadata import version
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from ._pipeline_io import (
    artifact_record,
    contained_path,
    read_json,
    read_time_csv,
    save_csv,
    save_json,
    sha256_file,
    verified_artifact,
)
from .data.champ import (
    MEAN_FIELDS,
    MonthlySummary,
    read_month,
    summarize_month,
    merge_summaries,
)
from .data.drivers import read_gfz, read_omni_dst, aggregate_dst
from .datasets import make_partition, make_final_cohorts
from .features import (
    DENSITY_FEATURES,
    _check_time_table,
    screen_density,
    solar_quality_control,
    combine_geomagnetic,
    build_base_features,
    add_lags,
    build_targets,
)
from .models.empirical import prepare_forcing, DRIVER_COLUMNS


def input_plan(config_path, data_root):
    config = read_json(config_path)
    root = Path(data_root).expanduser().resolve()

    if config["schema_version"] != 1 or not root.is_dir():
        raise ValueError("Unsupported configuration or missing data root.")

    if config["forecast_horizon_hours"] != 3:
        raise ValueError("This preparation pipeline requires a three-hour horizon.")

    if config["metrics"]["storm"] != "target interval Kp >= 5":
        raise ValueError("Unexpected frozen storm definition.")

    inputs = config["inputs"]
    months = pd.period_range(
        inputs["density_first_month"],
        inputs["density_last_month"],
        freq="M",
    )

    if months.empty:
        raise ValueError("Empty density archive interval.")

    allowed_missing = set(config["data"]["missing_months_in_supplied_copy"])
    raw_relative = Path(config["data"]["raw_density_subdirectory"])

    archives = []
    missing = []

    for month in months:
        path = contained_path(
            root,
            raw_relative / f"CH_DNS_ACC_{month}_v02.zip",
        )

        if path.is_file():
            archives.append(path)
        elif str(month) in allowed_missing:
            missing.append(str(month))
        else:
            raise FileNotFoundError(f"Unreviewed missing archive: {path}")

    if not archives:
        raise ValueError("No density archives are available.")

    first_year = inputs["driver_first_year"]
    last_year = inputs["driver_last_year"]

    if first_year > last_year:
        raise ValueError("Reversed driver-year interval.")

    gfz = contained_path(root, inputs["gfz_relative_path"])
    omni_relative = Path(inputs["omni_relative_directory"])

    omni = [
        contained_path(root, omni_relative / f"omni2_{year}.dat")
        for year in range(first_year, last_year + 1)
    ]

    for path in [gfz] + omni:
        if not path.is_file():
            raise FileNotFoundError(f"Missing driver file: {path}")

    return config, root, archives, missing, gfz, omni


def inspect_inputs(config_path, data_root):
    _, _, archives, missing, _, omni = input_plan(
        config_path, data_root
    )

    return {
        "available_density_archives": len(archives),
        "reviewed_missing_months": missing,
        "annual_omni_files": len(omni),
        "raw_data_processed": False,
    }


def _code_signature():
    root = Path(__file__).parent

    names = [
        "_pipeline_io.py",
        "preparation.py",
        "reference.py",
        "data/champ.py",
        "data/drivers.py",
        "features.py",
        "datasets.py",
        "models/_common.py",
        "models/empirical.py",
    ]

    return {
        name: sha256_file(root / name)
        for name in names
    }


def _load_month_summary(statistics_path, metadata):
    statistics = read_time_csv(statistics_path, "bin_end_utc")
    _check_time_table(statistics, "3h")

    expected_columns = set(MEAN_FIELDS.values()) | {"n_raw", "n_valid"}

    if set(statistics.columns) != expected_columns:
        raise ValueError("Unexpected monthly-statistics columns.")

    counts = statistics[["n_raw", "n_valid"]]

    if (
        not np.isfinite(statistics.to_numpy()).all()
        or counts.lt(0).to_numpy().any()
        or not counts.mod(1).eq(0).to_numpy().all()
        or statistics["n_valid"].gt(statistics["n_raw"]).any()
        or statistics["n_raw"].sum() != metadata["n_raw"]
        or statistics["n_valid"].sum() != metadata["n_valid"]
    ):
        raise ValueError("Invalid monthly checkpoint statistics.")

    first = pd.Timestamp(metadata["first_timestamp"])
    last = pd.Timestamp(metadata["last_timestamp"])

    if (
        pd.isna(first)
        or pd.isna(last)
        or str(first.tz) != "UTC"
        or str(last.tz) != "UTC"
        or first > last
    ):
        raise ValueError("Invalid monthly source timestamp bounds.")

    return MonthlySummary(statistics, first, last)


def prepare(config_path, data_root, run_dir):
    config, root, archives, missing, gfz_path, omni_paths = input_plan(
        config_path, data_root
    )

    run_dir = Path(run_dir).expanduser().resolve()
    repository = Path(__file__).resolve().parents[2]

    for protected in [root, repository]:
        if (
            run_dir.is_relative_to(protected)
            or protected.is_relative_to(run_dir)
        ):
            raise ValueError(
                "Keep the preparation run separate from both "
                "the data root and source repository."
            )

    versions = {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": version("scikit-learn"),
        "astropy": version("astropy"),
        "pymsis": version("pymsis"),
    }

    for package, installed in versions.items():
        if installed != config["environment_versions"][package]:
            raise RuntimeError(f"Restore the frozen {package} version.")

    print("Fingerprinting source archives and driver files...", flush=True)

    inputs = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in archives + [gfz_path] + omni_paths
    }

    binding = {
        "stage": "raw_to_features_v1",
        "configuration": config,
        "data_root": str(root),
        "source_sha256": inputs,
        "package_source_sha256": _code_signature(),
        "versions": versions,
    }

    binding_path = run_dir / "run_binding.json"
    manifest_path = run_dir / "prepared_manifest.json"

    if binding_path.is_file():
        if read_json(binding_path) != binding:
            raise ValueError(
                "Run inputs or preparation code changed. "
                "Use a new run directory."
            )
    else:
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError("The new run directory must be empty.")

        run_dir.mkdir(parents=True, exist_ok=True)
        save_json(binding_path, binding)

    if manifest_path.is_file():
        manifest = read_json(manifest_path)

        if (
            manifest["schema_version"] != 1
            or manifest["binding_sha256"] != sha256_file(binding_path)
        ):
            raise ValueError("Prepared manifest and run binding disagree.")

        for record in manifest["artifacts"].values():
            verified_artifact(record, run_dir)

        return {
            **manifest["summary"],
            "reused_completed_preparation": True,
        }

    summaries = []
    audit_rows = []
    checkpoint_dir = run_dir / "density_checkpoints"

    for number, path in enumerate(archives, start=1):
        print(f"[{number}/{len(archives)}] {path.name}", flush=True)

        relative = path.relative_to(root).as_posix()
        checkpoint_path = checkpoint_dir / f"{path.stem}.json"
        statistics_path = checkpoint_dir / f"{path.stem}.csv"

        if checkpoint_path.is_file():
            metadata = read_json(checkpoint_path)

            if (
                metadata["archive"] != path.name
                or metadata["source_sha256"] != inputs[relative]
                or metadata["statistics_sha256"] != sha256_file(statistics_path)
            ):
                raise ValueError(f"Invalid density checkpoint: {path.name}")

            status = "reused"
        else:
            frame = read_month(path)
            monthly = summarize_month(frame)

            if sha256_file(path) != inputs[relative]:
                raise ValueError(f"Archive changed while reading: {path}")

            save_csv(monthly.statistics, statistics_path)

            metadata = {
                "archive": path.name,
                "source_sha256": inputs[relative],
                "statistics_sha256": sha256_file(statistics_path),
                "first_timestamp": monthly.first_timestamp.isoformat(),
                "last_timestamp": monthly.last_timestamp.isoformat(),
                "n_raw": int(monthly.statistics["n_raw"].sum()),
                "n_valid": int(monthly.statistics["n_valid"].sum()),
            }

            save_json(checkpoint_path, metadata)
            del frame, monthly
            status = "calculated"

        # Fresh and resumed months use the same persisted numeric representation.
        summary = _load_month_summary(statistics_path, metadata)
        summaries.append(summary)
        audit_rows.append(metadata)

        print(
            f"  {status}: {int(summary.statistics['n_valid'].sum()):,} "
            "valid observations",
            flush=True,
        )

    raw_density = merge_summaries(summaries)
    raw_density_path = run_dir / "data" / "champ_density_3h.csv"
    save_csv(raw_density, raw_density_path)

    raw_density = read_time_csv(raw_density_path, "bin_end_utc")
    screened = screen_density(
        raw_density, config["density_min_coverage"]
    )

    screened_path = run_dir / "data" / "champ_density_screened.csv"
    save_csv(screened, screened_path)
    screened = read_time_csv(
        screened_path,
        "bin_end_utc",
        dtype={"bin_usable": "boolean"},
    )

    first_year = config["inputs"]["driver_first_year"]
    last_year = config["inputs"]["driver_last_year"]

    kp_ap, solar = read_gfz(
        gfz_path,
        start=f"{first_year}-01-01",
        end=f"{last_year}-12-31",
    )
    hourly_dst = read_omni_dst(omni_paths)
    dst = aggregate_dst(hourly_dst)
    geomagnetic = combine_geomagnetic(kp_ap, dst)

    solar_policy = config["features"]["solar_quality_control"]

    if solar_policy["window_calendar_days"] != 81:
        raise ValueError("This implementation requires the frozen 81-day window.")

    solar_qc = solar_quality_control(
        solar,
        burst_threshold=solar_policy["burst_threshold_sfu"],
        minimum_days=solar_policy["minimum_valid_days"],
    )

    data_tables = {
        "gfz_kp_ap_3h": kp_ap,
        "gfz_f107_daily": solar,
        "dst_hourly": hourly_dst,
        "dst_3h": dst,
        "solar_daily_qc": solar_qc,
        "density_archive_audit": pd.DataFrame(audit_rows),
    }

    artifacts = {
        "raw_density": artifact_record(raw_density_path, run_dir),
        "screened_density": artifact_record(screened_path, run_dir),
    }

    for name, table in data_tables.items():
        path = run_dir / "data" / f"{name}.csv"
        save_csv(table, path)
        artifacts[name] = artifact_record(path, run_dir)

    targets = build_targets(
        screened, geomagnetic, storm_threshold=5.0
    )

    zero_base, zero_timing = build_base_features(
        screened, geomagnetic, solar_qc,
        geomagnetic_delay_hours=0,
    )
    delayed_base, delayed_timing = build_base_features(
        screened, geomagnetic, solar_qc,
        geomagnetic_delay_hours=3,
    )

    zero_features = add_lags(
        zero_base,
        lag_hours=config["features"]["lag_hours"],
    )
    delayed_features = add_lags(
        delayed_base,
        lag_hours=config["features"]["lag_hours"],
        geomagnetic_history=geomagnetic,
        geomagnetic_delay_hours=3,
    )

    if (
        zero_base.columns.tolist() != config["features"]["base_columns"]
        or zero_features.columns.tolist() != config["features"]["tabular_columns"]
        or delayed_features.columns.tolist() != zero_features.columns.tolist()
    ):
        raise ValueError("Prepared feature schema differs from configuration.")

    forcing = prepare_forcing(
        zero_base.index, geomagnetic, solar_qc
    )

    future_geometry = screened.reindex(
        pd.DatetimeIndex(targets["target_end_utc"])
    )[DENSITY_FEATURES[1:]].copy()

    future_geometry.index = zero_features.index
    future_geometry = future_geometry.add_prefix("known_target_")

    known_features = zero_features.join(
        future_geometry, validate="one_to_one"
    )

    for column in [
        "f107_81d_mean_sfu",
        "ap_daily_forecast",
        "ap_mean_minus_12_to_33h",
        "ap_mean_minus_36_to_57h",
    ]:
        known_features[column] = forcing[column]

    zero_partition = make_partition(
        zero_features, targets, config["development_periods"]
    )

    case_inputs = {
        "zero_delay": (zero_features, zero_base, 0),
        "delay3h": (delayed_features, delayed_base, 3),
        "known_trajectory": (known_features, None, 0),
    }

    case_records = {}
    summary_rows = []

    for case, (features, base, delay) in case_inputs.items():
        directory = run_dir / "datasets" / case

        partition = make_partition(
            features, targets, config["development_periods"]
        )

        if case != "zero_delay":
            partition["reference_eligible"] = zero_partition["eligible"]
            partition["eligible"] = (
                partition["eligible"]
                & partition["reference_eligible"]
            )

        if case == "known_trajectory":
            partition["msis_drivers_complete"] = np.isfinite(
                forcing[DRIVER_COLUMNS].to_numpy()
            ).all(axis=1)

            partition["eligible"] = (
                partition["eligible"]
                & partition["msis_drivers_complete"]
            )

        cohorts = make_final_cohorts(
            features,
            targets,
            partition["eligible"],
            fit_start=config["fit_start_utc"],
            fit_target_end_cutoff=config["fit_target_end_cutoff_utc"],
            test_start=config["test_start_utc"],
            test_interval_end_limit=config["test_interval_end_limit_utc"],
            base=base,
            sequence_length=config["model_settings"]["lstm"]["settings"][
                "sequence_length"
            ],
        )

        case_tables = {
            "features": features,
            "targets": targets,
            "partition": partition,
            "cohorts": cohorts,
        }

        if base is not None:
            case_tables["base_features"] = base

        case_records[case] = {}

        for role, table in case_tables.items():
            path = directory / f"{role}.csv"
            save_csv(table, path)
            record = artifact_record(path, run_dir)

            case_records[case][role] = record
            artifacts[f"{case}/{role}"] = record

        case_config = {
            **config,
            "case": case,
            "geomagnetic_delay_hours": delay,
            "feature_columns": features.columns.tolist(),
        }

        output_config_path = directory / "config.json"
        save_json(output_config_path, case_config)
        record = artifact_record(output_config_path, run_dir)

        case_records[case]["config"] = record
        artifacts[f"{case}/config"] = record

        summary_rows.append({
            "case": case,
            "features": features.shape[1],
            "pretest_tabular": int(cohorts["fit_tabular"].sum()),
            "test_tabular": int(cohorts["test_tabular"].sum()),
            "pretest_lstm": (
                int(cohorts["fit_lstm"].sum()) if base is not None else None
            ),
            "test_lstm": (
                int(cohorts["test_lstm"].sum()) if base is not None else None
            ),
        })

    for name, table in [
        ("msis_forcing", forcing),
        ("zero_delay_timing", zero_timing),
        ("delay3h_timing", delayed_timing),
    ]:
        path = run_dir / "data" / f"{name}.csv"
        save_csv(table, path)
        artifacts[name] = artifact_record(path, run_dir)

    for relative, checksum in inputs.items():
        source_path = contained_path(root, relative)
        if sha256_file(source_path) != checksum:
            raise ValueError(
                f"Source changed during preparation: {relative}"
            )

    if read_json(config_path) != config:
        raise ValueError("Configuration changed during preparation.")

    if _code_signature() != binding["package_source_sha256"]:
        raise ValueError("Preparation code changed during execution.")

    for record in artifacts.values():
        verified_artifact(record, run_dir)

    summary = {
        "density_archives_processed": len(archives),
        "reviewed_missing_months": missing,
        "raw_observations": int(raw_density["n_raw"].sum()),
        "valid_observations": int(raw_density["n_valid"].sum()),
        "three_hour_bins": len(raw_density),
        "empty_bins": int(raw_density["n_valid"].eq(0).sum()),
        "first_bin_end_utc": raw_density.index[0].isoformat(),
        "last_bin_end_utc": raw_density.index[-1].isoformat(),
        "cases": summary_rows,
        "models_trained": False,
        "test_scores_calculated": False,
    }

    manifest = {
        "schema_version": 1,
        "stage": binding["stage"],
        "binding_sha256": sha256_file(binding_path),
        "datasets": case_records,
        "artifacts": artifacts,
        "summary": summary,
    }

    save_json(manifest_path, manifest)

    return {
        **summary,
        "reused_completed_preparation": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Inspect inputs or prepare the CHAMP forecasting datasets."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_command = commands.add_parser("inspect-inputs")
    inspect_command.add_argument("--config", required=True)
    inspect_command.add_argument("--data-root", required=True)

    prepare_command = commands.add_parser("prepare")
    prepare_command.add_argument("--config", required=True)
    prepare_command.add_argument("--data-root", required=True)
    prepare_command.add_argument("--run-dir", required=True)

    args = parser.parse_args(argv)

    if args.command == "inspect-inputs":
        result = inspect_inputs(args.config, args.data_root)
    else:
        result = prepare(args.config, args.data_root, args.run_dir)

    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
