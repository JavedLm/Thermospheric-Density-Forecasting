"""Point metrics, paired uncertainty, and figures from package forecasts."""

from pathlib import Path
from importlib.metadata import version

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from ._pipeline_io import (
    artifact_record, read_json, read_time_csv,
    save_csv, save_json, sha256_file, verified_artifact,
)
from .evaluation import metrics_by_regime, paired_block_bootstrap
from .training import _context, _case_data, _check_context_unchanged


TABULAR_MODELS = {
    "Persistence": "persistence",
    "Gradient boosting": "gb",
    "ARF frozen": "arf_frozen",
    "ARF online": "arf_online",
}

COMMON_MODELS = {**TABULAR_MODELS, "LSTM": "lstm"}

KNOWN_MODELS = {
    "GB: known trajectory": "gb",
    "NRLMSISE-00: raw": "msis",
    "NRLMSISE-00: fixed calibration": "msis_cal",
    "NRLMSISE-00: online calibration": "msis_online",
}

TARGET_COLUMNS = [
    "target_end_utc", "target_rho_kg_m3", "target_log_rho", "target_kp",
]


def _plain_csv(table, path):
    temporary = path.with_suffix(path.suffix + ".part")
    table.to_csv(temporary, index=False)
    temporary.replace(path)


def _attach(context, table, records, prefixes):
    predictions = read_time_csv(
        verified_artifact(records["predictions"], context["run"])
    )

    if (
        not predictions.index.equals(table.index)
        or not predictions["target_end_utc"].equals(table["target_end_utc"])
    ):
        raise ValueError("Forecast and label cohorts differ.")

    for prefix in prefixes:
        for suffix in ["log_rho", "rho_kg_m3"]:
            column = f"{prefix}_{suffix}"
            table[column] = predictions[column]


def report(run_dir):
    context = _context(run_dir)
    run = context["run"]
    config = context["config"]

    pointer = read_json(run / "latest_forecasts.json")
    manifest_path = verified_artifact(pointer["manifest"], run)
    manifest = read_json(manifest_path)

    if (
        manifest["binding"]["workspace_checksums"] != context["checksums"]
        or manifest["binding"]["model_inventory_sha256"]
        != sha256_file(run / "model_inventory.json")
    ):
        raise ValueError("Forecasts belong to different inputs or models.")

    for components in manifest["cases"].values():
        for records in components.values():
            for record in records.values():
                verified_artifact(record, run)

    groups = []
    tables = {}
    common_frames = {}

    for case in ["zero_delay", "delay3h"]:
        data = _case_data(context, case)
        ids = data["features"].index[data["cohorts"]["test_tabular"]]
        full = data["targets"].loc[ids, TARGET_COLUMNS].copy()

        _attach(
            context, full,
            manifest["cases"][case]["tabular_static"],
            ["gb", "persistence"],
        )
        _attach(
            context, full,
            manifest["cases"][case]["arf"],
            ["arf_frozen", "arf_online"],
        )

        sequence_ids = data["features"].index[data["cohorts"]["test_lstm"]]
        common = full.loc[sequence_ids].copy()

        _attach(
            context, common,
            manifest["cases"][case]["lstm_static"],
            ["lstm"],
        )

        groups.extend([
            (case, "full_tabular", full, TABULAR_MODELS),
            (case, "lstm_common", common, COMMON_MODELS),
        ])
        tables[f"{case}_full_tabular"] = full
        tables[f"{case}_lstm_common"] = common
        common_frames[case] = common

    data = _case_data(context, "known_trajectory")
    ids = data["features"].index[data["cohorts"]["test_tabular"]]
    known = data["targets"].loc[ids, TARGET_COLUMNS].copy()

    _attach(
        context, known,
        manifest["cases"]["known_trajectory"]["tabular_static"],
        ["gb"],
    )
    _attach(
        context, known,
        manifest["cases"]["known_trajectory"]["nrlmsis"],
        ["msis", "msis_cal", "msis_online"],
    )

    groups.append(("known_trajectory", "full_tabular", known, KNOWN_MODELS))
    tables["known_trajectory_full_tabular"] = known

    metric_parts = []
    count_rows = []

    for case, cohort, table, models in groups:
        part = metrics_by_regime(table, models).reset_index()
        part["case"] = case
        part["cohort"] = cohort
        metric_parts.append(part)

        count_rows.append({
            "case": case,
            "cohort": cohort,
            "all_intervals": len(table),
            "non_storm_intervals": int(table["target_kp"].lt(5).sum()),
            "storm_intervals": int(table["target_kp"].ge(5).sum()),
        })

    metrics = pd.concat(metric_parts, ignore_index=True).set_index(
        ["case", "cohort", "model", "regime"]
    )
    counts = pd.DataFrame(count_rows).set_index(["case", "cohort"])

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

    intervals, block_counts = paired_block_bootstrap(
        common_frames,
        model_columns,
        config["uncertainty"],
        anchor=config["test_start_utc"],
        display_names=display_names,
    )

    specification = {
        "stage": "package_report_v1",
        "reference_protocol_id": config["reference_protocol_id"],
        "forecast_manifest_sha256": sha256_file(manifest_path),
        "workspace_checksums": context["checksums"],
        "metrics": config["metrics"],
        "uncertainty": config["uncertainty"],
        "implementation_sha256": {
            "reporting.py": sha256_file(Path(__file__)),
            "evaluation.py": sha256_file(
                Path(__file__).parent / "evaluation.py"
            ),
        },
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": version("matplotlib"),
        },
    }

    report_id = hashlib.sha256(
        json.dumps(specification, sort_keys=True).encode()
    ).hexdigest()[:16]

    directory = run / "reports" / report_id
    directory.mkdir(parents=True, exist_ok=True)

    for name, table in tables.items():
        save_csv(table, directory / f"{name}.csv")

    save_csv(metrics, directory / "test_metrics.csv")
    save_csv(counts, directory / "test_counts.csv")
    _plain_csv(intervals, directory / "paired_intervals.csv")
    _plain_csv(block_counts, directory / "block_counts.csv")

    import matplotlib.pyplot as plt

    primary = metrics.xs(
        ("zero_delay", "lstm_common"), level=["case", "cohort"]
    )

    plot_table = primary["rmse_log"].unstack("model").reindex(
        index=["All", "Non-storm", "Storm"],
        columns=list(COMMON_MODELS),
    )

    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    plot_table.plot.bar(ax=ax, rot=0)
    ax.set(
        title="Package reproduction: primary holdout comparison",
        xlabel="Target activity regime",
        ylabel="Log-RMSE",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8)
    fig.savefig(directory / "primary_model_comparison.png", dpi=200)
    plt.close(fig)

    activity = common_frames["zero_delay"]
    activity_losses = pd.DataFrame({
        name: (activity[column] - activity["target_log_rho"]) ** 2
        for name, column in model_columns.items()
    })
    activity_losses["kp_group"] = pd.cut(
        activity["target_kp"],
        bins=[0, 2, 4, 5, 6, 10],
        labels=["0 to <2", "2 to <4", "4 to <5", "5 to <6", "6 to 9"],
        right=False,
    )

    activity_groups = activity_losses.groupby("kp_group", observed=False)
    activity_rmse = activity_groups[list(model_columns)].mean().pow(0.5)
    activity_rmse["n_examples"] = activity_groups.size()
    save_csv(activity_rmse, directory / "error_vs_kp.csv")

    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    activity_rmse[list(model_columns)].rename(
        columns=display_names
    ).plot.bar(ax=ax, rot=0)

    ax.set_xticklabels([
        f"{label}\n(n={int(count)})"
        for label, count in zip(
            activity_rmse.index, activity_rmse["n_examples"]
        )
    ])
    ax.set(
        title="Primary holdout error versus geomagnetic activity",
        xlabel="Target-interval Kp",
        ylabel="Log-RMSE",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8)
    fig.savefig(directory / "error_vs_kp.png", dpi=200)
    plt.close(fig)

    _check_context_unchanged(context)

    if sha256_file(manifest_path) != specification["forecast_manifest_sha256"]:
        raise ValueError("Forecast manifest changed during reporting.")

    save_json(directory / "report_manifest.json", {
        "specification": specification,
        "artifacts": {
            path.name: artifact_record(path, run)
            for path in sorted(directory.iterdir())
            if path.suffix in {".csv", ".png"}
        },
    })

    save_json(run / "latest_report.json", {
        "report_directory": str(directory),
        "manifest": artifact_record(directory / "report_manifest.json", run),
    })

    print("\nPACKAGE HOLDOUT COUNTS:")
    print(counts.to_string())
    print("\nPRIMARY COMMON-COHORT METRICS:")
    print(primary.to_string())

    return {
        "status": "complete",
        "report_directory": str(directory),
        "metric_tables": len(groups),
        "bootstrap_intervals": len(intervals),
        "compared_with_reference_report": False,
        "reference_artifacts_modified": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)

    print(json.dumps(report(args.run_dir), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
