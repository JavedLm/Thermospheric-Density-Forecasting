"""Compare packaged feature construction with the frozen reference tables."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from thermodensity.features import (
    add_lags,
    build_base_features,
    build_targets,
    combine_geomagnetic,
    screen_density,
    solar_quality_control,
)
from thermodensity.reference import ReferenceVerifier, read_json


def read_table(path, index_column="issue_time_utc", dtype=None):
    frame = pd.read_csv(path, index_col=index_column, dtype=dtype)
    frame.index = pd.to_datetime(frame.index, utc=True, errors="raise")

    if "target_end_utc" in frame:
        frame["target_end_utc"] = pd.to_datetime(
            frame["target_end_utc"], utc=True, errors="raise"
        )

    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--reference-config", required=True)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    reference = read_json(args.reference_config)

    verifier = ReferenceVerifier(
        data_root, reference["recorded_data_root"]
    )
    protocol = read_json(
        verifier.check(reference["files"]["protocol"])
    )

    for package, installed in {
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }.items():
        if installed != protocol["environment_versions"][package]:
            raise RuntimeError(f"Restore the frozen {package} version.")

    processed = data_root / "thermosphere_processed"

    density = read_table(
        processed / "champ_density_3h.csv", "bin_end_utc"
    )
    kp_ap = read_table(
        processed / "gfz_kp_ap_3h_2000_2010.csv", "bin_end_utc"
    )
    dst = read_table(
        processed / "omni_dst_3h_2000_2010.csv", "bin_end_utc"
    )
    solar = read_table(
        processed / "gfz_f107_daily_2000_2010.csv", "date_utc"
    )

    geomagnetic = combine_geomagnetic(kp_ap, dst)
    solar_qc = solar_quality_control(solar)
    screened = screen_density(density, minimum_coverage=0.95)

    zero_records = protocol["datasets"]["zero_delay"]
    frozen_features_path = verifier.check(zero_records["features"])
    v2_root = frozen_features_path.parents[1]

    expected_solar_qc = read_table(
        v2_root / "solar_daily_qc.csv", "date_utc"
    )

    pd.testing.assert_frame_equal(
        solar_qc,
        expected_solar_qc,
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )

    expected_screened = read_table(
        verifier.check(protocol["supporting_sources"]["density_reference"]),
        "bin_end_utc",
        dtype={"bin_usable": "boolean"},
    )

    pd.testing.assert_frame_equal(
        screened,
        expected_screened,
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=0,
    )

    summary = []

    for case, delay in [("zero_delay", 0), ("delay3h", 3)]:
        records = protocol["datasets"][case]
        config = read_json(verifier.check(records["config"]))

        base, timing = build_base_features(
            screened,
            geomagnetic,
            solar_qc,
            geomagnetic_delay_hours=delay,
        )

        # Preserve each archived experiment's original lag-history convention.
        features = add_lags(
            base,
            lag_hours=config["lag_hours"],
            geomagnetic_history=geomagnetic if delay else None,
            geomagnetic_delay_hours=delay,
        )

        targets = build_targets(
            screened,
            geomagnetic,
            storm_threshold=config["storm_target_kp_threshold"],
        )

        expected_base = read_table(
            verifier.check(records["base_features"])
        )
        expected_features = read_table(
            verifier.check(records["features"])
        )
        expected_targets = read_table(
            verifier.check(records["targets"]),
            dtype={
                "target_bin_usable": "boolean",
                "target_is_storm": "boolean",
            },
        )

        pd.testing.assert_frame_equal(
            base,
            expected_base,
            check_dtype=False,
            check_exact=False,
            rtol=1e-10,
            atol=1e-10,
        )

        pd.testing.assert_frame_equal(
            features,
            expected_features,
            check_dtype=False,
            check_exact=False,
            rtol=1e-10,
            atol=1e-10,
        )

        pd.testing.assert_frame_equal(
            targets,
            expected_targets,
            check_dtype=False,
            check_exact=False,
            rtol=1e-10,
            atol=0,
        )

        partition = read_table(
            verifier.check(records["partition"]),
            dtype={"eligible": "boolean"},
        )

        eligible = (
            np.isfinite(features.to_numpy()).all(axis=1)
            & targets["target_bin_usable"].fillna(False)
            & targets["target_rho_kg_m3"].gt(0)
            & np.isfinite(targets["target_log_rho"].to_numpy())
        )

        pd.testing.assert_series_equal(
            eligible,
            partition["eligible"],
            check_names=False,
            check_dtype=False,
        )

        np.testing.assert_array_equal(
            (
                timing["geomag_source_end_utc"]
                + pd.Timedelta(hours=delay)
            ).to_numpy(),
            base.index.to_numpy(),
        )

        summary.append({
            "case": case,
            "timeline_rows": len(base),
            "base_features": len(base.columns),
            "tabular_features": len(features.columns),
            "eligible_examples": int(eligible.sum()),
            "full_table_reference_comparison": "passed",
        })

    print(json.dumps({
        "solar_quality_control": "passed",
        "density_screening": "passed",
        "experiments": summary,
        "models_retrained": False,
        "original_artifacts_modified": False,
    }, indent=2))


if __name__ == "__main__":
    main()
