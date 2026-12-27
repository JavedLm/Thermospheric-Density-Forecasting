"""Adaptive Random Forest fitting and chronological online forecasting."""

from collections import deque
from importlib.metadata import version
from pathlib import Path

import copy
import hashlib
import json
import pickle

import numpy as np
import pandas as pd
from river import drift, forest

from ..datasets import HORIZON, _utc_boundary
from ._common import forecast_table, selected_features, training_data


def _versions():
    return {
        "river": version("river"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": version("scipy"),
    }


def _table_digest(table):
    header = {
        "columns": table.columns.tolist(),
        "dtypes": [str(dtype) for dtype in table.dtypes],
    }
    digest = hashlib.sha256(
        json.dumps(header, sort_keys=True).encode("utf-8")
    )
    digest.update(
        pd.util.hash_pandas_object(table, index=True).to_numpy().tobytes()
    )
    return digest.hexdigest()


def _model_digest(model):
    return hashlib.sha256(
        pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
    ).hexdigest()


def _save_state(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")

    with temporary.open("wb") as handle:
        pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)

    temporary.replace(path)


def _checkpoint(state, path, every, total, progress):
    completed = state["processed_rows"]

    if completed % every == 0 or completed == total:
        if path is not None:
            _save_state(path, state)
        if progress is not None:
            progress(completed, total)


def _check_checkpoint_interval(value):
    if not isinstance(value, int) or value < 1:
        raise ValueError("checkpoint_every must be a positive integer.")


def _require_fitted(model):
    if not isinstance(model, forest.ARFRegressor) or len(model) == 0:
        raise ValueError("Expected an initialized ARFRegressor.")


def _predict_one(model, x):
    value = model.predict_one(x)
    if value is None or not np.isfinite(value):
        raise ValueError("ARF returned an invalid prediction.")
    return float(value)


def make_arf(settings):
    """Create a fresh forest using explicit detector settings."""
    for name in ["drift_delta", "warning_delta"]:
        if not 0 < settings[name] < 1:
            raise ValueError(f"Invalid {name}.")

    return forest.ARFRegressor(
        **settings["parameters"],
        drift_detector=drift.ADWIN(delta=settings["drift_delta"]),
        warning_detector=drift.ADWIN(delta=settings["warning_delta"]),
    )


def fit_arf(
    features,
    targets,
    fit_issue_times,
    settings,
    *,
    target_end_cutoff,
    checkpoint_path=None,
    checkpoint_every=2000,
    progress=None,
):
    """Fit one chronological pass, optionally resuming a package checkpoint.

    Checkpoints are pickle files. Load only checkpoints from trusted runs.
    The progress callback receives (completed_rows, total_rows).
    """
    _check_checkpoint_interval(checkpoint_every)

    X, future_log = training_data(
        features, targets, fit_issue_times, target_end_cutoff
    )
    labels = future_log - X["log_rho_3h"]

    binding = {
        "stage": "package_arf_fit_v1",
        "settings": copy.deepcopy(settings),
        "versions": _versions(),
        "features_sha256": _table_digest(X),
        "labels_sha256": _table_digest(labels.to_frame("delta_log")),
        "target_end_cutoff": _utc_boundary(target_end_cutoff).isoformat(),
    }

    path = Path(checkpoint_path) if checkpoint_path is not None else None

    if path is not None and path.is_file():
        with path.open("rb") as handle:
            state = pickle.load(handle)

        completed = state["processed_rows"]

        if (
            state["binding"] != binding
            or not isinstance(completed, int)
            or not 0 <= completed <= len(X)
            or not isinstance(state["model"], forest.ARFRegressor)
        ):
            raise ValueError("Incompatible fitting checkpoint.")

        expected_end = (
            (fit_issue_times[completed - 1] + HORIZON).isoformat()
            if completed else None
        )
        if state["last_target_end_utc"] != expected_end:
            raise ValueError("Fitting checkpoint progress is misaligned.")
    else:
        state = {
            "binding": binding,
            "model": make_arf(settings),
            "processed_rows": 0,
            "last_target_end_utc": None,
        }

    for position in range(state["processed_rows"], len(X)):
        issue = fit_issue_times[position]

        state["model"].learn_one(
            X.loc[issue].to_dict(),
            float(labels.at[issue]),
        )
        state["processed_rows"] = position + 1
        state["last_target_end_utc"] = (issue + HORIZON).isoformat()

        _checkpoint(
            state, path, checkpoint_every, len(X), progress
        )

    _require_fitted(state["model"])

    if len(state["model"]) != settings["parameters"]["n_models"]:
        raise ValueError("Unexpected fitted tree count.")

    return state["model"]


def predict_arf(
    model,
    features,
    issue_times,
    *,
    feature_columns,
    prefix="arf_frozen",
):
    """Predict without learning; return persistence-anchored log-density."""
    _require_fitted(model)
    X = selected_features(features, issue_times, feature_columns)

    predictions = [
        float(X.at[issue, "log_rho_3h"])
        + _predict_one(model, X.loc[issue].to_dict())
        for issue in issue_times
    ]

    return forecast_table(issue_times, predictions, prefix)


def replay_online_arf(
    initial_model,
    features,
    observed_log,
    issue_times,
    *,
    feature_columns,
    checkpoint_path=None,
    checkpoint_every=1000,
    progress=None,
):
    """Compare frozen and updating copies of the same initial forest.

    Labels are indexed by forecast issue time and revealed at issue + 3h.
    The returned state retains the final pending label.
    """
    _require_fitted(initial_model)
    _check_checkpoint_interval(checkpoint_every)

    X = selected_features(features, issue_times, feature_columns)

    if not issue_times.equals(issue_times.floor("3h")):
        raise ValueError("Forecast issues must align with three-hour UTC bins.")

    if not issue_times.to_series().diff().dropna().ge(HORIZON).all():
        raise ValueError("This protocol requires nonoverlapping forecast intervals.")

    if (
        observed_log.index.has_duplicates
        or not issue_times.isin(observed_log.index).all()
    ):
        raise ValueError("Missing or duplicate label timestamps.")

    labels = observed_log.reindex(issue_times)
    frozen_digest = _model_digest(initial_model)

    binding = {
        "stage": "package_arf_online_v1",
        "versions": _versions(),
        "initial_model_sha256": frozen_digest,
        "features_sha256": _table_digest(X),
        "labels_sha256": _table_digest(labels.to_frame("observed_log")),
        "label_availability": "issue_time + 3 hours",
    }

    path = Path(checkpoint_path) if checkpoint_path is not None else None

    if path is not None and path.is_file():
        with path.open("rb") as handle:
            state = pickle.load(handle)

        completed = state["processed_rows"]

        if (
            state["binding"] != binding
            or not isinstance(completed, int)
            or not 0 <= completed <= len(X)
            or not isinstance(state["model"], forest.ARFRegressor)
            or len(state["records"]) != completed
            or state["updates_used"] != max(0, completed - 1)
            or len(state["updates"]) != state["updates_used"]
            or len(state["pending"]) != int(completed > 0)
        ):
            raise ValueError("Incompatible online checkpoint.")

        if completed:
            saved_issues = pd.DatetimeIndex(
                [row["issue_time_utc"] for row in state["records"]]
            )
            expected_pending = (
                issue_times[completed - 1],
                issue_times[completed - 1] + HORIZON,
            )

            if (
                not saved_issues.equals(issue_times[:completed])
                or state["pending"][0] != expected_pending
            ):
                raise ValueError("Online checkpoint timestamps are misaligned.")
    else:
        state = {
            "binding": binding,
            "model": copy.deepcopy(initial_model),
            "processed_rows": 0,
            "updates_used": 0,
            "initial_drifts": int(initial_model.n_drifts_detected()),
            "initial_warnings": int(initial_model.n_warnings_detected()),
            "last_label_end_utc": None,
            "pending": deque(),
            "records": [],
            "updates": [],
        }

    for position in range(state["processed_rows"], len(X)):
        issue = issue_times[position]

        while state["pending"] and state["pending"][0][1] <= issue:
            source_issue, available_at = state["pending"].popleft()

            # Only due labels reach the learner; hashes above are provenance only.
            observed = float(labels.at[source_issue])
            anchor = float(X.at[source_issue, "log_rho_3h"])

            if not np.isfinite(observed):
                raise ValueError("A completed forecast has an invalid label.")

            delta = observed - anchor
            drifts_before = state["model"].n_drifts_detected()
            warnings_before = state["model"].n_warnings_detected()

            state["model"].learn_one(
                X.loc[source_issue].to_dict(),
                delta,
            )

            state["updates_used"] += 1
            state["last_label_end_utc"] = available_at

            state["updates"].append({
                "source_issue_utc": source_issue,
                "label_available_utc": available_at,
                "applied_at_issue_utc": issue,
                "observed_delta_log": delta,
                "drifts_added": int(
                    state["model"].n_drifts_detected() - drifts_before
                ),
                "warnings_added": int(
                    state["model"].n_warnings_detected() - warnings_before
                ),
            })

        x = X.loc[issue].to_dict()
        anchor = float(X.at[issue, "log_rho_3h"])

        state["records"].append({
            "issue_time_utc": issue,
            "arf_frozen_log_rho": anchor + _predict_one(initial_model, x),
            "arf_online_log_rho": anchor + _predict_one(state["model"], x),
            "updates_used": state["updates_used"],
            "latest_label_end_utc": state["last_label_end_utc"],
            "drift_alarms": int(
                state["model"].n_drifts_detected() - state["initial_drifts"]
            ),
            "warning_alarms": int(
                state["model"].n_warnings_detected() - state["initial_warnings"]
            ),
        })

        state["pending"].append((issue, issue + HORIZON))
        state["processed_rows"] = position + 1
        _checkpoint(state, path, checkpoint_every, len(X), progress)

    if _model_digest(initial_model) != frozen_digest:
        raise ValueError("The frozen initial forest changed.")

    trace = pd.DataFrame(state["records"]).set_index("issue_time_utc")
    trace["latest_label_end_utc"] = pd.to_datetime(
        trace["latest_label_end_utc"], utc=True
    )

    if not trace.index.equals(issue_times):
        raise ValueError("The final forecast timeline differs.")

    if (
        state["updates_used"] != len(X) - 1
        or len(state["pending"]) != 1
    ):
        raise ValueError("Unexpected revealed or pending label counts.")

    np.testing.assert_array_equal(
        trace["updates_used"].to_numpy(),
        np.arange(len(X)),
    )

    forecasts = forecast_table(
        issue_times,
        trace["arf_frozen_log_rho"].to_numpy(),
        "arf_frozen",
    )

    online = forecast_table(
        issue_times,
        trace["arf_online_log_rho"].to_numpy(),
        "arf_online",
    )

    forecasts["arf_online_log_rho"] = online["arf_online_log_rho"]
    forecasts["arf_online_rho_kg_m3"] = online["arf_online_rho_kg_m3"]

    update_columns = [
        "source_issue_utc", "label_available_utc", "applied_at_issue_utc",
        "observed_delta_log", "drifts_added", "warnings_added",
    ]
    updates = pd.DataFrame(state["updates"], columns=update_columns)

    if len(updates):
        if (
            not pd.DatetimeIndex(updates["source_issue_utc"]).equals(
                issue_times[:-1]
            )
            or not updates["label_available_utc"].le(
                updates["applied_at_issue_utc"]
            ).all()
        ):
            raise ValueError("Invalid label-update ordering.")

    return forecasts, trace, updates, state
