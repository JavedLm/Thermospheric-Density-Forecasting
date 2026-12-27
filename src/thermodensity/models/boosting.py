"""Absolute-log-density gradient-boosting baseline."""

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.utils.validation import check_is_fitted

from ._common import forecast_table, selected_features, training_data


def fit_boosting(
    features,
    targets,
    fit_issue_times,
    parameters,
    *,
    target_end_cutoff,
):
    """Fit with explicitly bounded labels and no internal random validation."""
    X, y = training_data(
        features, targets, fit_issue_times, target_end_cutoff
    )

    if parameters.get("early_stopping") is not False:
        raise ValueError("Explicitly disable internal early stopping.")

    model = HistGradientBoostingRegressor(**parameters)
    model.fit(X, y)
    return model


def predict_boosting(model, features, issue_times, prefix="gb"):
    """Predict absolute log-density without receiving future observations."""
    if not isinstance(model, HistGradientBoostingRegressor):
        raise TypeError("Expected HistGradientBoostingRegressor.")

    check_is_fitted(model)

    X = selected_features(
        features,
        issue_times,
        expected_columns=model.feature_names_in_,
    )

    return forecast_table(
        issue_times,
        model.predict(X),
        prefix,
    )
