"""Persistence-anchored residual LSTM baseline."""

import numpy as np
import pandas as pd
import tensorflow as tf

from ..datasets import (
    fit_sequence_scaler,
    make_sequence_inputs,
    residual_targets,
)
from ._common import forecast_table, selected_features, training_data


def fit_lstm(
    base,
    targets,
    fit_issue_times,
    settings,
    *,
    epochs,
    target_end_cutoff,
    verbose=2,
):
    """Fit a stateless residual LSTM for a fixed number of epochs."""
    training_data(base, targets, fit_issue_times, target_end_cutoff)

    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer.")

    length = settings["sequence_length"]

    scaler = fit_sequence_scaler(
        base,
        fit_issue_times,
        target_end_cutoff=target_end_cutoff,
        sequence_length=length,
    )

    X, _ = make_sequence_inputs(
        base, fit_issue_times, scaler, sequence_length=length
    )
    y = residual_targets(base, targets, fit_issue_times)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(settings["seed"])
    tf.config.experimental.enable_op_determinism()

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(length, base.shape[1])),
        tf.keras.layers.LSTM(
            settings["lstm_units"],
            stateful=False,
        ),
        tf.keras.layers.Dense(
            1,
            kernel_initializer="zeros",
            bias_initializer="zeros",
        ),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=settings["learning_rate"],
            clipnorm=settings["gradient_clip_norm"],
        ),
        loss="mse",
    )

    dataset = (
        tf.data.Dataset.from_tensor_slices((X, y))
        .batch(settings["batch_size"])
        .prefetch(1)
    )

    history = model.fit(
        dataset,
        epochs=epochs,
        callbacks=[tf.keras.callbacks.TerminateOnNaN()],
        verbose=verbose,
    )

    history_table = pd.DataFrame(history.history)

    if (
        len(history_table) != epochs
        or not np.isfinite(history_table["loss"]).all()
    ):
        raise ValueError("Training did not complete the fixed finite-loss epochs.")

    history_table.index = pd.RangeIndex(
        1, len(history_table) + 1, name="epoch"
    )

    return model, scaler, history_table


def predict_lstm(
    model,
    scaler,
    base,
    issue_times,
    *,
    feature_columns,
    sequence_length=25,
    batch_size=256,
    prefix="lstm",
):
    """Add predicted log-density changes to the latest observed log-density."""
    selected_features(base, issue_times, feature_columns)

    if (
        model.input_shape != (None, sequence_length, base.shape[1])
        or model.output_shape != (None, 1)
    ):
        raise ValueError("Unexpected LSTM input/output shape.")

    if any(
        isinstance(layer, tf.keras.layers.LSTM) and layer.stateful
        for layer in model.layers
    ):
        raise ValueError("Stateful LSTMs are not supported by this protocol.")

    X, anchor = make_sequence_inputs(
        base, issue_times, scaler, sequence_length
    )

    predicted_delta = model.predict(
        X, batch_size=batch_size, verbose=0
    )

    if predicted_delta.shape != (len(issue_times), 1):
        raise ValueError("Unexpected residual-prediction shape.")

    log_predictions = (
        anchor + predicted_delta.ravel().astype(np.float64)
    )

    return forecast_table(issue_times, log_predictions, prefix)
