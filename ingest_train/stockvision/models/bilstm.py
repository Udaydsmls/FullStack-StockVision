"""Bidirectional LSTM: reads each window forwards and backwards."""

from .hyperparams import Float, Int
from .registry import register

HYPERPARAMS = (
    Int("units", "LSTM units", 48, 16, 256, step=8, help="Per direction, first layer; the second has half."),
    Float("dropout", "Dropout", 0.25, 0.0, 0.5),
    Int("dense_units", "Dense units", 16, 8, 128, step=8),
)


def build(window, num_features, units=48, dropout=0.25, dense_units=16):
    import keras

    return keras.Sequential(
        [
            keras.layers.Input(shape=(window, num_features), name="input"),
            keras.layers.Bidirectional(keras.layers.LSTM(units, return_sequences=True)),
            keras.layers.Dropout(dropout),
            keras.layers.Bidirectional(keras.layers.LSTM(max(1, units // 2))),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(dense_units, activation="relu"),
            keras.layers.Dense(1, name="output"),
        ],
        name="bilstm",
    )


register("bilstm", "Bidirectional LSTM stack.", build=build, hyperparams=HYPERPARAMS, family="Recurrent")
