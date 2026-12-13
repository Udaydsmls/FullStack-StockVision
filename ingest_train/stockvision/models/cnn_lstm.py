"""1-D convolutions pick up short patterns, then an LSTM handles the longer trend."""

from .hyperparams import Float, Int
from .registry import register

HYPERPARAMS = (
    Int("filters", "Conv filters", 32, 8, 128, step=8),
    Int("kernel_size", "Kernel size", 3, 2, 9),
    Int("lstm_units", "LSTM units", 48, 16, 256, step=16),
    Float("dropout", "Dropout", 0.2, 0.0, 0.5),
    Int("dense_units", "Dense units", 16, 8, 128, step=8),
)


def build(window, num_features, filters=32, kernel_size=3, lstm_units=48, dropout=0.2, dense_units=16):
    import keras

    return keras.Sequential(
        [
            keras.layers.Input(shape=(window, num_features), name="input"),
            keras.layers.Conv1D(filters, kernel_size=kernel_size, padding="causal", activation="relu"),
            keras.layers.Conv1D(filters, kernel_size=kernel_size, padding="causal", activation="relu"),
            keras.layers.MaxPool1D(pool_size=2),
            keras.layers.LSTM(lstm_units),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(dense_units, activation="relu"),
            keras.layers.Dense(1, name="output"),
        ],
        name="cnn_lstm",
    )


register("cnn_lstm", "1-D CNN front-end feeding an LSTM.", build=build, hyperparams=HYPERPARAMS, family="Convolutional")
