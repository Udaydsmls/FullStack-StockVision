"""Two-layer LSTM with dropout."""

from .hyperparams import Float, Int
from .registry import register

HYPERPARAMS = (
    Int("units", "LSTM units", 64, 16, 256, step=16, help="First layer; the second layer has half as many."),
    Float("dropout", "Dropout", 0.2, 0.0, 0.5),
    Int("dense_units", "Dense units", 16, 8, 128, step=8),
)


def build(window, num_features, units=64, dropout=0.2, dense_units=16):
    # Keras is imported here so that just listing the models stays fast. Plain `keras` (Keras 3)
    # runs on TensorFlow or, in the DEV lab with a GPU, on PyTorch.
    import keras

    return keras.Sequential(
        [
            keras.layers.Input(shape=(window, num_features), name="input"),
            keras.layers.LSTM(units, return_sequences=True),
            keras.layers.Dropout(dropout),
            keras.layers.LSTM(max(1, units // 2)),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(dense_units, activation="relu"),
            keras.layers.Dense(1, name="output"),
        ],
        name="lstm",
    )


register("lstm", "Two-layer LSTM with dropout.", build=build, hyperparams=HYPERPARAMS, family="Recurrent")
