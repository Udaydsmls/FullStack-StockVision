"""Temporal Convolutional Network (Bai, Kolter & Koltun, 2018).

Stacked dilated causal convolutions see far back in time without the cost of
an RNN. Each dilation doubles, so four blocks cover 30 days of history.
"""

from .hyperparams import Float, Int
from .registry import register

FILTERS = 32
KERNEL_SIZE = 3
DILATIONS = (1, 2, 4, 8)
DROPOUT = 0.1

HYPERPARAMS = (
    Int("filters", "Filters", FILTERS, 8, 128, step=8),
    Int("kernel_size", "Kernel size", KERNEL_SIZE, 2, 7),
    Int("levels", "Dilation levels", len(DILATIONS), 2, 7, help="Dilations 1, 2, 4, ... 2^(levels-1)."),
    Float("dropout", "Dropout", DROPOUT, 0.0, 0.5),
    Int("dense_units", "Dense units", 32, 8, 128, step=8),
)


def _residual_block(x, dilation, filters, kernel_size, dropout):
    """Two dilated convolutions, added back onto the block's input."""
    import keras

    shortcut = x
    for _ in range(2):
        x = keras.layers.Conv1D(
            filters,
            kernel_size=kernel_size,
            padding="causal",
            dilation_rate=dilation,
            activation="relu",
        )(x)
        x = keras.layers.Dropout(dropout)(x)
    if shortcut.shape[-1] != filters:
        # Match the channel count so the two branches can be added.
        shortcut = keras.layers.Conv1D(filters, kernel_size=1, padding="same")(shortcut)
    return keras.layers.Add()([shortcut, x])


def build(
    window,
    num_features,
    filters=FILTERS,
    kernel_size=KERNEL_SIZE,
    levels=len(DILATIONS),
    dropout=DROPOUT,
    dense_units=32,
):
    import keras

    inputs = keras.layers.Input(shape=(window, num_features), name="input")
    x = inputs
    for level in range(levels):
        x = _residual_block(x, 2**level, filters, kernel_size, dropout)
    x = keras.layers.Lambda(lambda t: t[:, -1, :])(x)  # keep the most recent step
    x = keras.layers.Dense(dense_units, activation="relu")(x)
    outputs = keras.layers.Dense(1, name="output")(x)
    return keras.Model(inputs, outputs, name="tcn")


register(
    "tcn", "Dilated causal convolutions with residual connections.", build=build, hyperparams=HYPERPARAMS, family="Convolutional"
)
