"""LSTM encoder with temporal attention (Bahdanau, Cho & Bengio, 2015).

A plain LSTM summarises the window in its final state, which tends to forget
older bars. Attention pooling lets the network weight every bar in the window
and focus on the ones that resemble useful historical patterns.
"""

from .hyperparams import Float, Int
from .registry import register

HYPERPARAMS = (
    Int("units", "LSTM units", 64, 16, 256, step=16),
    Int("attention_units", "Attention units", 32, 8, 128, step=8),
    Float("dropout", "Dropout", 0.2, 0.0, 0.5),
    Int("dense_units", "Dense units", 32, 8, 128, step=8),
)


def build(window, num_features, units=64, attention_units=32, dropout=0.2, dense_units=32):
    import keras

    from ._layers import TemporalAttention

    inputs = keras.layers.Input(shape=(window, num_features), name="input")
    x = keras.layers.LSTM(units, return_sequences=True)(inputs)
    x = keras.layers.Dropout(dropout)(x)
    x = TemporalAttention(attention_units)(x)
    x = keras.layers.Dense(dense_units, activation="relu")(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(1, name="output")(x)
    return keras.Model(inputs, outputs, name="attn_lstm")


register(
    "attn_lstm",
    "LSTM with temporal attention: weighs every bar in the window.",
    build=build,
    hyperparams=HYPERPARAMS,
    family="Attention",
)
