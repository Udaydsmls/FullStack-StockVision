"""Flattened linear regression: the baseline every other architecture has to beat."""

from .registry import register


def build(window, num_features):
    import keras

    return keras.Sequential(
        [
            keras.layers.Input(shape=(window, num_features), name="input"),
            keras.layers.Flatten(),
            keras.layers.Dense(1, name="output"),
        ],
        name="linear",
    )


register("linear", "Flattened linear baseline.", build=build, family="Baseline")
