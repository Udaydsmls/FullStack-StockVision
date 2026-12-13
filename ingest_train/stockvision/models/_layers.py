"""Custom Keras layers shared by the attention models.

Written with ``keras.ops`` so they run on any Keras 3 backend (TensorFlow for
the daily pipeline, PyTorch on the GPU in the DEV lab). The layers are
registered as serializable so saved ``.keras`` files load again after
``import stockvision.models._layers``. The leading underscore keeps
``models/__init__`` from importing Keras just to list models.
"""

import keras
from keras import ops


@keras.saving.register_keras_serializable(package="stockvision")
class PositionalEmbedding(keras.layers.Layer):
    """Adds a learned vector per time step, so attention knows the order of the bars."""

    def __init__(self, length, dim, **kwargs):
        super().__init__(**kwargs)
        self.length = int(length)
        self.dim = int(dim)
        self.embedding = keras.layers.Embedding(input_dim=self.length, output_dim=self.dim)

    def build(self, input_shape):
        self.embedding.build((self.length,))
        super().build(input_shape)

    def call(self, x):
        return x + self.embedding(ops.arange(0, self.length))

    def get_config(self):
        return {**super().get_config(), "length": self.length, "dim": self.dim}


@keras.saving.register_keras_serializable(package="stockvision")
class TemporalAttention(keras.layers.Layer):
    """Additive (Bahdanau) attention pooling over time.

    Scores every time step, softmaxes the scores and returns the weighted sum
    of the hidden states, so the network can focus on the bars in the window
    that matter for the prediction instead of only the last one.
    """

    def __init__(self, units=32, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.project = keras.layers.Dense(self.units, activation="tanh")
        self.score = keras.layers.Dense(1, use_bias=False)

    def build(self, input_shape):
        self.project.build(input_shape)
        self.score.build((*input_shape[:-1], self.units))
        super().build(input_shape)

    def call(self, hidden):
        weights = ops.softmax(self.score(self.project(hidden)), axis=1)  # (batch, time, 1)
        return ops.sum(weights * hidden, axis=1)

    def get_config(self):
        return {**super().get_config(), "units": self.units}
