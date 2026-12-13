"""Encoder-only Transformer (Vaswani et al., 2017) over the price window."""

from .hyperparams import Bool, Float, Int
from .registry import register

NUM_BLOCKS = 2
NUM_HEADS = 4
HEAD_SIZE = 32
FF_DIM = 64
DROPOUT = 0.1

HYPERPARAMS = (
    Int("num_blocks", "Encoder blocks", NUM_BLOCKS, 1, 6),
    Int("num_heads", "Attention heads", NUM_HEADS, 1, 8),
    Int("head_size", "Head size", HEAD_SIZE, 8, 64, step=8),
    Int("ff_dim", "Feed-forward size", FF_DIM, 16, 256, step=16),
    Float("dropout", "Dropout", DROPOUT, 0.0, 0.5),
    Bool("positional", "Positional embedding", False, help="Let attention know the order of the bars."),
)


def _encoder_block(x, num_heads, head_size, ff_dim, dropout):
    """Self-attention then a feed-forward layer, each with a residual connection."""
    import keras

    attention = keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=head_size, dropout=dropout)(x, x)
    x = keras.layers.LayerNormalization(epsilon=1e-6)(x + attention)

    feed_forward = keras.layers.Dense(ff_dim, activation="relu")(x)
    feed_forward = keras.layers.Dense(x.shape[-1])(feed_forward)
    feed_forward = keras.layers.Dropout(dropout)(feed_forward)
    return keras.layers.LayerNormalization(epsilon=1e-6)(x + feed_forward)


def build(
    window,
    num_features,
    num_blocks=NUM_BLOCKS,
    num_heads=NUM_HEADS,
    head_size=HEAD_SIZE,
    ff_dim=FF_DIM,
    dropout=DROPOUT,
    positional=False,
):
    import keras

    from ._layers import PositionalEmbedding

    inputs = keras.layers.Input(shape=(window, num_features), name="input")
    x = keras.layers.Dense(head_size * num_heads)(inputs)  # project into the model width
    if positional:
        x = PositionalEmbedding(window, head_size * num_heads)(x)
    for _ in range(num_blocks):
        x = _encoder_block(x, num_heads, head_size, ff_dim, dropout)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dense(32, activation="relu")(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(1, name="output")(x)
    return keras.Model(inputs, outputs, name="transformer")


register(
    "transformer", "Multi-head self-attention encoder.", build=build, hyperparams=HYPERPARAMS, family="Attention"
)
