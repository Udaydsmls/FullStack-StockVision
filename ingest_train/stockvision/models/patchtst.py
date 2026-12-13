"""PatchTST-style Transformer (Nie et al., 2023, "A Time Series is Worth 64 Words").

The window is cut into overlapping patches (short runs of bars), each patch is
embedded as one token, and a Transformer encoder attends across patches. Patch
tokens carry local shape, so attention compares whole price patterns rather
than single bars, which is what makes this design strong at recognising
recurring historical patterns.
"""

from .hyperparams import Float, Int
from .registry import register

HYPERPARAMS = (
    Int("patch_len", "Patch length (bars)", 8, 2, 32, help="Bars per patch token."),
    Int("stride", "Patch stride (bars)", 4, 1, 16),
    Int("d_model", "Model width", 64, 16, 256, step=16),
    Int("num_heads", "Attention heads", 4, 1, 8),
    Int("num_blocks", "Encoder blocks", 2, 1, 6),
    Int("ff_dim", "Feed-forward size", 128, 32, 512, step=32),
    Float("dropout", "Dropout", 0.1, 0.0, 0.5),
)


def _encoder_block(x, d_model, num_heads, ff_dim, dropout):
    """Pre-norm Transformer block, which trains more stably on small datasets."""
    import keras

    y = keras.layers.LayerNormalization(epsilon=1e-6)(x)
    y = keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=max(1, d_model // num_heads), dropout=dropout)(y, y)
    x = x + keras.layers.Dropout(dropout)(y)
    y = keras.layers.LayerNormalization(epsilon=1e-6)(x)
    y = keras.layers.Dense(ff_dim, activation="gelu")(y)
    y = keras.layers.Dense(d_model)(y)
    return x + keras.layers.Dropout(dropout)(y)


def build(window, num_features, patch_len=8, stride=4, d_model=64, num_heads=4, num_blocks=2, ff_dim=128, dropout=0.1):
    import keras

    from ._layers import PositionalEmbedding

    patch_len = max(1, min(patch_len, window))
    stride = max(1, min(stride, patch_len))
    num_patches = (window - patch_len) // stride + 1

    inputs = keras.layers.Input(shape=(window, num_features), name="input")
    # A strided convolution is exactly "flatten each patch, then project it to d_model".
    x = keras.layers.Conv1D(d_model, kernel_size=patch_len, strides=stride, padding="valid")(inputs)
    x = PositionalEmbedding(num_patches, d_model)(x)
    x = keras.layers.Dropout(dropout)(x)
    for _ in range(num_blocks):
        x = _encoder_block(x, d_model, num_heads, ff_dim, dropout)
    x = keras.layers.LayerNormalization(epsilon=1e-6)(x)
    x = keras.layers.Flatten()(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(1, name="output")(x)
    return keras.Model(inputs, outputs, name="patchtst")


register(
    "patchtst",
    "PatchTST: attention across patches of bars, strong at historical pattern matching.",
    build=build,
    hyperparams=HYPERPARAMS,
    family="Attention",
)
