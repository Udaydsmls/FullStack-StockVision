"""Native PyTorch versions of the lab's neural architectures.

Same layers, sizes and hyperparameter names as the Keras builders in
``stockvision/models`` (which the daily pipeline exports to ONNX), but run
directly on PyTorch so recurrent layers use the fused cuDNN kernels on an
NVIDIA GPU. Keras-on-PyTorch was measured ~75x slower for LSTMs; this path is
what makes GPU training worthwhile.

Every model maps ``(batch, window, features)`` -> ``(batch,)``.
"""

import torch
from torch import nn
from torch.nn import functional as F

from ..models import get_model
from ..models.hyperparams import resolve


def _last(output):
    return output[:, -1, :]


class _MLPHead(nn.Module):
    def __init__(self, inputs, hidden, dropout=0.0, dropout_after=False):
        super().__init__()
        self.hidden = nn.Linear(inputs, hidden)
        self.out = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout) if dropout_after else nn.Identity()

    def forward(self, x):
        return self.out(self.dropout(F.relu(self.hidden(x)))).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, window, num_features, units=64, dropout=0.2, dense_units=16):
        super().__init__()
        self.lstm1 = nn.LSTM(num_features, units, batch_first=True)
        self.lstm2 = nn.LSTM(units, max(1, units // 2), batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = _MLPHead(max(1, units // 2), dense_units)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(self.dropout(x))
        return self.head(self.dropout(_last(x)))


class BiLSTMNet(nn.Module):
    def __init__(self, window, num_features, units=48, dropout=0.25, dense_units=16):
        super().__init__()
        second = max(1, units // 2)
        self.lstm1 = nn.LSTM(num_features, units, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(2 * units, second, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.head = _MLPHead(2 * second, dense_units)

    def forward(self, x):
        x, _ = self.lstm1(x)
        _, (h, _) = self.lstm2(self.dropout(x))
        # Final forward state and final backward state, like Keras' Bidirectional(return_sequences=False).
        return self.head(self.dropout(torch.cat([h[-2], h[-1]], dim=-1)))


class GRUNet(nn.Module):
    def __init__(self, window, num_features, units=64, dropout=0.2, dense_units=16):
        super().__init__()
        self.gru1 = nn.GRU(num_features, units, batch_first=True)
        self.gru2 = nn.GRU(units, max(1, units // 2), batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = _MLPHead(max(1, units // 2), dense_units)

    def forward(self, x):
        x, _ = self.gru1(x)
        x, _ = self.gru2(self.dropout(x))
        return self.head(_last(x))


class CausalConv1d(nn.Conv1d):
    """Conv over time that only looks backwards (left-padded), like Keras padding='causal'."""

    def __init__(self, inputs, outputs, kernel_size, dilation=1):
        super().__init__(inputs, outputs, kernel_size, dilation=dilation)
        self._pad = (kernel_size - 1) * dilation

    def forward(self, x):  # x: (batch, channels, time)
        return super().forward(F.pad(x, (self._pad, 0)))


class CNNLSTMNet(nn.Module):
    def __init__(self, window, num_features, filters=32, kernel_size=3, lstm_units=48, dropout=0.2, dense_units=16):
        super().__init__()
        self.conv1 = CausalConv1d(num_features, filters, kernel_size)
        self.conv2 = CausalConv1d(filters, filters, kernel_size)
        self.lstm = nn.LSTM(filters, lstm_units, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = _MLPHead(lstm_units, dense_units)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = F.max_pool1d(F.relu(self.conv2(F.relu(self.conv1(x)))), kernel_size=2)
        x, _ = self.lstm(x.transpose(1, 2))
        return self.head(self.dropout(_last(x)))


class LinearNet(nn.Module):
    def __init__(self, window, num_features):
        super().__init__()
        self.out = nn.Linear(window * num_features, 1)

    def forward(self, x):
        return self.out(x.flatten(1)).squeeze(-1)


class _TCNBlock(nn.Module):
    def __init__(self, inputs, filters, kernel_size, dilation, dropout):
        super().__init__()
        self.conv1 = CausalConv1d(inputs, filters, kernel_size, dilation)
        self.conv2 = CausalConv1d(filters, filters, kernel_size, dilation)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = nn.Conv1d(inputs, filters, 1) if inputs != filters else nn.Identity()

    def forward(self, x):
        y = self.dropout(F.relu(self.conv1(x)))
        y = self.dropout(F.relu(self.conv2(y)))
        return self.shortcut(x) + y


class TCNNet(nn.Module):
    def __init__(self, window, num_features, filters=32, kernel_size=3, levels=4, dropout=0.1, dense_units=32):
        super().__init__()
        blocks, channels = [], num_features
        for level in range(levels):
            blocks.append(_TCNBlock(channels, filters, kernel_size, 2**level, dropout))
            channels = filters
        self.blocks = nn.Sequential(*blocks)
        self.head = _MLPHead(filters, dense_units)

    def forward(self, x):
        x = self.blocks(x.transpose(1, 2))
        return self.head(x[:, :, -1])


class _PostNormBlock(nn.Module):
    """Transformer encoder block as in the Keras model: attention / feed-forward, each + residual + LayerNorm."""

    def __init__(self, width, heads, ff_dim, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.ff1 = nn.Linear(width, ff_dim)
        self.ff2 = nn.Linear(ff_dim, width)
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)

    def forward(self, x):
        attended, _ = self.attention(x, x, x, need_weights=False)
        x = self.norm1(x + attended)
        return self.norm2(x + self.dropout(self.ff2(F.relu(self.ff1(x)))))


class TransformerNet(nn.Module):
    def __init__(self, window, num_features, num_blocks=2, num_heads=4, head_size=32, ff_dim=64, dropout=0.1, positional=False):
        super().__init__()
        width = num_heads * head_size
        self.project = nn.Linear(num_features, width)
        self.position = nn.Parameter(torch.zeros(1, window, width)) if positional else None
        self.blocks = nn.ModuleList(_PostNormBlock(width, num_heads, ff_dim, dropout) for _ in range(num_blocks))
        self.dropout = nn.Dropout(dropout)
        self.head = _MLPHead(width, 32, dropout, dropout_after=True)

    def forward(self, x):
        x = self.project(x)
        if self.position is not None:
            x = x + self.position
        for block in self.blocks:
            x = block(x)
        return self.head(x.mean(dim=1))


class AttnLSTMNet(nn.Module):
    def __init__(self, window, num_features, units=64, attention_units=32, dropout=0.2, dense_units=32):
        super().__init__()
        self.lstm = nn.LSTM(num_features, units, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.project = nn.Linear(units, attention_units)
        self.score = nn.Linear(attention_units, 1, bias=False)
        self.head = _MLPHead(units, dense_units, dropout, dropout_after=True)

    def forward(self, x):
        hidden, _ = self.lstm(x)
        hidden = self.dropout(hidden)
        weights = torch.softmax(self.score(torch.tanh(self.project(hidden))), dim=1)  # (batch, time, 1)
        return self.head((weights * hidden).sum(dim=1))


class _PreNormBlock(nn.Module):
    def __init__(self, width, heads, ff_dim, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.ff1 = nn.Linear(width, ff_dim)
        self.ff2 = nn.Linear(ff_dim, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.norm1(x)
        attended, _ = self.attention(y, y, y, need_weights=False)
        x = x + self.dropout(attended)
        return x + self.dropout(self.ff2(F.gelu(self.ff1(self.norm2(x)))))


class PatchTSTNet(nn.Module):
    def __init__(self, window, num_features, patch_len=8, stride=4, d_model=64, num_heads=4, num_blocks=2, ff_dim=128, dropout=0.1):
        super().__init__()
        patch_len = max(1, min(patch_len, window))
        stride = max(1, min(stride, patch_len))
        num_patches = (window - patch_len) // stride + 1
        if d_model % num_heads:
            d_model = num_heads * max(1, d_model // num_heads)  # attention needs width divisible by heads
        self.patch = nn.Conv1d(num_features, d_model, kernel_size=patch_len, stride=stride)
        self.position = nn.Parameter(torch.zeros(1, num_patches, d_model))
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(_PreNormBlock(d_model, num_heads, ff_dim, dropout) for _ in range(num_blocks))
        self.norm = nn.LayerNorm(d_model, eps=1e-6)
        self.out = nn.Linear(num_patches * d_model, 1)

    def forward(self, x):
        x = self.patch(x.transpose(1, 2)).transpose(1, 2) + self.position
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        return self.out(self.dropout(self.norm(x).flatten(1))).squeeze(-1)


ARCHITECTURES = {
    "lstm": LSTMNet,
    "bilstm": BiLSTMNet,
    "gru": GRUNet,
    "cnn_lstm": CNNLSTMNet,
    "linear": LinearNet,
    "tcn": TCNNet,
    "transformer": TransformerNet,
    "attn_lstm": AttnLSTMNet,
    "patchtst": PatchTSTNet,
}


def build(model_name, window, num_features, settings=None):
    """A PyTorch module for ``model_name``. ``settings`` may hold common training settings too; only
    the model's own hyperparameters are used."""
    if model_name not in ARCHITECTURES:
        raise ValueError(f"No PyTorch version of '{model_name}'")
    own = resolve(get_model(model_name)["hyperparams"], settings or {})
    return ARCHITECTURES[model_name](window, num_features, **own)
