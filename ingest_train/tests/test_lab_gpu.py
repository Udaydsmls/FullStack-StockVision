"""The native PyTorch models: shapes, training, save/load, and the GPU when present."""

import numpy as np
import pytest
import torch

from stockvision.lab import torch_models, torch_train
from stockvision.lab.datasets import LabDataset
from stockvision.lab.params import resolve_params
from stockvision.models import available_models, get_model

NEURAL = [n for n in available_models() if get_model(n)["backend"] == "keras"]


def _dataset(n=512, window=24, features=6):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, window, features)).astype("float32")
    y = (X[:, -1, 0] + 0.1 * rng.normal(size=n)).astype("float32")
    split = int(n * 0.8)
    return LabDataset(X[:split], y[:split], X[split:], y[split:], scaler=None, target_scale=1.0, window=window, horizon_bars=1)


def test_every_architecture_has_a_pytorch_version():
    assert set(torch_models.ARCHITECTURES) == set(NEURAL)


@pytest.mark.parametrize("name", NEURAL)
def test_pytorch_model_learns_and_round_trips(name, tmp_path):
    ds = _dataset()
    params = resolve_params(name, {"epochs": 3, "patience": 3, "batch_size": 64})
    events = []
    model, history = torch_train.fit(name, ds, params, emit=lambda kind, **d: events.append(kind))
    assert len(history["val_loss"]) == 3 and events.count("epoch") == 3
    assert np.isfinite(history["loss"]).all()
    before = torch_train.predict(model, ds.X_val)
    assert before.shape == (len(ds.y_val),)
    path = tmp_path / "model.pt"
    torch_train.save(model, path, name, ds.window, ds.X_train.shape[-1], params)
    after = torch_train.predict(torch_train.load(path), ds.X_val)
    np.testing.assert_allclose(after, before, atol=1e-5)


def test_causal_convolutions_never_look_ahead():
    """Changing the last bar must not change what the convolution produced for earlier bars."""
    conv = torch_models.CausalConv1d(3, 4, kernel_size=3, dilation=2)
    x = torch.randn(1, 3, 20)
    changed = x.clone()
    changed[:, :, -1] += 10
    np.testing.assert_allclose(conv(x)[:, :, :-1].detach().numpy(), conv(changed)[:, :, :-1].detach().numpy(), atol=1e-6)


def test_pruning_callback_stops_training():
    ds = _dataset()
    params = resolve_params("lstm", {"epochs": 10, "patience": 10})
    _, history = torch_train.fit("lstm", ds, params, on_epoch=lambda epoch, loss: epoch >= 1)
    assert len(history["val_loss"]) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_training_runs_on_the_gpu():
    from stockvision.lab.device import configure

    assert configure()["device"] == "gpu"
    model, _ = torch_train.fit("attn_lstm", _dataset(), resolve_params("attn_lstm", {"epochs": 1}))
    assert next(model.parameters()).device.type == "cuda"
