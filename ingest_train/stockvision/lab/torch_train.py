"""Training loop, prediction and save/load for the native PyTorch models.

Mirrors what ``model.fit`` did in the Keras path: Adam, Huber (delta 1) or MSE
loss, shuffled mini-batches, early stopping on validation loss that restores
the best weights, and one ``epoch`` event per epoch. ``on_epoch`` lets the
Bayesian search prune a trial between epochs.
"""

import copy
import random

import numpy as np
import torch

from .. import config
from . import torch_models

MAX_ON_DEVICE_BYTES = 1_500_000_000  # keep datasets this small on the GPU; stream bigger ones per batch


def _noop(*_args, **_kwargs):
    pass


def device():
    from .device import configure

    return torch.device("cuda" if configure()["device"] == "gpu" else "cpu")


def set_seeds(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _tensor(array, where):
    return torch.as_tensor(np.ascontiguousarray(array), dtype=torch.float32, device=where)


def fit(model_name, dataset, params, emit=_noop, on_epoch=None):
    """Train; returns (model on its device, history dict with 'loss' and 'val_loss')."""
    set_seeds()
    dev = device()
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    num_features = int(dataset.X_train.shape[-1])
    model = torch_models.build(model_name, dataset.window, num_features, params).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    loss_fn = torch.nn.HuberLoss(delta=1.0) if params["loss"] == "huber" else torch.nn.MSELoss()

    big = dataset.X_train.nbytes + dataset.X_val.nbytes > MAX_ON_DEVICE_BYTES
    store = torch.device("cpu") if big else dev
    X_train, y_train = _tensor(dataset.X_train, store), _tensor(dataset.y_train, store)
    X_val, y_val = _tensor(dataset.X_val, store), _tensor(dataset.y_val, store)
    batch = int(params["batch_size"])
    epochs = int(params["epochs"])
    generator = torch.Generator(device="cpu").manual_seed(config.SEED)

    history = {"loss": [], "val_loss": []}
    best, best_state, waited = np.inf, None, 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(X_train), generator=generator)
        total = 0.0
        for start in range(0, len(order), batch):
            index = order[start : start + batch]
            xb, yb = X_train[index].to(dev, non_blocking=True), y_train[index].to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        train_loss = total / len(X_train)
        val_loss = _evaluate(model, X_val, y_val, loss_fn, dev)
        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        emit("epoch", epoch=epoch + 1, epochs=epochs, loss=train_loss, val_loss=val_loss)

        if val_loss < best - 1e-7:
            best, best_state, waited = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
        if on_epoch is not None and on_epoch(epoch, val_loss):
            break  # pruned by the Bayesian search
        if waited >= int(params["patience"]):
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def _evaluate(model, X, y, loss_fn, dev, batch=4096):
    model.eval()
    total = 0.0
    for start in range(0, len(X), batch):
        xb, yb = X[start : start + batch].to(dev), y[start : start + batch].to(dev)
        total += loss_fn(model(xb), yb).item() * len(xb)
    return total / max(1, len(X))


@torch.no_grad()
def predict(model, X, batch=4096):
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for start in range(0, len(X), batch):
        out.append(model(_tensor(X[start : start + batch], dev)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def save(model, path, model_name, window, num_features, params):
    torch.save(
        {
            "model": model_name,
            "window": window,
            "num_features": num_features,
            "params": params,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        path,
    )


def load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = torch_models.build(checkpoint["model"], checkpoint["window"], checkpoint["num_features"], checkpoint["params"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device()).eval()
