"""Windows of scale-free features -> % return over the horizon, pooled across tickers."""

from dataclasses import dataclass, field

import numpy as np
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES, build_features, session_ids

VAL_SPLIT = 0.15


@dataclass
class LabDataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    scaler: StandardScaler
    target_scale: float  # model outputs are in units of this many % (the training std)
    window: int
    horizon_bars: int
    feature_names: list = field(default_factory=lambda: list(FEATURE_NAMES))
    summary: dict = field(default_factory=dict)

    @property
    def num_features(self):
        return len(self.feature_names)


def horizon_bars(horizon_minutes, bar_minutes):
    if horizon_minutes % bar_minutes:
        raise ValueError(f"A {horizon_minutes}-minute horizon is not a whole number of {bar_minutes}-minute bars")
    return horizon_minutes // bar_minutes


def forward_returns(bars, steps):
    """% return from each bar's close to the close ``steps`` bars later, NaN if that crosses a session."""
    close = bars["Close"].to_numpy(dtype=float)
    sessions = session_ids(bars.index)
    out = np.full(len(close), np.nan)
    if len(close) > steps:
        future = close[steps:]
        same_session = sessions[steps:] == sessions[:-steps]
        out[:-steps] = np.where(same_session, (future / close[:-steps] - 1) * 100, np.nan)
    return out


def window_indices(n_rows, window, targets, first=0):
    """End positions t (inclusive) whose window [t-window+1, t] fits and whose target is known."""
    ends = np.arange(max(window - 1, first), n_rows)
    return ends[np.isfinite(targets[ends])]


def stack_windows(features, ends, window):
    view = np.lib.stride_tricks.sliding_window_view(features, (window, features.shape[1]))[:, 0]
    return view[ends - window + 1].astype(np.float32)


def build_lab_dataset(bars_by_ticker, window, horizon, val_split=VAL_SPLIT):
    """Pool every ticker's windows; split each ticker chronologically into train / validation.

    A gap of ``horizon`` bars between a ticker's train and validation samples
    keeps validation targets from overlapping the training ones. The feature
    scaler is fitted on training windows only.
    """
    X_tr, y_tr, X_va, y_va = [], [], [], []
    per_ticker = {}
    for ticker, bars in bars_by_ticker.items():
        if len(bars) < window + horizon + 10:
            per_ticker[ticker] = {"bars": int(len(bars)), "train": 0, "val": 0, "skipped": "too little data"}
            continue
        features = build_features(bars).to_numpy()
        targets = forward_returns(bars, horizon)
        ends = window_indices(len(bars), window, targets)
        if len(ends) < 10:
            per_ticker[ticker] = {"bars": int(len(bars)), "train": 0, "val": 0, "skipped": "too few windows"}
            continue
        split = int(len(ends) * (1 - val_split))
        train_ends = ends[:split]
        val_ends = ends[split:]
        if len(train_ends):
            val_ends = val_ends[val_ends > train_ends[-1] + horizon]
        X_tr.append(stack_windows(features, train_ends, window))
        y_tr.append(targets[train_ends])
        if len(val_ends):
            X_va.append(stack_windows(features, val_ends, window))
            y_va.append(targets[val_ends])
        per_ticker[ticker] = {
            "bars": int(len(bars)),
            "train": int(len(train_ends)),
            "val": int(len(val_ends)),
            "first": bars.index[0].isoformat(),
            "last": bars.index[-1].isoformat(),
        }

    if not X_tr:
        raise ValueError("Not enough data to build any training windows; update the data cache or pick more tickers")

    X_train = np.concatenate(X_tr)
    y_train = np.concatenate(y_tr).astype(np.float32)
    X_val = np.concatenate(X_va) if X_va else X_train[-1:]
    y_val = np.concatenate(y_va).astype(np.float32) if y_va else y_train[-1:]

    num_features = X_train.shape[-1]
    scaler = StandardScaler().fit(X_train.reshape(-1, num_features))
    target_scale = float(np.std(y_train)) or 1.0

    def scale(X):
        return scaler.transform(X.reshape(-1, num_features)).reshape(X.shape).astype(np.float32)

    return LabDataset(
        X_train=scale(X_train),
        y_train=(y_train / target_scale).astype(np.float32),
        X_val=scale(X_val),
        y_val=(y_val / target_scale).astype(np.float32),
        scaler=scaler,
        target_scale=target_scale,
        window=window,
        horizon_bars=horizon,
        summary={
            "tickers": per_ticker,
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "target_std_pct": target_scale,
            "train_up_share": float(np.mean(y_train > 0)),
        },
    )


def scale_window(features_window, scaler):
    """(window, features) -> (1, window, features) scaled like the training data."""
    shape = features_window.shape
    return scaler.transform(features_window.reshape(-1, shape[-1])).reshape(1, *shape).astype(np.float32)
