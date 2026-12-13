"""Persisted user preferences (watchlist, interval, indicators, window layout)."""

import json

from PySide6.QtCore import QSettings

from .sectors import DEFAULT_GROUPS

ORGANIZATION = "StockVision"
APPLICATION = "StockVision Desktop"

WATCHLIST_KEY = "watchlist/groups"
COLLAPSED_KEY = "watchlist/collapsed"
INDICATORS_KEY = "chart/indicators"
INTERVAL_KEY = "chart/interval"
TICKER_KEY = "chart/ticker"
MODEL_KEY = "chart/model"
GEOMETRY_KEY = "window/geometry"
STATE_KEY = "window/state"


def app_settings():
    return QSettings(ORGANIZATION, APPLICATION)


def read_list(settings, key, default):
    """Lists are stored comma-joined: QSettings returns a bare str for one-item lists."""
    raw = settings.value(key, None)
    if raw is None:
        return list(default)
    items = raw if isinstance(raw, (list, tuple)) else str(raw).split(",")
    return [item.strip() for item in items if item and item.strip()]


def write_list(settings, key, values):
    settings.setValue(key, ",".join(values))


def default_watchlist():
    return [(name, list(tickers)) for name, tickers in DEFAULT_GROUPS]


def load_watchlist(settings):
    """``[(group, [tickers])]`` in display order; the defaults on first run."""
    raw = settings.value(WATCHLIST_KEY, None)
    if raw:
        try:
            return [(str(name), [str(t).upper() for t in tickers]) for name, tickers in json.loads(str(raw))]
        except (TypeError, ValueError):
            pass  # unreadable: fall back to the defaults below
    return default_watchlist()


def save_watchlist(settings, groups):
    settings.setValue(WATCHLIST_KEY, json.dumps([[name, list(tickers)] for name, tickers in groups]))
