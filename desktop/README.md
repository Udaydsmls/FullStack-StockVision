# StockVision Desktop

A native Windows app (PySide6 + pyqtgraph) for StockVision.

- **Candlestick chart** of the selected stock. Choose the interval from 1 minute to 1 week. Scroll to zoom and drag to pan. The crosshair shows the O/H/L/C/V values for the bar under the cursor.
- **Watchlist** panel, docked on the side, with about 55 symbols grouped by market sector. The groups are the 11 GICS sectors, plus Indices & ETFs and Crypto. Each sector header shows how many symbols it holds and their average move today; click a header to collapse or expand it.
  - Prices refresh every 60 s and turn **green** or **red** depending on the last one-minute move. A card also flashes briefly when its price changes between refreshes.
  - Type a symbol and press Enter to add it. It's filed under its sector automatically, using Yahoo's classification for symbols the app doesn't already know.
  - Press Delete to remove a symbol. Right-click a card to reorder it, move it to another sector, or collapse/expand all sectors.
  - The list, its groups and which sectors are collapsed are saved between runs.
- **Indicators** menu: SMA 10/30, EMA 12/26 and Bollinger Bands draw over the price. Volume, RSI 14 and MACD each get their own pane. The calculations come from `stockvision.features`, the same code the models are trained on.
- **Model** drop-down: lists every architecture in the `stockvision` model registry. A ✓ marks models already trained for the current ticker. Prediction is not wired up yet.

- **DEV mode** (toolbar button or Ctrl+D) swaps the chart for a model lab:
  - **Train:**
    - Choose one stock or several sectors. "Find correlated sectors" suggests which sectors move together.
    - Pick a bar resolution (1m / 5m / 15m / 1H) and a prediction horizon (1–60 min).
    - Pick any of the 11 models, including three attention models (Transformer, attention-LSTM, PatchTST).
    - Set hyperparameters by hand, or run **Find best settings**, a resumable Bayesian search.
    - The last 10 days are never used for training.
  - **Jobs:** training, searches, backtests and data updates queue up and run in the background, even while
    you're back on the chart. Each shows progress, a live loss curve or a trials table, and a log.
  - **Models:** the library of trained runs, with their validation hit rate against the "always guess the
    majority direction" baseline.
  - **Backtest:** replays the last week of 1-minute bars. It shows the hit rate and the confident-call hit
    rate, IC, error, and the cumulative result of following every call, plus ▲/▼ markers on the candles
    coloured by whether each call was right.
  - **Live:** follows a model's calls on live 1-minute bars and scores each one when its horizon has passed.
    yfinance's free data can lag by up to ~15 minutes.
  - **Data:** what the local bar cache holds. "Update cache" collects more history.

  While DEV mode is on, the watchlist is hidden so the lab gets the full width. Neural models train on an
  NVIDIA GPU when CUDA-enabled PyTorch is installed; the Train page shows which device will be used.
  The ML work runs in a separate Python process (`python -m stockvision.lab.runner`), so the UI never freezes.
  See [ingest_train/README.md](../ingest_train/README.md#dev-lab-stockvisionlab) for the details.

Data comes from yfinance and may be delayed. All network calls run on background threads.

## Install

The app imports the `stockvision` package from `../ingest_train`, so install both into the same environment:

```bash
cd ingest_train
python -m venv .venv
.venv\Scripts\activate
pip install -e .
pip install -e ../desktop[dev]
```

## Run

```bash
python -m stockvision_desktop
```

Running `stockvision-desktop` launches the same app without a console window.

## Test

```bash
python -m pytest ../desktop/tests
```

Preferences (watchlist, interval, indicators, window layout) are stored in the registry under
`HKCU\Software\StockVision\StockVision Desktop`.
