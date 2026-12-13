"""DEV lab: offline training, Bayesian tuning, backtesting and live-testing on intraday bars.

Unlike ``stockvision.trainer`` (daily bars, absolute price, one ticker), the lab
predicts the **% return over a horizon** from **scale-free** features, so one
model can be trained on a whole sector and applied to any stock in it.

Everything heavy runs through ``python -m stockvision.lab.runner``, which the
desktop app drives as a subprocess.
"""
