"""Synthetic market data for offline testing.

This is only for running the tests and trying the engine without internet access.
The real analysis always uses the downloaded data. The generator is deliberately simple:
correlated log-normal paths with mild mean reversion and a volatility regime switch so that VaR models have
something to react to.
"""
import numpy as np
import pandas as pd

# Rough starting levels and daily vols. Not meant to match any real period.
SPEC = {
    "TTF":    {"start": 60.0,  "vol": 0.035},
    "HH":     {"start": 4.0,   "vol": 0.035},
    "PWR_DE": {"start": 140.0, "vol": 0.040},
    "PWR_FR": {"start": 150.0, "vol": 0.045},
    "EUA":    {"start": 65.0,  "vol": 0.025},
    "EURUSD": {"start": 1.10,  "vol": 0.005},
}

CORR = np.array([
    # TTF   HH    DE    FR    EUA   FX
    [1.00, 0.20, 0.80, 0.70, 0.35, 0.05],
    [0.20, 1.00, 0.15, 0.12, 0.05, 0.00],
    [0.80, 0.15, 1.00, 0.85, 0.45, 0.05],
    [0.70, 0.12, 0.85, 1.00, 0.40, 0.05],
    [0.35, 0.05, 0.45, 0.40, 1.00, 0.10],
    [0.05, 0.00, 0.05, 0.05, 0.10, 1.00],
])


def generate(start="2021-10-18", end="2026-12-01", seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    names = list(SPEC)
    vols = np.array([SPEC[k]["vol"] for k in names])

    chol = np.linalg.cholesky(CORR)
    shocks = rng.standard_normal((n, len(names))) @ chol.T
    # Stressed regime for a stretch in the middle of the sample (a crude "2022").
    regime = np.ones(n)
    regime[int(n * 0.15):int(n * 0.35)] = 2.2
    rets = shocks * vols * regime[:, None]
    rets[0] = 0.0

    # Mild mean reversion in log price so the paths stay in a believable range.
    levels = np.log([SPEC[k]["start"] for k in names])
    log_p = np.empty((n, len(names)))
    log_p[0] = levels
    for t in range(1, n):
        log_p[t] = log_p[t - 1] + rets[t] - 0.01 * (log_p[t - 1] - levels)
    return pd.DataFrame(np.exp(log_p), index=dates, columns=names)
