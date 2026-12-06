"""VaR backtesting.

We use *hypothetical* P&L: today's book is held fixed and revalued with each past day's
market move. Comparing that with the VaR the model would have produced the day before tells
us whether the model's loss estimate was right, without the noise of trading activity.

Tests
  Kupiec POF      Are there as many exceptions as the confidence level implies?
                  LR = -2 ln[ (1-p)^(n-x) p^x ] + 2 ln[ (1-x/n)^(n-x) (x/n)^x ]  ~ chi2(1)
  Christoffersen  Do exceptions cluster? (exception today makes one tomorrow more likely)
  Basel traffic   Green / amber / red zone from the binomial distribution of exceptions.
"""
import numpy as np
import pandas as pd
from scipy.stats import binom, chi2, norm


def rolling_var(pnl, window, alpha, method="historical", lam=0.94):
    """VaR for day t using only P&L up to day t-1."""
    values = pnl.values
    out = np.full(len(values), np.nan)
    z = norm.ppf(alpha)
    for t in range(window, len(values)):
        hist = values[t - window:t]
        if method == "historical":
            out[t] = np.quantile(-hist, alpha)
        else:
            # Delta-normal with a fixed book: portfolio variance is just the EWMA of P&L^2.
            w = (1 - lam) * lam ** np.arange(window)[::-1]
            out[t] = z * np.sqrt(np.sum(w / w.sum() * hist ** 2))
    return pd.Series(out, index=pnl.index)


def kupiec_pof(n, x, p):
    if x == 0:
        lr = -2 * n * np.log(1 - p)
    elif x == n:
        lr = -2 * n * np.log(p)
    else:
        phat = x / n
        lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p)
                   - (n - x) * np.log(1 - phat) - x * np.log(phat))
    return float(lr), float(1 - chi2.cdf(lr, 1))


def christoffersen_independence(exceptions):
    e = np.asarray(exceptions, dtype=int)
    prev, curr = e[:-1], e[1:]
    n00 = np.sum((prev == 0) & (curr == 0))
    n01 = np.sum((prev == 0) & (curr == 1))
    n10 = np.sum((prev == 1) & (curr == 0))
    n11 = np.sum((prev == 1) & (curr == 1))
    if n01 + n11 == 0:  # no exceptions after the first day - nothing to test
        return 0.0, 1.0

    def ll(p, a, b):  # log-likelihood of a non-events and b events with probability p
        return (a * np.log(1 - p) if a else 0.0) + (b * np.log(p) if b else 0.0)

    pi0 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi1 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    lr = -2 * (ll(pi, n00 + n10, n01 + n11) - ll(pi0, n00, n01) - ll(pi1, n10, n11))
    return float(lr), float(1 - chi2.cdf(lr, 1))


def traffic_light(n, x, alpha=0.99):
    """Basel zones: green while the cumulative binomial probability is below 95%,
    amber below 99.99%, red above. For 250 days at 99% this gives 0-4 / 5-9 / 10+."""
    cum = binom.cdf(x, n, 1 - alpha)
    if cum < 0.95:
        return "Green"
    if cum < 0.9999:
        return "Amber"
    return "Red"


def backtest(pnl, window, alpha, n_days, method="historical", lam=0.94):
    var = rolling_var(pnl, window, alpha, method, lam)
    frame = pd.DataFrame({"pnl": pnl, "var": var}).dropna().iloc[-n_days:]
    frame["exception"] = frame["pnl"] < -frame["var"]
    n, x = len(frame), int(frame["exception"].sum())
    lr_pof, p_pof = kupiec_pof(n, x, 1 - alpha)
    lr_ind, p_ind = christoffersen_independence(frame["exception"])
    stats = {
        "method": method, "confidence": alpha, "days": n, "exceptions": x,
        "expected": round(n * (1 - alpha), 1),
        "kupiec_lr": round(lr_pof, 3), "kupiec_p": round(p_pof, 3),
        "christoffersen_lr": round(lr_ind, 3), "christoffersen_p": round(p_ind, 3),
        "traffic_light": traffic_light(n, x, alpha),
    }
    return frame, stats
