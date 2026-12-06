"""Turn the raw downloaded files into one clean table of daily prices.

Output of load_market_data(): a DataFrame indexed by business day with one column per
risk factor (TTF, HH, PWR_DE, PWR_FR, EUA, EURUSD). Every value is a positive price in
the commodity's own unit and currency, with no gaps.
"""
import numpy as np
import pandas as pd

from riskengine.config import path_from_root

SERIES = ["TTF", "HH", "PWR_DE", "PWR_FR", "EUA", "EURUSD"]


def raw_path(settings, code):
    return path_from_root(settings["data"]["raw_dir"]) / f"{code}.csv"


def save_raw(series, settings, code):
    path = raw_path(settings, code)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = series.rename("Price").to_frame()
    out.index.name = "Date"
    out.to_csv(path, float_format="%.4f")
    return path


def read_raw(settings, code):
    path = raw_path(settings, code)
    if not path.exists():
        raise FileNotFoundError(
            f"No raw data for {code} at {path}. Run `python scripts/download_data.py` first "
            f"(or `--synthetic` to generate offline test data)."
        )
    df = pd.read_csv(path, parse_dates=["Date"])
    return df.set_index("Date")["Price"].sort_index().astype(float)


def power_prompt_proxy(daily_baseload, window_days):
    """Approximate a month-ahead power price from daily day-ahead prices.

    A single day-ahead price swings with the weather (a windy Sunday can clear negative),
    which is far noisier than a month-ahead future. The forward is roughly the market's
    expectation of the next month's average spot price, so a trailing average of recent
    daily prices is a reasonable, transparent proxy. It lags the true forward, which is a
    known limitation documented in the methodology.
    """
    # Calendar days, so weekends count towards the average just as they do in delivery.
    smoothed = daily_baseload.asfreq("D").rolling(window_days, min_periods=int(window_days * 0.7)).mean()
    # A trailing average can in theory go negative; we need positive prices for log returns.
    return smoothed.clip(lower=1.0)


def load_market_data(settings, codes=SERIES):
    start = pd.Timestamp(settings["data"]["start_date"])
    limit = settings["data"]["max_ffill_days"]

    columns = {}
    for code in codes:
        s = read_raw(settings, code)
        cfg = settings["commodities"].get(code, {})
        if "prompt_smoothing_days" in cfg:
            s = power_prompt_proxy(s, cfg["prompt_smoothing_days"])
        columns[code] = s

    raw = pd.DataFrame(columns)
    end = raw.dropna(how="all").index.max()
    bdays = pd.bdate_range(start, end)
    # Reindex onto a weekday calendar. ffill only fills short holiday gaps.
    market = raw.reindex(raw.index.union(bdays)).sort_index().ffill(limit=limit).reindex(bdays)
    market = market.dropna()

    if (market <= 0).any().any():
        bad = market.columns[(market <= 0).any()].tolist()
        raise ValueError(f"Non-positive prices found in {bad}; check the raw files")
    market.index.name = "date"
    return market


def data_quality_summary(market):
    """One row per series - the kind of table a data owner would sign off each morning."""
    rets = np.log(market).diff()
    rows = []
    for col in market.columns:
        r = rets[col].dropna()
        stale = (market[col].diff() == 0).astype(int)
        # longest run of unchanged prices - a classic sign of a dead feed
        longest_stale = stale.groupby((stale == 0).cumsum()).sum().max()
        rows.append({
            "series": col,
            "first_date": market.index[0].date(),
            "last_date": market.index[-1].date(),
            "observations": int(market[col].count()),
            "last_price": round(float(market[col].iloc[-1]), 4),
            "daily_vol_pct": round(float(r.std() * 100), 2),
            "largest_move_pct": round(float(r.abs().max() * 100), 1),
            "largest_move_date": r.abs().idxmax().date(),
            "longest_stale_run": int(longest_stale),
        })
    return pd.DataFrame(rows)
