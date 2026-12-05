"""Downloaders for the public market data the engine runs on.

Every function returns a pandas Series of daily prices indexed by date (no timezone).
Nothing here does any cleaning beyond that - see loader.py for alignment and checks.

Sources
-------
TTF     Yahoo Finance  TTF=F     ICE Endex Dutch TTF front-month future, EUR/MWh
HH      Yahoo Finance  NG=F      NYMEX Henry Hub front-month future, USD/MMBtu
EUA     Yahoo Finance  CO2.L     SparkChange Physical Carbon EUA ETC, EUR (tracks the EUA price)
EURUSD  Yahoo Finance  EURUSD=X  USD per EUR
PWR_DE  Energy-Charts  DE-LU     day-ahead auction prices (Bundesnetzagentur / SMARD, CC BY 4.0)
PWR_FR  Energy-Charts  FR        day-ahead auction prices

Fallbacks if Yahoo is unavailable (both from the datahub.io mirrors on GitHub):
HH      EIA Henry Hub spot price
EURUSD  Federal Reserve H.10 noon buying rates
"""
import datetime as dt

import pandas as pd
import time
import requests

YAHOO_TICKERS = {
    "TTF": "TTF=F",
    "HH": "NG=F",
    "EUA": "CO2.L",
    "EURUSD": "EURUSD=X",
}

ENERGY_CHARTS_ZONES = {
    "PWR_DE": "DE-LU",
    "PWR_FR": "FR",
}

DATAHUB_HH = "https://raw.githubusercontent.com/datasets/natural-gas/main/data/daily.csv"
DATAHUB_FX = "https://raw.githubusercontent.com/datasets/exchange-rates/main/data/daily.csv"


def from_yahoo(ticker, start):
    import yfinance as yf  # imported here so the rest of the engine runs without it

    df = yf.download(ticker, start=start, progress=False, auto_adjust=False)
    if df.empty:
        raise ValueError(f"Yahoo returned no data for {ticker}")
    close = df["Close"]
    # Recent yfinance versions return a column per ticker even for a single ticker.
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    return close.dropna().astype(float)


def from_energy_charts(bidding_zone, start, end=None):
    """Daily baseload price = plain average of every hourly (or 15-min) price in the day.

    The API is queried one calendar year at a time to keep each response small.
    """
    url = "https://api.energy-charts.info/price"
    end = end or dt.date.today()
    chunks = []
    chunk_start = pd.Timestamp(start).date()
    while chunk_start <= end:
        chunk_end = min(dt.date(chunk_start.year, 12, 31), end)
        params = {"bzn": bidding_zone, "start": chunk_start.isoformat(), "end": chunk_end.isoformat()}
        for attempt in range(5):
            resp = requests.get(url, params=params, timeout=60)
            if resp.status_code != 429:
                break
            time.sleep(15 * (attempt + 1))
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("unix_seconds"):
            idx = pd.to_datetime(payload["unix_seconds"], unit="s", utc=True)
            chunks.append(pd.Series(payload["price"], index=idx, dtype=float))
        chunk_start = chunk_end + dt.timedelta(days=1)
        time.sleep(3) 


    if not chunks:
        raise ValueError(f"Energy-Charts returned no data for {bidding_zone}")
    prices = pd.concat(chunks).dropna()
    prices = prices[~prices.index.duplicated()]
    # Delivery days are defined in CET, not UTC.
    local = prices.tz_convert("Europe/Berlin")
    daily = local.groupby(local.index.date).mean()
    daily.index = pd.to_datetime(daily.index)
    return daily


def henry_hub_eia_fallback():
    df = pd.read_csv(DATAHUB_HH, parse_dates=["Date"])
    return df.set_index("Date")["Price"].dropna().astype(float)


def eurusd_fed_fallback():
    df = pd.read_csv(DATAHUB_FX, parse_dates=["Date"])
    euro = df[df["Country"] == "Euro"].set_index("Date")["Exchange rate"].dropna()
    # The Fed series is EUR per USD here, so invert to get USD per EUR.
    return (1.0 / euro.astype(float)).rename("EURUSD")


def download(code, start):
    """Fetch one series by its engine code. Returns (series, source_description)."""
    if code in ENERGY_CHARTS_ZONES:
        zone = ENERGY_CHARTS_ZONES[code]
        return from_energy_charts(zone, start), f"Energy-Charts day-ahead {zone}"

    ticker = YAHOO_TICKERS[code]
    try:
        return from_yahoo(ticker, start), f"Yahoo Finance {ticker}"
    except Exception as exc:  # network issues, ticker changes, rate limits
        if code == "HH":
            print(f"  Yahoo failed for HH ({exc}); using EIA spot instead")
            return henry_hub_eia_fallback(), "EIA Henry Hub spot (datahub mirror)"
        if code == "EURUSD":
            print(f"  Yahoo failed for EURUSD ({exc}); using Fed H.10 instead")
            return eurusd_fed_fallback(), "Federal Reserve H.10 (datahub mirror)"
        raise
