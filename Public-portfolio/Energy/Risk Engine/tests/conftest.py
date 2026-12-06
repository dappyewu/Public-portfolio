"""Shared fixtures. Tests run on synthetic data so they never need the internet."""
import pandas as pd
import pytest

from riskengine.config import load_settings, load_yaml
from riskengine.data import synthetic
from riskengine.data.loader import power_prompt_proxy
from riskengine.market.curves import ForwardCurves
from riskengine.portfolio.generator import build_portfolio
from riskengine.portfolio.trades import expand_legs
from riskengine.portfolio.valuation import Valuer


@pytest.fixture(scope="session")
def settings():
    return load_settings()


@pytest.fixture(scope="session")
def market(settings):
    raw = synthetic.generate(start="2021-10-18", end="2026-12-01")
    for c in ["PWR_DE", "PWR_FR"]:
        raw[c] = power_prompt_proxy(raw[c], settings["commodities"][c]["prompt_smoothing_days"]).reindex(raw.index)
    return raw.dropna()


@pytest.fixture(scope="session")
def curves(market, settings):
    return ForwardCurves(market, settings)


@pytest.fixture(scope="session")
def as_of(curves):
    return curves.dates[-1]


@pytest.fixture(scope="session")
def trades(curves, as_of):
    book = build_portfolio(load_yaml("trade_templates.yaml"), curves, as_of)
    book["trade_date"] = pd.to_datetime(book["trade_date"])
    return book


@pytest.fixture(scope="session")
def valuer(trades, curves, settings):
    return Valuer(expand_legs(trades, settings), curves, settings)
