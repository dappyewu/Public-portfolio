"""Build config/portfolio.csv from config/trade_templates.yaml.

The templates say things like "sell 250 MW, M-2 to M+9, traded 130 business days ago,
0.4% below market". Here we turn that into real dates and a real traded price taken from
the forward curve on the trade date, so the book is internally consistent with the data.
"""
import pandas as pd

from riskengine.market.curves import add_months
from riskengine.portfolio.trades import TRADE_COLUMNS, monthly_quantity


def resolve_period(code, as_of):
    """Turn a relative period code into (first month, last month) as Periods."""
    m0 = pd.Timestamp(as_of).to_period("M")
    y1 = m0.year + 1

    def month(token):
        token = token.strip()
        assert token.startswith("M"), token
        return m0 + int(token[1:] or 0)

    if code == "CAL+1":
        return pd.Period(f"{y1}-01", "M"), pd.Period(f"{y1}-12", "M")
    if code == "SUM+1":
        return pd.Period(f"{y1}-04", "M"), pd.Period(f"{y1}-09", "M")
    if code == "DEC+1":
        p = pd.Period(f"{y1}-12", "M")
        return p, p
    if ":" in code:
        a, b = code.split(":")
        return month(a), month(b)
    p = month(code)
    return p, p


def market_strip_price(curves, commodity, trade_date, first, last, volume, volume_unit):
    """Volume-weighted average forward price for the strip, as a trader would quote it."""
    months = pd.period_range(first, last, freq="M")
    deliveries = months.to_timestamp()
    prices = curves.forward(commodity, trade_date, deliveries)
    weights = [monthly_quantity(volume, volume_unit, m) for m in months]
    return float(sum(p * w for p, w in zip(prices, weights)) / sum(weights))


def build_portfolio(templates, curves, as_of):
    as_of = pd.Timestamp(as_of)
    dates = curves.dates
    rows = []
    for tpl in templates["trades"]:
        pos = dates.get_loc(as_of) - int(tpl["trade_days_ago"])
        trade_date = dates[pos]
        first, last = resolve_period(tpl["period"], as_of)
        if add_months([trade_date], 0)[0] >= first.to_timestamp():
            raise ValueError(f"{tpl['id']}: delivery starts before the trade date")

        price_type = tpl.get("price_type", "Fixed")
        price = None
        if price_type == "Fixed":
            mkt = market_strip_price(curves, tpl["commodity"], trade_date, first, last,
                                     tpl["volume"], tpl["volume_unit"])
            price = round(mkt * (1 + tpl["price_offset"] / 100), 2)

        rows.append({
            "trade_id": tpl["id"],
            "trade_date": trade_date.date(),
            "book": tpl["book"],
            "strategy": tpl["strategy"],
            "counterparty": tpl["counterparty"],
            "commodity": tpl["commodity"],
            "settlement": tpl["settlement"],
            "instrument": tpl["instrument"],
            "direction": tpl["direction"],
            "start_month": str(first),
            "end_month": str(last),
            "volume": tpl["volume"],
            "volume_unit": tpl["volume_unit"],
            "price_type": price_type,
            "price": price,
            "index_commodity": tpl.get("index_commodity"),
            "index_slope": tpl.get("index_slope"),
            "index_spread": tpl.get("index_spread"),
        })
    return pd.DataFrame(rows, columns=TRADE_COLUMNS)
