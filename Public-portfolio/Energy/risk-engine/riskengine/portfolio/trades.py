"""Trades and trade legs.

A *trade* is what a trader books: e.g. "sell 250 MW German baseload, Jan-Dec, at 95 EUR/MWh".
A *leg* is one delivery month of that trade. Valuation and risk work on legs because every
month sits at a different point on the forward curve.

Every leg is valued with one formula:

    value = sign x DF x ( qty x F_own  -  paid_qty x (slope x F_index + spread) )

    fixed-price trade : slope = 0, spread = traded price      -> sign x DF x qty x (F - K)
    index-priced trade: e.g. LNG bought at 1.15 x HH + 6.00   -> long TTF, short 1.15 x HH

Amounts in USD are converted to EUR at the EURUSD rate. sign = +1 for Buy, -1 for Sell.
"""
import numpy as np
import pandas as pd

from riskengine.config import CONFIG_DIR

TRADE_COLUMNS = [
    "trade_id", "trade_date", "book", "strategy", "counterparty", "commodity", "settlement",
    "instrument", "direction", "start_month", "end_month", "volume", "volume_unit",
    "price_type", "price", "index_commodity", "index_slope", "index_spread",
]

# Which volume units are allowed for each commodity's native unit, and how to scale them.
UNIT_RULES = {
    "MW":     ("MWh",   "hours"),   # baseload MW x hours in the month
    "MWh/d":  ("MWh",   "days"),
    "MMBtu/d": ("MMBtu", "days"),
    "MWh":    ("MWh",   "flat"),    # total volume delivered in the month
    "t":      ("t",     "flat"),
}


def load_trades(path=None):
    path = path or CONFIG_DIR / "portfolio.csv"
    trades = pd.read_csv(path, parse_dates=["trade_date"])
    missing = set(TRADE_COLUMNS) - set(trades.columns)
    if missing:
        raise ValueError(f"portfolio file is missing columns: {sorted(missing)}")
    return trades


def unit_conversion(from_unit, to_unit, settings):
    if from_unit == to_unit:
        return 1.0
    if (from_unit, to_unit) == ("MWh", "MMBtu"):
        return settings["conversions"]["MWh_to_MMBtu"]
    if (from_unit, to_unit) == ("MMBtu", "MWh"):
        return 1.0 / settings["conversions"]["MWh_to_MMBtu"]
    raise ValueError(f"No conversion from {from_unit} to {to_unit}")


def monthly_quantity(volume, volume_unit, period):
    unit, rule = UNIT_RULES[volume_unit]
    if rule == "hours":
        return volume * period.days_in_month * 24  # ignores the DST short/long days
    if rule == "days":
        return volume * period.days_in_month
    return volume


def expand_legs(trades, settings):
    commodities = settings["commodities"]
    rows = []
    for t in trades.itertuples(index=False):
        own = commodities[t.commodity]
        native_unit, _ = UNIT_RULES[t.volume_unit]
        if native_unit != own["volume_unit"]:
            raise ValueError(f"{t.trade_id}: {t.volume_unit} does not fit {t.commodity} ({own['volume_unit']})")
        sign = 1.0 if t.direction == "Buy" else -1.0

        is_index = t.price_type == "Index"
        if is_index:
            idx = commodities[t.index_commodity]
            paid_ratio = unit_conversion(own["volume_unit"], idx["volume_unit"], settings)
            paid_ccy, slope, spread = idx["currency"], float(t.index_slope), float(t.index_spread)
        else:
            paid_ratio, paid_ccy, slope, spread = 1.0, own["currency"], 0.0, float(t.price)

        for n, period in enumerate(pd.period_range(t.start_month, t.end_month, freq="M"), start=1):
            qty = monthly_quantity(float(t.volume), t.volume_unit, period)
            rows.append({
                "leg_id": f"{t.trade_id}-{n:02d}",
                "trade_id": t.trade_id,
                "trade_date": t.trade_date,
                "book": t.book,
                "strategy": t.strategy,
                "commodity": t.commodity,
                "settlement": t.settlement,
                "instrument": t.instrument,
                "sign": sign,
                "delivery": period.to_timestamp(),
                "qty": qty,
                "own_ccy": own["currency"],
                "index_commodity": t.index_commodity if is_index else None,
                "paid_qty": qty * paid_ratio,
                "paid_ccy": paid_ccy,
                "slope": slope,
                "spread": spread,
            })
    return pd.DataFrame(rows)


def leg_value(sign, df, qty, f_own, own_usd, paid_qty, slope, f_idx, spread, paid_usd, fx):
    """The one valuation formula. Works on scalars or on (scenario x leg) arrays."""
    own = qty * f_own / np.where(own_usd, fx, 1.0)
    paid = paid_qty * (slope * f_idx + spread) / np.where(paid_usd, fx, 1.0)
    return sign * df * (own - paid)
