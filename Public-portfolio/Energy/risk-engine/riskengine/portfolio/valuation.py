"""Mark-to-market of the trade book.

MtM is the profit we would lock in if we closed every open leg at today's forward prices,
discounted back to today. Legs whose delivery month has started are treated as settled:
their last MtM becomes *realised* P&L and they drop out of the open position.
"""
import numpy as np
import pandas as pd

from riskengine.market.curves import month_start, months_between, node_name
from riskengine.portfolio.trades import leg_value


class Valuer:
    def __init__(self, legs, curves, settings):
        self.legs = legs.reset_index(drop=True)
        self.curves = curves
        self.settings = settings
        self.fx_pair = settings["fx"]["pair"]
        self.rate = settings["discount_rate"]
        self._settlements = None

    # ------------------------------------------------------------------ which legs are live
    def open_legs(self, date):
        """Legs traded on or before `date` whose delivery month is still in the future."""
        date = pd.Timestamp(date)
        live = (self.legs["trade_date"] <= date) & (self.legs["delivery"] > month_start([date])[0])
        return self.legs[live]

    # ------------------------------------------------------------------ pricing pieces
    def discount_factor(self, legs, date):
        # Cash settles around the middle of the delivery month; a flat rate is plenty here.
        pay = legs["delivery"] + pd.Timedelta(days=14)
        years = np.maximum((pay - pd.Timestamp(date)).dt.days.values, 0) / 365.25
        return np.exp(-self.rate * years)

    def leg_prices(self, legs, date, state):
        f_own = np.zeros(len(legs))
        f_idx = np.zeros(len(legs))
        for c in legs["commodity"].unique():
            m = (legs["commodity"] == c).values
            f_own[m] = self.curves.forward(c, date, legs.loc[m, "delivery"], state=state)
        idx = legs["index_commodity"].notna().values
        for c in legs.loc[idx, "index_commodity"].unique():
            m = (legs["index_commodity"] == c).values
            f_idx[m] = self.curves.forward(c, date, legs.loc[m, "delivery"], state=state)
        return f_own, f_idx

    def value(self, legs, date, state=None):
        """Value of each leg in EUR. `state` lets the P&L explain swap in yesterday's market."""
        state = state or self.curves.state(date)
        f_own, f_idx = self.leg_prices(legs, date, state)
        return leg_value(
            sign=legs["sign"].values,
            df=self.discount_factor(legs, date),
            qty=legs["qty"].values,
            f_own=f_own,
            own_usd=(legs["own_ccy"] == "USD").values,
            paid_qty=legs["paid_qty"].values,
            slope=legs["slope"].values,
            f_idx=f_idx,
            spread=legs["spread"].values,
            paid_usd=(legs["paid_ccy"] == "USD").values,
            fx=state[self.fx_pair],
        )

    # ------------------------------------------------------------------ outputs
    def mtm(self, date):
        """One row per open leg with prices, discount factor, node and value."""
        date = pd.Timestamp(date)
        legs = self.open_legs(date).copy()
        state = self.curves.state(date)
        f_own, f_idx = self.leg_prices(legs, date, state)
        legs["fx"] = state[self.fx_pair]
        legs["df"] = self.discount_factor(legs, date)
        legs["f_own"] = f_own
        legs["f_idx"] = f_idx
        legs["k"] = months_between(month_start([date])[0], legs["delivery"]).values
        legs["node_own"] = [node_name(c, k) for c, k in zip(legs["commodity"], legs["k"])]
        legs["node_idx"] = [node_name(c, k) if isinstance(c, str) else None
                            for c, k in zip(legs["index_commodity"], legs["k"])]
        legs["mtm"] = self.value(legs, date, state)
        return legs

    def settlement_values(self):
        """Value of each leg on the last business day before its delivery month starts.

        That is the price the position effectively settles at, so it becomes realised P&L.
        """
        if self._settlements is not None:
            return self._settlements
        dates = self.curves.dates
        values = pd.Series(np.nan, index=self.legs.index)
        settle_dates = pd.Series(pd.NaT, index=self.legs.index)
        for delivery, group in self.legs.groupby("delivery"):
            before = dates[dates < delivery]
            if len(before) == 0:
                continue
            d = before[-1]
            # Only legs whose delivery has already started (relative to the latest data) have settled.
            if delivery <= month_start([dates[-1]])[0]:
                traded = group[group["trade_date"] <= d]
                values.loc[traded.index] = self.value(traded, d)
                settle_dates.loc[traded.index] = d
        self._settlements = pd.DataFrame({"settle_date": settle_dates, "settle_value": values})
        return self._settlements

    def realised(self, date):
        """Cumulative realised P&L per trade up to and including `date`."""
        st = self.settlement_values()
        done = st["settle_date"].notna() & (st["settle_date"] < pd.Timestamp(date))
        done &= self.legs["delivery"] <= month_start([pd.Timestamp(date)])[0]
        out = st.loc[done, "settle_value"].groupby(self.legs.loc[done, "trade_id"]).sum()
        return out
