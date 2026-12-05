"""Forward curve construction.

Free data only gives us the front-month price of each commodity, but trades deliver in
many different future months. We therefore build each day's forward curve from three parts:

    log F(t, D) = beta(m) * x_t  +  (1 - beta(m)) * A_t  +  s(D)  +  carry * (m - 1) / 12

    x_t    de-seasonalised log front-month price   (log S_t - s(front month))
    A_t    long-run anchor: rolling average of x_t over ~1 year
    s(D)   seasonal premium of the delivery month D (winter gas is dearer than summer gas)
    m      months from t to the start of delivery, counted so that the front month has m = 1
    beta   exp(-(m - 1) / kappa), equal to 1 for the front month and decaying with tenor

Reading it in plain English: the front month is exactly the observed price. Further out,
the curve is a blend of today's price and the long-run level, so a shock to the prompt only
partly passes through to the back of the curve. That reproduces the Samuelson effect seen in
real energy markets - front months are much more volatile than Cal+2.

Dates and tenors
----------------
"Node" k means the contract delivering k months after the current month, so k=1 is the
front month. Risk is measured on nodes 1..max_months; each trade leg is mapped to its node.
"""
import numpy as np
import pandas as pd

DAYS_PER_MONTH = 365.25 / 12


def month_start(dates):
    return pd.DatetimeIndex(dates).to_period("M").to_timestamp()


def add_months(dates, k):
    return (pd.DatetimeIndex(dates).to_period("M") + k).to_timestamp()


def months_between(start_month, end_month):
    """Whole calendar months from start to end (both month-start timestamps or dates)."""
    a = pd.DatetimeIndex(np.atleast_1d(start_month))
    b = pd.DatetimeIndex(np.atleast_1d(end_month))
    return (b.year - a.year) * 12 + (b.month - a.month)


def node_name(commodity, k):
    return f"{commodity}:{k:02d}"


class ForwardCurves:
    def __init__(self, market, settings):
        self.market = market
        self.settings = settings
        self.commodities = list(settings["commodities"])
        self.max_months = settings["curve"]["max_months"]
        self.fx_pair = settings["fx"]["pair"]

        window = settings["curve"]["anchor_window"]
        front = add_months(market.index, 1)
        x, anchor = {}, {}
        for c in self.commodities:
            x[c] = np.log(market[c]) - self.seasonal(c, front)
            anchor[c] = x[c].rolling(window, min_periods=40).mean()
        self.x = pd.DataFrame(x)
        self.anchor = pd.DataFrame(anchor)
        # Dates where the anchor is not yet defined cannot carry a full curve.
        self.dates = self.anchor.dropna().index

    # ------------------------------------------------------------------ building blocks
    def seasonal(self, commodity, delivery_months):
        table = np.asarray(self.settings["commodities"][commodity]["seasonality"], dtype=float)
        months = pd.DatetimeIndex(delivery_months).month.values
        return table[months - 1]

    def beta(self, commodity, m):
        kappa = self.settings["commodities"][commodity]["kappa"]
        m = np.asarray(m, dtype=float)
        if kappa is None:
            return np.ones_like(m)
        return np.exp(-np.maximum(m - 1.0, 0.0) / kappa)

    def state(self, date):
        """Everything needed to rebuild the curve on `date`: (x, A) per commodity plus FX."""
        date = pd.Timestamp(date)
        st = {c: (float(self.x.at[date, c]), float(self.anchor.at[date, c])) for c in self.commodities}
        st[self.fx_pair] = float(self.market.at[date, self.fx_pair])
        return st

    def log_forward(self, commodity, x, a, date, delivery):
        """log F for one or many deliveries. x, a and date may be scalars or arrays that
        line up with `delivery`."""
        delivery = pd.DatetimeIndex(np.atleast_1d(delivery))
        if np.ndim(date) == 0:
            date = pd.DatetimeIndex([pd.Timestamp(date)] * len(delivery))
        # Tenor is measured from the front-month contract, so the front month is always
        # exactly the observed price and every later month decays relative to it.
        front = add_months(date, 1)
        beyond = np.maximum((delivery - front).days.values / DAYS_PER_MONTH, 0.0)
        b = self.beta(commodity, beyond + 1.0)
        carry = self.settings["commodities"][commodity]["carry"]
        return (b * np.asarray(x) + (1.0 - b) * np.asarray(a)
                + self.seasonal(commodity, delivery)
                + carry * beyond / 12.0)

    def forward(self, commodity, date, delivery, state=None):
        st = state or self.state(date)
        x, a = st[commodity]
        return np.exp(self.log_forward(commodity, x, a, date, delivery))

    # ------------------------------------------------------------------ curve views
    def curve_table(self, date):
        """Forward prices on `date` for nodes 1..max_months, one column per commodity."""
        date = pd.Timestamp(date)
        deliveries = pd.DatetimeIndex([add_months([date], k)[0] for k in range(1, self.max_months + 1)])
        table = {c: self.forward(c, date, deliveries) for c in self.commodities}
        return pd.DataFrame(table, index=deliveries.to_period("M"))

    def node_returns(self):
        """Daily log return of every constant-tenor node (plus FX).

        For node k on day t we follow the *same* contract across the two days - the one
        delivering in month(t) + k - so returns never jump when the calendar month rolls.
        """
        dates = self.dates
        prev = dates[:-1]
        curr = dates[1:]
        cols = {}
        for c in self.commodities:
            x_now, a_now = self.x.loc[curr, c].values, self.anchor.loc[curr, c].values
            x_prev, a_prev = self.x.loc[prev, c].values, self.anchor.loc[prev, c].values
            for k in range(1, self.max_months + 1):
                delivery = add_months(curr, k)
                lf_now = self.log_forward(c, x_now, a_now, curr, delivery)
                lf_prev = self.log_forward(c, x_prev, a_prev, prev, delivery)
                cols[node_name(c, k)] = lf_now - lf_prev
        cols[self.fx_pair] = np.log(self.market.loc[curr, self.fx_pair].values / self.market.loc[prev, self.fx_pair].values)
        return pd.DataFrame(cols, index=curr)
