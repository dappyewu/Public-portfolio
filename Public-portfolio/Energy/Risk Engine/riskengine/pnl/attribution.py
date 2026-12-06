"""Daily P&L and P&L attribution ("P&L explain").

Total daily P&L = change in (open MtM + realised P&L) between two business days.

We split it with a revaluation approach, one leg at a time:

    new trades     value at the close of the trades booked today (day-one P&L)
    time / carry   yesterday's market, today's date: roll down the curve + discount unwind
    <factor>       move ONE risk factor (TTF, HH, PWR_DE, PWR_FR, EUA, EURUSD) from yesterday's
                   to today's level, everything else held at yesterday's
    cross / unexplained
                   whatever is left. With linear trades this is small (mostly price x FX
                   interaction on USD legs). A large unexplained number is a control red flag:
                   either a trade was amended or the risk model is missing something.

Legs that start delivering today move from MtM to realised P&L at the same value, so they
contribute nothing to the day's P&L.
"""
import pandas as pd


def explain_day(valuer, date, prev):
    curves = valuer.curves
    date, prev = pd.Timestamp(date), pd.Timestamp(prev)
    factors = curves.commodities + [curves.fx_pair]
    base, new = curves.state(prev), curves.state(date)

    existing = valuer.open_legs(prev)
    still_open = existing[existing["delivery"] > pd.Timestamp(date.year, date.month, 1)]

    out = still_open[["leg_id", "trade_id", "book", "commodity"]].copy()
    v0 = valuer.value(still_open, prev, base)
    v_time = valuer.value(still_open, date, base)
    v1 = valuer.value(still_open, date, new)

    out["time"] = v_time - v0
    explained = out["time"].values.copy()
    for f in factors:
        bumped = dict(base)
        bumped[f] = new[f]
        out[f] = valuer.value(still_open, date, bumped) - v_time
        explained += out[f].values
    out["new_trades"] = 0.0
    out["cross"] = (v1 - v0) - explained

    traded_today = valuer.legs[(valuer.legs["trade_date"] > prev) & (valuer.legs["trade_date"] <= date)]
    traded_today = traded_today[traded_today["delivery"] > pd.Timestamp(date.year, date.month, 1)]
    if len(traded_today):
        fresh = traded_today[["leg_id", "trade_id", "book", "commodity"]].copy()
        for col in ["time", *factors, "cross"]:
            fresh[col] = 0.0
        fresh["new_trades"] = valuer.value(traded_today, date, new)
        out = pd.concat([out, fresh], ignore_index=True)

    out["total"] = out[["time", *factors, "new_trades", "cross"]].sum(axis=1)
    out.insert(0, "date", date)
    return out


def pnl_history(valuer, dates):
    """MtM, realised and total P&L by book for each date, plus the explain by factor.

    Returns (summary, explain):
      summary  date x book with mtm, realised, value (= mtm + realised) and daily pnl
      explain  date x component, summed over the whole book
    """
    dates = pd.DatetimeIndex(dates)
    books = sorted(valuer.legs["book"].unique())
    book_of_trade = valuer.legs.drop_duplicates("trade_id").set_index("trade_id")["book"]
    rows = []
    for d in dates:
        mtm = valuer.mtm(d).groupby("book")["mtm"].sum()
        realised = valuer.realised(d)
        realised_by_book = realised.groupby(book_of_trade.reindex(realised.index)).sum()
        for b in books:
            rows.append({"date": d, "book": b,
                         "mtm": float(mtm.get(b, 0.0)),
                         "realised": float(realised_by_book.get(b, 0.0))})
    summary = pd.DataFrame(rows)
    summary["value"] = summary["mtm"] + summary["realised"]
    summary["pnl"] = summary.groupby("book")["value"].diff()

    explains = []
    for prev, d in zip(dates[:-1], dates[1:]):
        explains.append(explain_day(valuer, d, prev))
    explain = pd.concat(explains, ignore_index=True) if explains else pd.DataFrame()
    return summary, explain


def explain_check(summary, explain, tolerance=1.0):
    """Control check: the explain must add up to the P&L from the MtM history."""
    # min_count=1 keeps the first date as NaN (there is no prior day to compare against)
    by_value = summary.groupby("date")["pnl"].sum(min_count=1).dropna()
    by_explain = explain.groupby("date")["total"].sum()
    diff = (by_value - by_explain.reindex(by_value.index)).abs()
    return pd.DataFrame({"pnl_from_mtm": by_value, "pnl_from_explain": by_explain, "difference": diff,
                         "ok": diff < tolerance})
