"""Daily market risk report (HTML).

The report is written for a Head of Market Risk: headline numbers first, a short written
commentary on what changed and why, then supporting detail. Tables are formatted here in
Python and dropped into a Jinja2 template so the HTML stays readable.
"""
import datetime as dt

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader

from riskengine.config import path_from_root
from riskengine.reporting import charts

TEMPLATES = path_from_root("riskengine/reporting/templates")


# ---------------------------------------------------------------------- formatting
def eur_m(x, signed=False, dp=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    sign = "-" if x < 0 else ("+" if signed and x > 0 else "")
    return f"{sign}€{abs(x) / 1e6:,.{dp}f}m"


def num(x, dp=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:,.{dp}f}"


def html_table(df, index=True, total=False):
    """`total=True` makes the last row bold, for tables that end in a Total line."""
    df = df.copy()
    df.index.name = None
    df.columns.name = None
    classes = "tbl total" if total else "tbl"
    return df.to_html(index=index, border=0, classes=classes, escape=False, na_rep="-")


# ---------------------------------------------------------------------- commentary
def commentary(run):
    h, t = run.headline, run.tables
    notes = []

    explain_today = t["explain"][t["explain"]["date"] == run.as_of]
    comps = explain_today.drop(columns=["date", "leg_id", "trade_id", "book", "commodity", "total"]).sum()
    top = comps.reindex(comps.abs().sort_values(ascending=False).index)
    drivers = ", ".join(f"{k} {eur_m(v, signed=True)}" for k, v in top.head(3).items() if abs(v) > 1)
    by_book = explain_today.groupby("book")["total"].sum()
    notes.append(
        f"Daily P&L of {eur_m(h['daily_pnl'], signed=True)}. Main drivers: {drivers}. "
        f"By book, the largest move was {by_book.abs().idxmax()} ({eur_m(by_book.loc[by_book.abs().idxmax()], signed=True)})."
    )

    unexplained = h["unexplained_pnl"]
    share = abs(unexplained) / max(abs(h["daily_pnl"]), 1.0)
    flag = "within tolerance" if abs(unexplained) < 100_000 or share < 0.05 else "ABOVE tolerance - investigate"
    notes.append(f"Unexplained (cross-effect) P&L is {eur_m(unexplained, signed=True, dp=3)}, "
                 f"{share:.1%} of the day's P&L, {flag}. New trades added {eur_m(h['new_trade_pnl'], signed=True, dp=3)} of day-one P&L.")

    vh = t["var_history"]
    if len(vh) >= 2:
        prev = vh["hist_var_99"].iloc[-2]
        chg = h["hist_var_99"] / prev - 1
        notes.append(f"1-day 99% historical VaR is {eur_m(h['hist_var_99'])} ({chg:+.1%} on the previous day); "
                     f"parametric (EWMA) VaR is {eur_m(h['param_var_99'])}. 97.5% ES is {eur_m(h['hist_es_975'])}.")

    by_class = t["var_by_class"].drop(["Diversification", "Total"])
    big = by_class["standalone_hist_var"].idxmax()
    div = -t["var_by_class"].loc["Diversification", "standalone_hist_var"]
    notes.append(f"{big} is the largest standalone risk class at {eur_m(by_class.loc[big, 'standalone_hist_var'])}. "
                 f"Diversification across classes reduces VaR by {eur_m(div)}.")

    es_book = t["es_contrib_book"]
    total_es = es_book.sum()
    if total_es > 0:
        lead = es_book.idxmax()
        notes.append(f"The {lead} book accounts for {es_book[lead] / total_es:.0%} of tail risk (ES contribution).")

    basis = t["basis_var"]
    notes.append("Basis VaR (99%): " + "; ".join(f"{k} {eur_m(v)}" for k, v in basis.items()) + ".")

    lim = t["limits"]
    hot = lim[lim["status"].isin(["BREACH", "WARNING"])]
    if hot.empty:
        notes.append("All limits are within their warning levels.")
    else:
        items = "; ".join(f"{r.limit_name} ({r.category}) at {r.utilisation:.0%} - {r.status}" for r in hot.itertuples())
        notes.append(f"Limit status: {items}.")

    bs = t["backtest_stats"].iloc[0]
    notes.append(f"Backtest: {bs['exceptions']} exceptions in {bs['days']} days against {bs['expected']} expected "
                 f"({bs['traffic_light']} zone, Kupiec p = {bs['kupiec_p']:.2f}).")

    if h["worst_stress"] is not None:
        notes.append(f"Worst stress scenario is '{h['worst_stress_name']}' at {eur_m(h['worst_stress'], signed=True)}.")
    return notes


# ---------------------------------------------------------------------- tables
def explain_table(run):
    ex = run.tables["explain"]
    today = ex[ex["date"] == run.as_of]
    cols = [c for c in today.columns if c not in ("date", "leg_id", "trade_id", "book", "commodity")]
    table = today.groupby("book")[cols].sum()
    table.loc["Total"] = table.sum()
    table = table.rename(columns={"time": "Time/carry", "new_trades": "New trades", "cross": "Unexplained", "total": "Total"})
    return html_table(table.map(lambda v: num(v)), total=True)


def mtm_table(run):
    s = run.tables["pnl_summary"]
    today = s[s["date"] == run.as_of].set_index("book")[["mtm", "realised", "value", "pnl"]]
    today.loc["Total"] = today.sum()
    today.columns = ["Open MtM", "Realised", "Book value", "Daily P&L"]
    return html_table(today.map(lambda v: num(v)), total=True)


def var_table(run):
    v = run.tables["var_table"].sort_index().copy()
    v.index = [f"{a:.1%}" for a in v.index]
    v.columns = ["Historical VaR", "Historical ES", "Parametric VaR", "Parametric ES"]
    return html_table(v.map(lambda x: num(x)))


def class_table(run):
    c = run.tables["var_by_class"].copy()
    c.columns = ["Standalone hist. VaR 99%", "Parametric component VaR 99%"]
    return html_table(c.map(lambda x: num(x)), total=True)


def es_book_table(run):
    e = run.tables["es_contrib_book"].to_frame("ES 97.5% contribution")
    e["Share"] = e.iloc[:, 0] / e.iloc[:, 0].sum()
    e.loc["Total"] = [e.iloc[:, 0].sum(), 1.0]
    shown = pd.DataFrame({"ES 97.5% contribution": e.iloc[:, 0].map(num), "Share": e["Share"].map(lambda x: f"{x:.0%}")})
    return html_table(shown, total=True)


def ladder_table(run):
    lad = run.tables["delta_ladder"].copy()
    for c in lad.columns.drop("unit"):
        lad[c] = lad[c].map(num)
    return html_table(lad)


def basis_table(run):
    b = run.tables["basis_var"].to_frame("Basis VaR 99%")
    b["Basis VaR 99%"] = b["Basis VaR 99%"].map(num)
    b.index.name = "Basis pair"
    return html_table(b)


def limits_table(run):
    lim = run.tables["limits"].copy()
    badge = {"OK": "ok", "WARNING": "warn", "BREACH": "breach", "NO DATA": "nodata"}
    lim["status"] = lim["status"].map(lambda s: f'<span class="badge {badge[s]}">{s}</span>')
    lim["measured"] = lim["measured"].map(lambda v: num(v))
    lim["limit"] = lim["limit"].map(lambda v: num(v))
    lim["utilisation"] = lim["utilisation"].map(lambda u: "-" if u is None or pd.isna(u) else f"{u:.0%}")
    lim.columns = ["Category", "Limit", "Measured", "Limit value", "Utilisation", "Status"]
    return html_table(lim, index=False)


def stress_tables(run):
    """Two tables: P&L by book, and the market moves that produced it."""
    s = run.tables["stress"].copy()
    book_cols = [c for c in s.columns if c.startswith("pnl_")]
    move_cols = [c for c in s.columns if c.startswith("move_")]
    s["window"] = s["type"].str.replace("Historical ", "").str.replace("Hypothetical ", "").str.strip("()")
    s["type"] = s["type"].str.split(" ").str[0]

    pnl = s[["scenario", "type", "window", "pnl"] + book_cols].copy()
    for c in ["pnl"] + book_cols:
        pnl[c] = pnl[c].map(num)
    pnl.columns = ["Scenario", "Type", "Window / term structure", "Total P&L"] + [c[4:] for c in book_cols]

    moves = s[["scenario"] + move_cols].copy()
    for c in move_cols:
        moves[c] = moves[c].map(lambda v: f"{v:+.0f}%")
    moves.columns = ["Scenario"] + [c[5:-4] for c in move_cols]
    return html_table(pnl, index=False), html_table(moves, index=False)


def backtest_table(run):
    b = run.tables["backtest_stats"].set_index("method").T
    b.index = ["Confidence", "Days tested", "Exceptions", "Expected exceptions", "Kupiec LR",
               "Kupiec p-value", "Christoffersen LR", "Christoffersen p-value", "Basel zone"]
    b.columns = [c.capitalize() for c in b.columns]
    return html_table(b)


def top_trades_table(run, n=8):
    m = run.tables["mtm_by_trade"].merge(run.tables["es_contrib_trade"].rename("es"), left_on="trade_id", right_index=True, how="left")
    trades = run.trades.set_index("trade_id")
    m["description"] = m["trade_id"].map(lambda t: f"{trades.at[t, 'direction']} {trades.at[t, 'commodity']} "
                                                   f"{trades.at[t, 'start_month']}..{trades.at[t, 'end_month']}")
    m = m.reindex(m["es"].abs().sort_values(ascending=False).index).head(n)
    m = m[["trade_id", "book", "description", "mtm", "es"]]
    m["mtm"] = m["mtm"].map(num)
    m["es"] = m["es"].map(num)
    m.columns = ["Trade", "Book", "Description", "MtM", "ES contribution"]
    return html_table(m, index=False)


def quality_table(run):
    q = run.tables["data_quality"].copy()
    q.columns = ["Series", "First date", "Last date", "Observations", "Last price", "Daily vol %",
                 "Largest move %", "Largest move date", "Longest stale run"]
    return html_table(q, index=False)


# ---------------------------------------------------------------------- build
def build_report(run, path=None):
    t, h = run.tables, run.headline
    ex_today = t["explain"][t["explain"]["date"] == run.as_of]
    comp_order = ["new_trades", "time"] + run.curves.commodities + [run.curves.fx_pair, "cross"]
    comps = ex_today[comp_order].sum().rename({"new_trades": "New trades", "time": "Time", "cross": "Unexplained"})
    a99 = max(run.settings["risk"]["confidence_levels"])

    context = {
        "as_of": run.as_of.strftime("%d %B %Y"),
        "generated": dt.datetime.now().strftime("%d %b %Y %H:%M"),
        "h": h,
        "fmt": {"eur": eur_m, "num": num},
        "notes": commentary(run),
        "tables": {
            "explain": explain_table(run), "mtm": mtm_table(run), "var": var_table(run),
            "classes": class_table(run), "es_book": es_book_table(run), "ladder": ladder_table(run),
            "limits": limits_table(run), "stress": stress_tables(run)[0], "stress_moves": stress_tables(run)[1], "backtest": backtest_table(run),
            "top_trades": top_trades_table(run), "basis": basis_table(run), "quality": quality_table(run),
        },
        "charts": {
            "waterfall": charts.explain_waterfall(comps),
            "pnl_var": charts.pnl_vs_var(t["var_history"]),
            "mtm": charts.mtm_history(t["pnl_summary"]),
            "dist": charts.pnl_distribution(t["scenario_pnl"].values, t["var_table"].loc[a99, "hist_var"],
                                            t["var_table"].loc[run.settings["risk"]["es_confidence"], "hist_es"]),
            "bt_hist": charts.backtest_chart(t["backtest"]["historical"], "historical"),
            "bt_param": charts.backtest_chart(t["backtest"]["parametric"], "parametric"),
            "stress": charts.stress_bars(t["stress"]),
            "curves": charts.forward_curves(t["curve_today"], run.settings),
        },
        "settings": run.settings,
        "explain_ok": bool(t["explain_check"]["ok"].all()),
    }
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=False)
    html = env.get_template("daily_report.html").render(**context)

    if path is None:
        folder = path_from_root(run.settings["reporting"]["output_dir"]) / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"daily_risk_report_{run.as_of:%Y-%m-%d}.html"
    path.write_text(html, encoding="utf-8")
    return path
