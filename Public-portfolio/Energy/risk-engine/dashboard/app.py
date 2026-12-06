"""Interactive risk dashboard.

    streamlit run dashboard/app.py

The heavy lifting (curves, MtM, P&L history, backtest) runs once per as-of date and is
cached. VaR settings in the sidebar and the custom stress sliders recompute instantly from
the cached positions, so you can see how each assumption moves the numbers.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskengine.config import load_settings  # noqa: E402
from riskengine.data.loader import load_market_data  # noqa: E402
from riskengine.engine import run  # noqa: E402
from riskengine.market.curves import ForwardCurves  # noqa: E402
from riskengine.risk import backtest as bt  # noqa: E402
from riskengine.risk.exposures import exposure_vector  # noqa: E402
from riskengine.risk.stress import custom_shock_pnl  # noqa: E402
from riskengine.risk.var import ewma_covariance, parametric_var, scenario_matrix, var_es  # noqa: E402

BOOK_COLOURS = {"Generation": "#257de0", "LNG": "#f47230", "Origination": "#00b894", "Prop": "#f2a600"}
GAIN, LOSS, INK, INK_2 = "#257de0", "#ec4647", "#191919", "#666666"

st.set_page_config(page_title="Gas & Power Risk Engine", layout="wide")


# ---------------------------------------------------------------------- cached work
@st.cache_data(show_spinner=False)
def available_dates():
    settings = load_settings()
    curves = ForwardCurves(load_market_data(settings), settings)
    return [d.date() for d in curves.dates[-120:]]


@st.cache_resource(show_spinner="Running the risk engine...")
def get_run(as_of):
    return run(as_of=as_of)


def eur_m(x, signed=False):
    sign = "-" if x < 0 else ("+" if signed and x > 0 else "")
    return f"{sign}€{abs(x) / 1e6:,.2f}m"


def style(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      legend=dict(orientation="h", y=1.08, x=0), font=dict(size=12))
    fig.update_xaxes(showgrid=False, linecolor="#e6e6e6")
    fig.update_yaxes(gridcolor="#eeeeee", zerolinecolor="#999999")
    return fig


# ---------------------------------------------------------------------- sidebar
dates = available_dates()
st.sidebar.title("Risk engine")
as_of = st.sidebar.selectbox("As-of date", dates[::-1], index=0)
r = get_run(pd.Timestamp(as_of))
settings = r.settings

st.sidebar.markdown("**VaR assumptions** (recomputed live)")
alpha = st.sidebar.select_slider("Confidence", options=[0.90, 0.95, 0.975, 0.99, 0.995], value=0.99)
window = st.sidebar.select_slider("History window (business days)", options=[125, 250, 500, 750], value=settings["risk"]["var_window"])
lam = st.sidebar.slider("EWMA lambda", 0.85, 0.995, settings["risk"]["ewma_lambda"], 0.005)
st.sidebar.caption("Trades and market data are loaded from config/ and data/raw/. "
                   "Change the book in config/trade_templates.yaml and re-run scripts/build_portfolio.py.")

returns_all = r.node_returns.loc[:r.as_of]
returns = returns_all.iloc[-window:]
leg_pnl = scenario_matrix(r.mtm, returns, settings["fx"]["pair"])
scen_pnl = leg_pnl.sum(axis=1)
h_var, h_es = var_es(scen_pnl, alpha)
param = parametric_var(exposure_vector(r.exposures), ewma_covariance(returns, lam), alpha)
h = r.headline

st.title("Gas & Power Trading Risk Engine")
st.caption(f"Close of business {r.as_of:%d %B %Y} · {h['trades']} trades · {h['open_legs']} open delivery months · "
           f"all trades synthetic, market data real")

tabs = st.tabs(["Overview", "P&L", "VaR & ES", "Positions", "Stress", "Backtest", "Limits", "Trades & data"])

# ---------------------------------------------------------------------- overview
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Daily P&L", eur_m(h["daily_pnl"], True))
    c[1].metric("Open MtM", eur_m(h["open_mtm"]))
    c[2].metric(f"Historical VaR {alpha:.1%}", eur_m(h_var))
    c[3].metric(f"Parametric VaR {alpha:.1%}", eur_m(param["var"]))
    c = st.columns(4)
    c[0].metric(f"Historical ES {alpha:.1%}", eur_m(h_es))
    c[1].metric("Limit breaches / warnings", f"{h['limit_breaches']} / {h['limit_warnings']}")
    c[2].metric("Backtest (250d, 99%)", f"{h['backtest_exceptions']} exc. · {h['backtest_zone']}")
    c[3].metric("Worst stress", eur_m(h["worst_stress"], True))
    c[3].caption(h["worst_stress_name"])

    from riskengine.reporting.report import commentary
    st.subheader("Commentary")
    for n in commentary(r):
        st.markdown(f"- {n}")

# ---------------------------------------------------------------------- P&L
with tabs[1]:
    ex = r.tables["explain"]
    today = ex[ex["date"] == r.as_of]
    order = ["new_trades", "time"] + r.curves.commodities + [r.curves.fx_pair, "cross"]
    comps = today[order].sum().rename({"new_trades": "New trades", "time": "Time/carry", "cross": "Unexplained"})
    fig = go.Figure(go.Waterfall(x=list(comps.index) + ["Total"], y=list(comps.values) + [comps.sum()],
                                 measure=["relative"] * len(comps) + ["total"],
                                 increasing=dict(marker_color=GAIN), decreasing=dict(marker_color=LOSS),
                                 totals=dict(marker_color=INK_2)))
    st.plotly_chart(style(fig.update_layout(title="Today's P&L explain (EUR)")), width="stretch")

    left, right = st.columns(2)
    summ = r.tables["pnl_summary"]
    wide = summ.pivot(index="date", columns="book", values="value")
    fig = go.Figure([go.Scatter(x=wide.index, y=wide[b], name=b, line=dict(color=BOOK_COLOURS[b], width=2))
                     for b in BOOK_COLOURS if b in wide])
    left.plotly_chart(style(fig.update_layout(title="Book value (MtM + realised)")), width="stretch")

    daily = ex.groupby("date")[order].sum().rename(columns={"new_trades": "New trades", "time": "Time/carry", "cross": "Unexplained"})
    fig = go.Figure([go.Bar(x=daily.index, y=daily[c], name=c) for c in daily.columns])
    fig.update_layout(barmode="relative", title="Daily P&L explain history")
    right.plotly_chart(style(fig), width="stretch")

    st.markdown("**Explain by book (EUR)**")
    tbl = today.groupby("book")[order + ["total"]].sum()
    tbl.loc["Total"] = tbl.sum()
    st.dataframe(tbl.style.format("{:,.0f}"), width="stretch")
    chk = r.tables["explain_check"]
    st.caption(f"Control: P&L explain reconciles to MtM-based P&L on {int(chk['ok'].sum())} of {len(chk)} days.")

# ---------------------------------------------------------------------- VaR
with tabs[2]:
    left, right = st.columns(2)
    fig = go.Figure(go.Histogram(x=scen_pnl, nbinsx=60, marker_color="#84b9f3"))
    fig.add_vline(x=-h_var, line_color=INK, annotation_text=f"VaR {alpha:.1%}")
    fig.add_vline(x=-h_es, line_color=LOSS, line_dash="dash", annotation_text=f"ES {alpha:.1%}", annotation_position="bottom left")
    left.plotly_chart(style(fig.update_layout(title=f"Historical P&L distribution ({window} scenarios)", showlegend=False)),
                      width="stretch")

    vh = r.tables["var_history"]
    fig = go.Figure()
    fig.add_bar(x=vh.index, y=vh["actual_pnl"], name="Actual P&L",
                marker_color=np.where(vh["actual_pnl"].fillna(0) >= 0, GAIN, LOSS))
    fig.add_scatter(x=vh.index, y=-vh["hist_var_99"], name="-VaR 99% historical", line=dict(color=INK, width=2))
    fig.add_scatter(x=vh.index, y=-vh["param_var_99"], name="-VaR 99% parametric", line=dict(color=INK_2, width=2, dash="dash"))
    right.plotly_chart(style(fig.update_layout(title="Actual P&L vs VaR")), width="stretch")

    st.markdown("**VaR by risk class (99%, configured window)**")
    by_class = r.tables["var_by_class"].rename(columns={"standalone_hist_var": "Standalone historical VaR",
                                                        "param_component_var": "Parametric component VaR"})
    st.dataframe(by_class.style.format("{:,.0f}"), width="stretch")

    left, right = st.columns(2)
    comp = param["component"]
    node_factor = comp.index.map(lambda n: n.split(":")[0])
    comp_by = comp.groupby(node_factor).sum().sort_values()
    fig = go.Figure(go.Bar(x=comp_by.values, y=comp_by.index, orientation="h",
                           marker_color=np.where(comp_by.values >= 0, GAIN, LOSS)))
    left.plotly_chart(style(fig.update_layout(title=f"Parametric component VaR by factor ({alpha:.1%})")), width="stretch")

    es_book = pd.DataFrame(leg_pnl, columns=r.mtm["book"].values).T.groupby(level=0).sum().T
    tail = -scen_pnl >= h_var
    contrib = -es_book[tail].mean().sort_values()
    fig = go.Figure(go.Bar(x=contrib.values, y=contrib.index, orientation="h",
                           marker_color=[BOOK_COLOURS.get(b, INK_2) for b in contrib.index]))
    right.plotly_chart(style(fig.update_layout(title=f"ES contribution by book ({alpha:.1%})")), width="stretch")

    st.markdown("**Basis VaR 99%**")
    st.dataframe(r.tables["basis_var"].to_frame().style.format("{:,.0f}"))

# ---------------------------------------------------------------------- positions
with tabs[3]:
    st.markdown("**Net delta ladder** (commodity volume units, discounted)")
    lad = r.tables["delta_ladder"]
    st.dataframe(lad.style.format({c: "{:,.0f}" for c in lad.columns if c != "unit"}), width="stretch")

    factor = st.selectbox("Exposure by delivery month", r.curves.commodities)
    e = r.exposures[r.exposures["factor"] == factor]
    by_month = e.groupby(["k", "book"])["delta"].sum().unstack(fill_value=0.0)
    fig = go.Figure([go.Bar(x=by_month.index, y=by_month[b], name=b, marker_color=BOOK_COLOURS[b])
                     for b in BOOK_COLOURS if b in by_month])
    fig.update_layout(barmode="relative", title=f"{factor} delta by months ahead and book "
                                                f"({settings['commodities'][factor]['volume_unit']})",
                      xaxis_title="Months ahead (1 = front month)")
    st.plotly_chart(style(fig), width="stretch")

    curve = r.tables["curve_today"]
    fig = go.Figure(go.Scatter(x=curve.index.to_timestamp(), y=curve[factor], line=dict(color=GAIN, width=2)))
    st.plotly_chart(style(fig.update_layout(title=f"{factor} forward curve ({settings['commodities'][factor]['price_unit']})"), 300),
                    width="stretch")

# ---------------------------------------------------------------------- stress
with tabs[4]:
    stress = r.tables["stress"].sort_values("pnl")
    fig = go.Figure(go.Bar(x=stress["pnl"], y=stress["scenario"], orientation="h",
                           marker_color=np.where(stress["pnl"] >= 0, GAIN, LOSS)))
    st.plotly_chart(style(fig.update_layout(title="Configured stress scenarios"), 420), width="stretch")
    st.dataframe(stress.set_index("scenario").drop(columns=["note"]).style.format(
        {c: "{:,.0f}" for c in stress.columns if c.startswith("pnl")} | {c: "{:+.1f}%" for c in stress.columns if c.startswith("move")}),
        width="stretch")

    st.subheader("Build your own scenario")
    cols = st.columns(6)
    shocks = {}
    for col, f in zip(cols, r.curves.commodities + [r.curves.fx_pair]):
        shocks[f] = col.slider(f"{f} %", -60, 100, 0, 5)
    shape = st.radio("Term structure", ["parallel", "samuelson"], horizontal=True)
    custom = custom_shock_pnl(r.mtm, returns_all, r.curves, shocks, shape)
    st.metric("Scenario P&L", eur_m(custom.sum(), True))
    fig = go.Figure(go.Bar(x=custom.index, y=custom.values, marker_color=[BOOK_COLOURS.get(b, INK_2) for b in custom.index]))
    st.plotly_chart(style(fig.update_layout(title="Scenario P&L by book"), 300), width="stretch")

# ---------------------------------------------------------------------- backtest
with tabs[5]:
    hyp = pd.Series(scenario_matrix(r.mtm, returns_all, settings["fx"]["pair"]).sum(axis=1), index=returns_all.index)
    method = st.radio("Method", ["historical", "parametric"], horizontal=True)
    frame, stats = bt.backtest(hyp, window, alpha, settings["risk"]["backtest_days"], method, lam)
    fig = go.Figure()
    fig.add_bar(x=frame.index, y=frame["pnl"], name="Hypothetical P&L", marker_color="#9dc8f7")
    fig.add_scatter(x=frame.index, y=-frame["var"], name=f"-VaR {alpha:.1%}", line=dict(color=INK, width=2))
    exc = frame[frame["exception"]]
    fig.add_scatter(x=exc.index, y=exc["pnl"], mode="markers", name="Exception",
                    marker=dict(color=LOSS, size=9, line=dict(color="white", width=2)))
    st.plotly_chart(style(fig.update_layout(title="Backtest: today's book, previous day's VaR"), 400), width="stretch")
    st.json(stats)

# ---------------------------------------------------------------------- limits
with tabs[6]:
    lim = r.tables["limits"].copy()
    icon = {"OK": "✅ OK", "WARNING": "⚠️ WARNING", "BREACH": "⛔ BREACH", "NO DATA": "NO DATA"}
    lim["status"] = lim["status"].map(icon)
    st.dataframe(lim.style.format({"measured": "{:,.0f}", "limit": "{:,.0f}", "utilisation": "{:.0%}"}),
                 width="stretch", hide_index=True)

# ---------------------------------------------------------------------- trades & data
with tabs[7]:
    st.markdown("**Trade blotter**")
    mtm_by_trade = r.mtm.groupby("trade_id")["mtm"].sum()
    blotter = r.trades.set_index("trade_id")
    blotter["mtm_eur"] = mtm_by_trade
    st.dataframe(blotter, width="stretch")
    st.markdown("**Data quality**")
    st.dataframe(r.tables["data_quality"], width="stretch", hide_index=True)
    s = st.selectbox("Market series", r.market.columns)
    fig = go.Figure(go.Scatter(x=r.market.index, y=r.market[s], line=dict(color=GAIN, width=1.5)))
    st.plotly_chart(style(fig.update_layout(title=f"{s} - front month / prompt proxy"), 300), width="stretch")
