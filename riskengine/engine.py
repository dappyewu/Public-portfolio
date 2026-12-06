"""Run the whole daily risk process for one as-of date.

    data -> curves -> trades -> MtM -> P&L explain -> exposures -> VaR / ES -> backtest
         -> stress -> limits

Everything the report and dashboard need ends up in a RiskRun object, and `save_run`
writes it to outputs/results/<date>/ as CSV and JSON so results can be audited later.
"""
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from riskengine.config import load_settings, load_yaml, path_from_root
from riskengine.data.loader import data_quality_summary, load_market_data
from riskengine.market.curves import ForwardCurves
from riskengine.pnl.attribution import explain_check, pnl_history
from riskengine.portfolio.trades import expand_legs, load_trades
from riskengine.portfolio.valuation import Valuer
from riskengine.risk import backtest as bt
from riskengine.risk.exposures import delta_ladder, exposure_vector, node_exposures
from riskengine.risk.limits import evaluate_limits
from riskengine.risk.stress import run_stress
from riskengine.risk.var import (basis_pnl, ewma_covariance, parametric_var, restrict_returns,
                                 scenario_matrix, tail_contributions, var_es)


@dataclass
class RiskRun:
    as_of: pd.Timestamp
    settings: dict
    market: pd.DataFrame
    curves: ForwardCurves
    valuer: Valuer
    trades: pd.DataFrame
    mtm: pd.DataFrame
    exposures: pd.DataFrame
    node_returns: pd.DataFrame
    tables: dict = field(default_factory=dict)
    headline: dict = field(default_factory=dict)


def var_for_book(mtm_legs, returns, settings):
    """Historical + parametric VaR/ES for one book on one day. Used for today and for history."""
    risk = settings["risk"]
    fx_pair = settings["fx"]["pair"]
    leg_pnl = scenario_matrix(mtm_legs, returns, fx_pair)
    total = leg_pnl.sum(axis=1)
    exposure = exposure_vector(node_exposures(mtm_legs, settings))
    cov = ewma_covariance(returns, risk["ewma_lambda"])

    rows = []
    for a in risk["confidence_levels"] + [risk["es_confidence"]]:
        hv, hes = var_es(total, a)
        p = parametric_var(exposure, cov, a)
        rows.append({"confidence": a, "hist_var": hv, "hist_es": hes, "param_var": p["var"], "param_es": p["es"]})
    return pd.DataFrame(rows).drop_duplicates("confidence").set_index("confidence"), leg_pnl, exposure, cov


def run(as_of=None, settings=None, trades_path=None):
    settings = settings or load_settings()
    risk = settings["risk"]
    fx_pair = settings["fx"]["pair"]

    market = load_market_data(settings)
    curves = ForwardCurves(market, settings)
    as_of = pd.Timestamp(as_of or settings["as_of_date"] or curves.dates[-1])
    if as_of not in curves.dates:
        raise ValueError(f"{as_of.date()} is not a date with a full curve")

    all_returns = curves.node_returns()
    returns = all_returns.loc[:as_of].iloc[-risk["var_window"]:]

    trades = load_trades(trades_path)
    valuer = Valuer(expand_legs(trades, settings), curves, settings)
    mtm = valuer.mtm(as_of)
    exposures = node_exposures(mtm, settings)

    out = RiskRun(as_of, settings, market, curves, valuer, trades, mtm, exposures, all_returns)
    t = out.tables

    # --------------------------------------------------------------- VaR and ES today
    var_table, leg_pnl, exposure, cov = var_for_book(mtm, returns, settings)
    t["var_table"] = var_table
    t["scenario_pnl"] = pd.Series(leg_pnl.sum(axis=1), index=returns.index, name="pnl")

    a99 = max(risk["confidence_levels"])
    classes = {}
    for c, spec in settings["commodities"].items():
        classes.setdefault(spec["risk_class"], []).append(c)
    classes.setdefault(settings["fx"]["risk_class"], []).append(fx_pair)

    param = parametric_var(exposure, cov, a99)
    node_class = {n: (settings["fx"]["risk_class"] if n == fx_pair else settings["commodities"][n.split(":")[0]]["risk_class"])
                  for n in cov.index}
    component = param["component"].groupby(node_class).sum()

    rows = []
    for cls, factors in classes.items():
        sub = scenario_matrix(mtm, restrict_returns(returns, factors, fx_pair), fx_pair).sum(axis=1)
        hv, _ = var_es(sub, a99)
        rows.append({"risk_class": cls, "standalone_hist_var": hv, "param_component_var": component.get(cls, 0.0)})
    by_class = pd.DataFrame(rows).set_index("risk_class")
    total_hist = var_table.loc[a99, "hist_var"]
    by_class.loc["Diversification"] = [total_hist - by_class["standalone_hist_var"].sum(), 0.0]
    by_class.loc["Total"] = [total_hist, param["var"]]
    t["var_by_class"] = by_class

    t["es_contrib_book"] = tail_contributions(leg_pnl, mtm["book"].values, risk["es_confidence"]).rename("es_contribution")
    t["es_contrib_trade"] = tail_contributions(leg_pnl, mtm["trade_id"].values, risk["es_confidence"]).rename("es_contribution")

    basis = basis_pnl(exposure, returns, risk["basis_pairs"])
    t["basis_var"] = pd.Series({k: var_es(basis[k].values, a99)[0] for k in basis.columns}, name="basis_var_99")

    # --------------------------------------------------------------- positions
    t["delta_ladder"] = delta_ladder(exposures, settings)
    t["mtm_by_trade"] = mtm.groupby(["book", "trade_id"])["mtm"].sum().reset_index()
    t["curve_today"] = curves.curve_table(as_of)

    # --------------------------------------------------------------- P&L and history
    n_hist = settings["reporting"]["history_days"]
    hist_dates = curves.dates[curves.dates <= as_of][-(n_hist + 1):]
    summary, explain = pnl_history(valuer, hist_dates)
    t["pnl_summary"] = summary
    t["explain"] = explain
    t["explain_check"] = explain_check(summary, explain)

    var_hist = []
    for d in hist_dates[1:]:
        m_d = valuer.mtm(d)
        r_d = all_returns.loc[:d].iloc[-risk["var_window"]:]
        if m_d.empty:
            continue
        vt, *_ = var_for_book(m_d, r_d, settings)
        var_hist.append({"date": d, "hist_var_99": vt.loc[a99, "hist_var"], "param_var_99": vt.loc[a99, "param_var"]})
    var_hist = pd.DataFrame(var_hist).set_index("date")
    var_hist["actual_pnl"] = summary.groupby("date")["pnl"].sum(min_count=1).reindex(var_hist.index)
    t["var_history"] = var_hist

    # --------------------------------------------------------------- backtest
    hyp = scenario_matrix(mtm, all_returns.loc[:as_of], fx_pair).sum(axis=1)
    hyp = pd.Series(hyp, index=all_returns.loc[:as_of].index, name="hypothetical_pnl")
    bt_frames, bt_stats = {}, []
    for method in ["historical", "parametric"]:
        frame, stats = bt.backtest(hyp, risk["var_window"], a99, risk["backtest_days"], method, risk["ewma_lambda"])
        bt_frames[method] = frame
        bt_stats.append(stats)
    t["backtest"] = bt_frames
    t["backtest_stats"] = pd.DataFrame(bt_stats)

    # --------------------------------------------------------------- stress
    stress, _ = run_stress(mtm, all_returns.loc[:as_of], curves, load_yaml("scenarios.yaml"))
    t["stress"] = stress

    # --------------------------------------------------------------- limits
    measures = {("var_99", "Total"): total_hist,
                ("es_975", "Total"): var_table.loc[risk["es_confidence"], "hist_es"],
                ("stress", "Worst scenario loss"): float(-stress["pnl"].min())}
    for cls, row in by_class.drop(["Diversification", "Total"]).iterrows():
        measures[("var_99", cls)] = row["standalone_hist_var"]
    for name, v in t["basis_var"].items():
        measures[("basis_var_99", name)] = v
    ladder = t["delta_ladder"]
    for c in ladder.index:
        for col in ladder.columns.drop("unit"):
            measures[("delta", f"{c} {col}")] = float(ladder.at[c, col])
    t["limits"] = evaluate_limits(load_yaml("limits.yaml"), measures)

    t["data_quality"] = data_quality_summary(market.loc[:as_of])

    # --------------------------------------------------------------- headline numbers
    day = summary[summary["date"] == as_of]
    explain_today = explain[explain["date"] == as_of]
    out.headline = {
        "as_of": str(as_of.date()),
        "open_mtm": float(mtm["mtm"].sum()),
        "realised": float(day["realised"].sum()),
        "daily_pnl": float(day["pnl"].sum()),
        "new_trade_pnl": float(explain_today["new_trades"].sum()),
        "unexplained_pnl": float(explain_today["cross"].sum()),
        "hist_var_99": float(total_hist),
        "param_var_99": float(param["var"]),
        "hist_es_975": float(var_table.loc[risk["es_confidence"], "hist_es"]),
        "hist_var_99_10d": float(total_hist * np.sqrt(risk["holding_period_days"])),
        "worst_stress": float(stress["pnl"].min()) if len(stress) else None,
        "worst_stress_name": stress.loc[stress["pnl"].idxmin(), "scenario"] if len(stress) else None,
        "limit_breaches": int((t["limits"]["status"] == "BREACH").sum()),
        "limit_warnings": int((t["limits"]["status"] == "WARNING").sum()),
        "backtest_zone": bt_stats[0]["traffic_light"],
        "backtest_exceptions": bt_stats[0]["exceptions"],
        "open_legs": int(len(mtm)),
        "trades": int(trades["trade_id"].nunique()),
    }
    return out


def save_run(run):
    folder = path_from_root(run.settings["reporting"]["output_dir"]) / "results" / str(run.as_of.date())
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in run.tables.items():
        if isinstance(table, dict):
            for sub, frame in table.items():
                frame.to_csv(folder / f"{name}_{sub}.csv")
        else:
            table.to_csv(folder / f"{name}.csv")
    run.mtm.to_csv(folder / "mtm_legs.csv", index=False)
    run.exposures.to_csv(folder / "exposures.csv", index=False)
    with open(folder / "headline.json", "w", encoding="utf-8") as f:
        json.dump(run.headline, f, indent=2, default=str)
    return folder
