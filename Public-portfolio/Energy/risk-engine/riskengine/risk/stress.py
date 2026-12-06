"""Stress testing.

VaR answers "how bad is a normal bad day?". Stress tests answer "what if a specific extreme
event happened again (or happened for the first time)?". Both are full revaluations of
today's book, using the same scenario engine as historical VaR - a stress scenario is just
one more row of node returns.
"""
import numpy as np
import pandas as pd

from riskengine.risk.var import scenario_matrix


def historical_shock(node_returns, start, end):
    """Cumulative log move of every node from the close on `start` to the close on `end`."""
    window = node_returns.loc[(node_returns.index > pd.Timestamp(start)) & (node_returns.index <= pd.Timestamp(end))]
    if window.empty:
        return None
    return window.sum()


def hypothetical_shock(scenario, columns, curves):
    """Convert % front-month shocks into log moves for every node."""
    shock = pd.Series(0.0, index=columns)
    for factor, pct in scenario["shocks"].items():
        log_move = np.log1p(pct / 100.0)
        if factor == curves.fx_pair:
            shock[factor] = log_move
            continue
        for col in columns:
            if col.startswith(factor + ":"):
                k = int(col.split(":")[1])
                scale = 1.0
                if scenario.get("term_structure") == "samuelson":
                    scale = float(curves.beta(factor, k - 0.5))  # mid-month of node k
                shock[col] = log_move * scale
    return shock


def run_stress(mtm_legs, node_returns, curves, scenarios):
    rows, leg_detail = [], {}
    front_nodes = {c: f"{c}:01" for c in curves.commodities}

    def record(name, kind, shock, note):
        leg_pnl = scenario_matrix(mtm_legs, shock.to_frame().T, curves.fx_pair)[0]
        by_book = pd.Series(leg_pnl).groupby(mtm_legs["book"].values).sum()
        row = {"scenario": name, "type": kind, "pnl": float(leg_pnl.sum()), "note": note}
        for b, v in by_book.items():
            row[f"pnl_{b}"] = float(v)
        for c, node in front_nodes.items():
            row[f"move_{c}_pct"] = float(np.expm1(shock[node]) * 100)
        row[f"move_{curves.fx_pair}_pct"] = float(np.expm1(shock[curves.fx_pair]) * 100)
        rows.append(row)
        leg_detail[name] = leg_pnl

    for sc in scenarios.get("historical", []):
        shock = historical_shock(node_returns, sc["start"], sc["end"])
        if shock is None:
            continue  # outside the data window
        record(sc["name"], f"Historical {sc['start']} to {sc['end']}", shock, sc.get("note", ""))
    for sc in scenarios.get("hypothetical", []):
        shock = hypothetical_shock(sc, node_returns.columns, curves)
        record(sc["name"], f"Hypothetical ({sc.get('term_structure', 'parallel')})", shock, "")

    return pd.DataFrame(rows), leg_detail


def custom_shock_pnl(mtm_legs, node_returns, curves, shocks_pct, term_structure="parallel"):
    """Used by the dashboard sliders."""
    shock = hypothetical_shock({"shocks": shocks_pct, "term_structure": term_structure},
                               node_returns.columns, curves)
    leg_pnl = scenario_matrix(mtm_legs, shock.to_frame().T, curves.fx_pair)[0]
    return pd.Series(leg_pnl).groupby(mtm_legs["book"].values).sum()
