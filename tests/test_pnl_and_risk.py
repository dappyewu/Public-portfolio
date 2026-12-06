import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from riskengine.config import load_yaml
from riskengine.pnl.attribution import explain_check, pnl_history
from riskengine.risk import backtest as bt
from riskengine.risk.exposures import exposure_vector, node_exposures
from riskengine.risk.stress import hypothetical_shock, run_stress
from riskengine.risk.var import ewma_covariance, parametric_var, scenario_matrix, var_es


# ---------------------------------------------------------------------- P&L
def test_pnl_explain_reconciles(valuer, curves, as_of):
    dates = curves.dates[curves.dates <= as_of][-25:]
    summary, explain = pnl_history(valuer, dates)
    check = explain_check(summary, explain)
    assert check["ok"].all(), check[~check["ok"]]


def test_unexplained_is_small(valuer, curves, as_of):
    dates = curves.dates[curves.dates <= as_of][-10:]
    _, explain = pnl_history(valuer, dates)
    daily = explain.groupby("date")[["total", "cross"]].sum()
    gross = explain.drop(columns=["date", "leg_id", "trade_id", "book", "commodity", "total"]).abs().sum(axis=1)
    assert daily["cross"].abs().sum() < 0.02 * gross.sum()


# ---------------------------------------------------------------------- VaR / ES
def test_historical_var_and_es_on_known_numbers():
    pnl = -np.arange(1, 101, dtype=float)  # losses 1..100
    var, es = var_es(pnl, 0.95)
    assert var == pytest.approx(np.quantile(np.arange(1, 101), 0.95))
    assert es == pytest.approx(np.mean([x for x in range(1, 101) if x >= var]))
    assert es >= var


def test_parametric_single_factor():
    sigma = 0.02
    returns = pd.DataFrame({"A": np.random.default_rng(1).normal(0, sigma, 20000)})
    cov = pd.DataFrame([[sigma ** 2]], index=["A"], columns=["A"])
    res = parametric_var(pd.Series({"A": 1_000_000.0}), cov, 0.99)
    assert res["var"] == pytest.approx(norm.ppf(0.99) * sigma * 1e6)
    assert res["es"] > res["var"]
    # EWMA on iid data should land near the true variance
    assert ewma_covariance(returns, 0.99).iloc[0, 0] == pytest.approx(sigma ** 2, rel=0.25)


def test_component_var_adds_up(valuer, curves, as_of, settings):
    mtm = valuer.mtm(as_of)
    returns = curves.node_returns().loc[:as_of].iloc[-500:]
    res = parametric_var(exposure_vector(node_exposures(mtm, settings)), ewma_covariance(returns, 0.94), 0.99)
    assert res["component"].sum() == pytest.approx(res["var"], rel=1e-9)


def test_delta_and_full_revaluation_agree_for_small_moves(valuer, curves, as_of, settings):
    mtm = valuer.mtm(as_of)
    expo = exposure_vector(node_exposures(mtm, settings))
    small = curves.node_returns().loc[:as_of].iloc[-50:] * 0.01  # shrink moves to 1%
    full = scenario_matrix(mtm, small, settings["fx"]["pair"]).sum(axis=1)
    delta = small[expo.index].values @ expo.values
    assert np.allclose(full, delta, rtol=1e-3, atol=50)


# ---------------------------------------------------------------------- backtest
def test_kupiec_is_zero_when_exceptions_match_expectation():
    lr, p = bt.kupiec_pof(250, 5, 0.02)
    assert lr == pytest.approx(0.0, abs=1e-9)
    assert p == pytest.approx(1.0)


def test_basel_traffic_light_boundaries():
    assert bt.traffic_light(250, 4) == "Green"
    assert bt.traffic_light(250, 5) == "Amber"
    assert bt.traffic_light(250, 9) == "Amber"
    assert bt.traffic_light(250, 10) == "Red"


def test_christoffersen_flags_clustering():
    clustered = np.zeros(250, dtype=bool)
    clustered[100:106] = True
    spread = np.zeros(250, dtype=bool)
    spread[[20, 60, 100, 140, 180, 220]] = True
    assert bt.christoffersen_independence(clustered)[1] < 0.05
    assert bt.christoffersen_independence(spread)[1] > 0.05


# ---------------------------------------------------------------------- stress
def test_zero_shock_gives_zero_pnl(valuer, curves, as_of, settings):
    mtm = valuer.mtm(as_of)
    cols = curves.node_returns().columns
    zero = pd.DataFrame([np.zeros(len(cols))], columns=cols)
    assert np.allclose(scenario_matrix(mtm, zero, settings["fx"]["pair"]), 0.0)


def test_parallel_shock_on_a_fixed_long(valuer, curves, as_of, settings):
    mtm = valuer.mtm(as_of)
    eua = mtm[mtm["trade_id"] == "PRP-001"]
    shock = hypothetical_shock({"shocks": {"EUA": 10}, "term_structure": "parallel"},
                               curves.node_returns().columns, curves)
    pnl = scenario_matrix(eua, shock.to_frame().T, settings["fx"]["pair"]).sum()
    expected = (eua["sign"] * eua["df"] * eua["qty"] * eua["f_own"] * 0.10).sum()
    assert pnl == pytest.approx(expected)


def test_stress_scenarios_run(valuer, curves, as_of):
    table, _ = run_stress(valuer.mtm(as_of), curves.node_returns().loc[:as_of], curves, load_yaml("scenarios.yaml"))
    assert len(table) >= 5
    books = [c for c in table.columns if c.startswith("pnl_")]
    assert np.allclose(table[books].sum(axis=1), table["pnl"])
