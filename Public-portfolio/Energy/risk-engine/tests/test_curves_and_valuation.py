import numpy as np
import pandas as pd
import pytest

from riskengine.market.curves import add_months
from riskengine.portfolio.trades import expand_legs, leg_value
from riskengine.risk.exposures import node_exposures


def test_front_month_matches_observed_price(curves, market, as_of):
    front = add_months([as_of], 1)
    for c in curves.commodities:
        f = curves.forward(c, as_of, front)[0]
        assert f == pytest.approx(market.at[as_of, c], rel=1e-12)


def test_back_of_curve_is_less_volatile(curves):
    r = curves.node_returns()
    assert r["TTF:24"].std() < r["TTF:06"].std() < r["TTF:01"].std()
    # EUA has no decay - every node moves together (apart from a tiny carry drift)
    assert r["EUA:24"].std() == pytest.approx(r["EUA:01"].std(), rel=1e-3)


def test_fixed_price_forward_by_hand(valuer, curves, as_of, settings):
    mtm = valuer.mtm(as_of)
    leg = mtm[mtm["trade_id"] == "ORG-002"].iloc[0]  # bought DE power future
    expected = leg["sign"] * leg["df"] * leg["qty"] * (leg["f_own"] - leg["spread"])
    assert leg["mtm"] == pytest.approx(expected)
    assert leg["sign"] == 1.0
    # 60 MW baseload in January = 60 x 31 x 24 MWh
    jan = mtm[(mtm["trade_id"] == "ORG-002") & (mtm["delivery"].dt.month == 1)].iloc[0]
    assert jan["qty"] == pytest.approx(60 * 31 * 24)


def test_new_trade_is_close_to_zero_value(valuer, as_of):
    mtm = valuer.mtm(as_of)
    new = mtm[mtm["trade_id"] == "GEN-005"]  # traded today at 0.4% over market
    notional = (new["qty"] * new["f_own"]).sum()
    assert abs(new["mtm"].sum()) < 0.005 * notional


def test_exposures_match_bump_and_revalue(valuer, as_of, settings):
    """The analytical exposure must equal a numerical central difference."""
    mtm = valuer.mtm(as_of)
    lng = mtm[mtm["trade_id"] == "LNG-001"]
    expo = node_exposures(lng, settings).groupby("factor")["exposure_eur"].sum()

    h = 1e-4
    fx = lng["fx"].values
    args = dict(sign=lng["sign"].values, df=lng["df"].values, qty=lng["qty"].values,
                own_usd=(lng["own_ccy"] == "USD").values, paid_qty=lng["paid_qty"].values,
                slope=lng["slope"].values, spread=lng["spread"].values,
                paid_usd=(lng["paid_ccy"] == "USD").values)
    f_own, f_idx = lng["f_own"].values, lng["f_idx"].values
    bumps = {
        "TTF": lambda e: dict(f_own=f_own * e, f_idx=f_idx, fx=fx),
        "HH": lambda e: dict(f_own=f_own, f_idx=f_idx * e, fx=fx),
        settings["fx"]["pair"]: lambda e: dict(f_own=f_own, f_idx=f_idx, fx=fx * e),
    }
    for factor, bump in bumps.items():
        up = leg_value(**args, **bump(np.exp(h))).sum()
        down = leg_value(**args, **bump(np.exp(-h))).sum()
        assert expo[factor] == pytest.approx((up - down) / (2 * h), rel=1e-4)

    # Long TTF, short Henry Hub - the shape of an LNG arbitrage position
    assert expo["TTF"] > 0 > expo["HH"]


def test_unit_mismatch_is_rejected(trades, settings):
    bad = trades.iloc[[0]].copy()
    bad["volume_unit"] = "t"  # tonnes on a power trade
    with pytest.raises(ValueError):
        expand_legs(bad, settings)


def test_settled_legs_leave_the_open_position(valuer, as_of):
    mtm = valuer.mtm(as_of)
    month = pd.Timestamp(as_of.year, as_of.month, 1)
    assert (mtm["delivery"] > month).all()
    assert valuer.realised(as_of).index.isin(["GEN-001", "GEN-002"]).all()
