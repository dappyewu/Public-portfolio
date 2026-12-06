"""Sensitivities of the book to each risk factor node.

Two flavours, both from the same leg formula:

  exposure (EUR)   change in value for a 100% log move in the node, i.e. dV / d(ln F).
                   A 1% move is worth roughly exposure x 1%. This is what parametric VaR uses.
  delta (volume)   change in value per unit price move divided by the price, i.e. the
                   position in MWh / MMBtu / t. This is what traders and position limits use.

For a fixed-price leg:  exposure = sign x DF x qty x F (converted to EUR)
                        delta    = sign x DF x qty
An index-priced leg also has an opposite exposure to the index commodity, and any leg with
USD cash flows has an FX exposure.
"""
import numpy as np
import pandas as pd

TENOR_BUCKETS = [(1, 3, "M1-M3"), (4, 12, "M4-M12"), (13, 999, "M13+")]


def tenor_bucket(k):
    for lo, hi, label in TENOR_BUCKETS:
        if lo <= k <= hi:
            return label
    return "settled"


def node_exposures(mtm_legs, settings):
    """Long table: one row per (leg, risk factor node)."""
    fx_pair = settings["fx"]["pair"]
    commodities = settings["commodities"]
    legs = mtm_legs
    own_usd = (legs["own_ccy"] == "USD").values
    paid_usd = (legs["paid_ccy"] == "USD").values
    fx = legs["fx"].values
    sd = legs["sign"].values * legs["df"].values

    own_eur = legs["qty"].values * legs["f_own"].values / np.where(own_usd, fx, 1.0)
    paid_eur = legs["paid_qty"].values * (legs["slope"].values * legs["f_idx"].values
                                          + legs["spread"].values) / np.where(paid_usd, fx, 1.0)
    idx_eur = legs["paid_qty"].values * legs["slope"].values * legs["f_idx"].values / np.where(paid_usd, fx, 1.0)

    keep = ["leg_id", "trade_id", "book", "strategy", "k"]
    own = legs[keep].copy()
    own["factor"] = legs["commodity"].values
    own["node"] = legs["node_own"].values
    own["exposure_eur"] = sd * own_eur
    own["delta"] = sd * legs["qty"].values

    has_idx = legs["index_commodity"].notna().values
    idx = legs.loc[has_idx, keep].copy()
    idx["factor"] = legs.loc[has_idx, "index_commodity"].values
    idx["node"] = legs.loc[has_idx, "node_idx"].values
    idx["exposure_eur"] = -sd[has_idx] * idx_eur[has_idx]
    idx["delta"] = -sd[has_idx] * legs.loc[has_idx, "paid_qty"].values * legs.loc[has_idx, "slope"].values

    # Value in EUR of a USD amount A is A / FX, so d(value)/d(ln FX) = -A / FX.
    fxe = legs[keep].copy()
    fxe["factor"] = fx_pair
    fxe["node"] = fx_pair
    fxe["exposure_eur"] = sd * (-own_eur * own_usd + paid_eur * paid_usd)
    fxe["delta"] = np.nan
    fxe = fxe[fxe["exposure_eur"].abs() > 1e-9]

    out = pd.concat([own, idx, fxe], ignore_index=True)
    risk_class = {c: v["risk_class"] for c, v in commodities.items()}
    risk_class[fx_pair] = settings["fx"]["risk_class"]
    out["risk_class"] = out["factor"].map(risk_class)
    out["bucket"] = out["k"].map(tenor_bucket)
    out.loc[out["factor"] == fx_pair, "bucket"] = "spot"
    return out


def exposure_vector(exposures):
    """Net EUR exposure per node, the input to parametric VaR."""
    return exposures.groupby("node")["exposure_eur"].sum()


def delta_ladder(exposures, settings):
    """Net volume position by commodity and tenor bucket. Gas also shown in MWh equivalent."""
    d = exposures[exposures["factor"] != settings["fx"]["pair"]]
    table = d.pivot_table(index="factor", columns="bucket", values="delta", aggfunc="sum", fill_value=0.0)
    table = table.reindex(columns=[b for _, _, b in TENOR_BUCKETS], fill_value=0.0)
    table["Total"] = table.sum(axis=1)
    units = {c: v["volume_unit"] for c, v in settings["commodities"].items()}
    table.insert(0, "unit", table.index.map(units))
    return table
