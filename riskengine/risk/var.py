"""Value at Risk and Expected Shortfall.

Sign convention: P&L is positive for a gain. VaR and ES are reported as positive numbers
meaning "loss". All figures are 1-day unless stated otherwise.

Historical simulation (full revaluation)
    Take each of the last N days of node returns, apply them to today's forward prices,
    revalue every leg, and record the portfolio P&L. VaR is the loss at the chosen
    percentile of those N outcomes. No distribution is assumed, so fat tails and the real
    correlations of the period come through automatically.

Parametric (delta-normal, RiskMetrics)
    Assume node returns are jointly normal with zero mean and covariance Sigma, estimated
    with exponentially weighted moving averages (recent days count more). With exposure
    vector E:
        sigma_P = sqrt(E' Sigma E)
        VaR     = z_alpha x sigma_P
        ES      = sigma_P x phi(z_alpha) / (1 - alpha)
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from riskengine.portfolio.trades import leg_value


# ---------------------------------------------------------------------- historical
def scenario_matrix(mtm_legs, returns, fx_pair):
    """P&L of every leg under every historical scenario: array (n_scenarios, n_legs)."""
    missing = set(mtm_legs["node_own"]) - set(returns.columns)
    if missing:
        raise KeyError(f"No return history for nodes {sorted(missing)[:5]} - extend curve.max_months")

    r_own = returns[mtm_legs["node_own"].values].values
    idx_nodes = mtm_legs["node_idx"].fillna(mtm_legs["node_own"]).values  # dummy where no index
    r_idx = returns[idx_nodes].values
    r_fx = returns[fx_pair].values[:, None]

    base = mtm_legs["mtm"].values
    shocked = leg_value(
        sign=mtm_legs["sign"].values,
        df=mtm_legs["df"].values,
        qty=mtm_legs["qty"].values,
        f_own=mtm_legs["f_own"].values * np.exp(r_own),
        own_usd=(mtm_legs["own_ccy"] == "USD").values,
        paid_qty=mtm_legs["paid_qty"].values,
        slope=mtm_legs["slope"].values,
        f_idx=mtm_legs["f_idx"].values * np.exp(r_idx),
        spread=mtm_legs["spread"].values,
        paid_usd=(mtm_legs["paid_ccy"] == "USD").values,
        fx=mtm_legs["fx"].values * np.exp(r_fx),
    )
    return shocked - base


def var_es(pnl, alpha):
    """Historical VaR and ES from a vector of P&L outcomes."""
    losses = -np.asarray(pnl)
    var = float(np.quantile(losses, alpha))
    tail = losses[losses >= var]
    return var, float(tail.mean())


def restrict_returns(returns, keep_factors, fx_pair):
    """Zero every node that doesn't belong to `keep_factors` (for standalone risk by class)."""
    out = returns.copy()
    factor_of = {col: (fx_pair if col == fx_pair else col.split(":")[0]) for col in out.columns}
    drop = [col for col, f in factor_of.items() if f not in keep_factors]
    out[drop] = 0.0
    return out


def tail_contributions(leg_pnl, groups, alpha):
    """ES contribution of each group: its average P&L in the scenarios beyond VaR.

    Unlike standalone VaR these add up exactly to the total ES, which makes them the
    natural way to say "how much of the tail risk comes from the LNG book".
    """
    total = leg_pnl.sum(axis=1)
    var, _ = var_es(total, alpha)
    tail = -total >= var
    by_group = pd.DataFrame(leg_pnl, columns=groups).T.groupby(level=0).sum().T
    return -by_group[tail].mean()


# ---------------------------------------------------------------------- parametric
def ewma_covariance(returns, lam):
    """Zero-mean EWMA covariance. The most recent day gets weight (1 - lam), the one before
    (1 - lam) x lam, and so on. Weights are renormalised to sum to 1 over the window."""
    r = returns.values
    n = len(r)
    w = (1 - lam) * lam ** np.arange(n)[::-1]
    w = w / w.sum()
    cov = (r * w[:, None]).T @ r
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def parametric_var(exposure, cov, alpha):
    E = exposure.reindex(cov.index).fillna(0.0).values
    S = cov.values
    sigma = float(np.sqrt(E @ S @ E))
    z = norm.ppf(alpha)
    var = z * sigma
    es = sigma * norm.pdf(z) / (1 - alpha)
    # Euler allocation: component VaR_j = E_j (Sigma E)_j / sigma x z. Sums to total VaR.
    component = pd.Series(E * (S @ E) / sigma * z if sigma > 0 else np.zeros_like(E), index=cov.index)
    return {"sigma": sigma, "var": var, "es": es, "component": component}


# ---------------------------------------------------------------------- basis
def basis_pnl(exposure, returns, basis_pairs):
    """Delta P&L from the basis between each hub and its reference hub.

    Write the basis hub's return as  r_basis = r_reference + b.  Then the P&L on the
    basis exposure splits into a part that moves with the reference hub (outright risk)
    and E_basis x b - the part that only exists because the two hubs don't move together.
    """
    out = {}
    for pair in basis_pairs:
        b, ref = pair["basis"], pair["reference"]
        nodes = [n for n in exposure.index if n.startswith(b + ":")]
        pnl = np.zeros(len(returns))
        for n in nodes:
            ref_node = ref + ":" + n.split(":")[1]
            pnl += exposure[n] * (returns[n].values - returns[ref_node].values)
        out[f"{b} vs {ref}"] = pnl
    return pd.DataFrame(out, index=returns.index)
