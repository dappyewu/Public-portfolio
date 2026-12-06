"""Limit monitoring.

Each limit in config/limits.yaml is compared with the matching measured value:
    utilisation = |measured| / limit
    status      = OK below the warning level, WARNING up to 100%, BREACH above.
Position (delta) limits apply to the absolute net position, because being too short is as
much of a problem as being too long.
"""
import pandas as pd


def evaluate_limits(limits, measures):
    """`measures` is {(category, name): value}. Returns one row per configured limit."""
    warn = limits.get("warning_level", 0.8)
    rows = []
    for category, items in limits.items():
        if category == "warning_level":
            continue
        for name, spec in items.items():
            if isinstance(spec, dict):  # nested, e.g. delta: TTF: {M1-M3: ...}
                for sub, lim in spec.items():
                    rows.append(_row(category, f"{name} {sub}", measures.get((category, f"{name} {sub}")), lim, warn))
            else:
                rows.append(_row(category, name, measures.get((category, name)), spec, warn))
    return pd.DataFrame(rows)


def _row(category, name, value, limit, warn):
    if value is None:
        return {"category": category, "limit_name": name, "measured": None, "limit": limit,
                "utilisation": None, "status": "NO DATA"}
    util = abs(value) / limit if limit else float("inf")
    status = "BREACH" if util > 1 else "WARNING" if util >= warn else "OK"
    return {"category": category, "limit_name": name, "measured": value, "limit": limit,
            "utilisation": util, "status": status}
