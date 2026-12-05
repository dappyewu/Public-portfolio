"""Create config/portfolio.csv from the trade templates and the current market data.

    python scripts/build_portfolio.py

Re-run this whenever you refresh the market data, because trade dates and delivery
periods are defined relative to the as-of date.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskengine.config import CONFIG_DIR, load_settings, load_yaml  # noqa: E402
from riskengine.data.loader import load_market_data  # noqa: E402
from riskengine.market.curves import ForwardCurves  # noqa: E402
from riskengine.portfolio.generator import build_portfolio  # noqa: E402


def main():
    settings = load_settings()
    market = load_market_data(settings)
    curves = ForwardCurves(market, settings)
    as_of = settings["as_of_date"] or curves.dates[-1]

    book = build_portfolio(load_yaml("trade_templates.yaml"), curves, as_of)
    out = CONFIG_DIR / "portfolio.csv"
    book.to_csv(out, index=False)
    print(f"Wrote {len(book)} trades to {out} (as of {as_of:%Y-%m-%d})")
    print(book[["trade_id", "trade_date", "commodity", "direction", "start_month", "end_month",
                "volume", "volume_unit", "price"]].to_string(index=False))


if __name__ == "__main__":
    main()
