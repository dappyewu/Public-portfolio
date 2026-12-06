"""Run the daily risk process and write the report.

    python scripts/run_daily.py                    # latest date in the data
    python scripts/run_daily.py --as-of 2026-11-20 # any earlier business day
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskengine.engine import run, save_run  # noqa: E402
from riskengine.reporting.report import build_report  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default=None)
    args = parser.parse_args()

    start = time.time()
    result = run(as_of=args.as_of)
    folder = save_run(result)
    report = build_report(result)

    h = result.headline
    print(f"As of {h['as_of']}")
    print(f"  Daily P&L        {h['daily_pnl']:>16,.0f}")
    print(f"  Open MtM         {h['open_mtm']:>16,.0f}")
    print(f"  VaR 99% (hist)   {h['hist_var_99']:>16,.0f}")
    print(f"  ES 97.5% (hist)  {h['hist_es_975']:>16,.0f}")
    print(f"  Limit breaches   {h['limit_breaches']:>16}")
    print(f"  Backtest zone    {h['backtest_zone']:>16}")
    print(f"Results: {folder}")
    print(f"Report:  {report}")
    print(f"Done in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
