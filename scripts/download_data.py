"""Download (or regenerate) the raw market data into data/raw/.

    python scripts/download_data.py               # real data from Yahoo / Energy-Charts
    python scripts/download_data.py --synthetic   # offline test data

Each series is written to data/raw/<CODE>.csv with columns Date, Price, and a
SOURCES.md file records where every file came from and when.
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskengine.config import load_settings, path_from_root  # noqa: E402
from riskengine.data import sources, synthetic  # noqa: E402
from riskengine.data.loader import SERIES, save_raw  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="write offline test data instead")
    parser.add_argument("--start", default=None, help="override the start date (YYYY-MM-DD)")
    args = parser.parse_args()

    settings = load_settings()
    # Pull a little more history than we use so that rolling windows are warm on day one.
    start = args.start or "2021-01-01"
    lines = [f"# Raw data sources\n\nDownloaded {dt.datetime.now():%Y-%m-%d %H:%M}\n"]

    if args.synthetic:
        data = synthetic.generate(start=start)
        for code in SERIES:
            save_raw(data[code], settings, code)
            lines.append(f"- {code}: SYNTHETIC test data (not market prices)")
        print("Wrote synthetic data for", ", ".join(SERIES))
    else:
        for code in SERIES:
            print(f"Downloading {code} ...")
            series, source = sources.download(code, start)
            path = save_raw(series, settings, code)
            print(f"  {len(series)} rows, {series.index[0].date()} to {series.index[-1].date()} -> {path.name}")
            lines.append(f"- {code}: {source}, {series.index[0].date()} to {series.index[-1].date()}, {len(series)} rows")

    lines.append("\nPower series are daily baseload averages of day-ahead prices; "
                 "the engine converts them to a month-ahead proxy (see docs/methodology.md).")
    (path_from_root(settings["data"]["raw_dir"]) / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
