# Gas & Power Trading Risk Engine

A daily market risk engine for a hypothetical European gas, power and carbon trading book,
built on real historical market data and a synthetic set of trades.

It does what a market risk team runs every morning: values the book, explains the P&L,
measures VaR and Expected Shortfall, backtests the VaR model, runs stress scenarios, checks
limits and produces a report for the Head of Market Risk.

| | |
|---|---|
| **Markets** | Dutch TTF gas, Henry Hub gas, German and French baseload power, EU carbon (EUA), EUR/USD |
| **Book** | 18 trades in 4 books: CCGT spark-spread hedge, US LNG cargoes, industrial supply, prop. Physical forwards, exchange futures and index-priced (HH-linked) cargoes |
| **Valuation** | Forward curves built from observed front months, seasonality and a Samuelson-style volatility term structure; monthly delivery legs; discounting; settlement into realised P&L |
| **P&L** | Daily MtM history and P&L explain by risk factor (time, TTF, HH, power DE/FR, EUA, FX, new trades, unexplained), reconciled every day |
| **Risk** | Historical simulation VaR (full revaluation) and parametric EWMA VaR; ES 97.5%; standalone, component and ES-contribution decomposition; gas and power basis risk |
| **Model validation** | 250-day backtest with Kupiec, Christoffersen and Basel traffic light |
| **Stress** | Six historical scenarios (2022 invasion, Freeport, Aug-22 peak, ...) and five hypothetical ones, plus custom sliders in the dashboard |
| **Outputs** | HTML daily risk report, Streamlit dashboard, CSV/JSON results per date, methodology document |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
pip install -e .

python scripts/download_data.py   # real data from Yahoo Finance and Energy-Charts
python scripts/build_portfolio.py # trade templates -> dated trades priced off the curve
python scripts/run_daily.py       # MtM, P&L, VaR, ES, backtest, stress, limits, report
streamlit run dashboard/app.py    # interactive dashboard
pytest                            # tests
```

No internet? `python scripts/download_data.py --synthetic` writes clearly labelled test data so
everything still runs.

The report is written to `outputs/reports/daily_risk_report_<date>.html` and every table behind
it to `outputs/results/<date>/`.

## Project layout

```
config/
  settings.yaml           all model assumptions (windows, confidence, curve parameters)
  trade_templates.yaml    the synthetic book, written relative to the as-of date
  portfolio.csv           generated trades with dates and prices
  scenarios.yaml          stress scenarios
  limits.yaml             risk limits
riskengine/
  data/                   downloaders, cleaning, data quality checks
  market/curves.py        forward curve model and risk factor returns
  portfolio/              trades -> monthly legs, valuation, portfolio generator
  pnl/attribution.py      daily P&L and P&L explain
  risk/                   exposures, VaR/ES, backtesting, stress, limits
  reporting/              charts, commentary and the HTML report
  engine.py               runs everything for one date
scripts/                  command-line entry points
dashboard/app.py          Streamlit dashboard
docs/methodology.md       full methodology, assumptions and limitations
docs/build_guide.md       phase-by-phase study guide for the code
tests/                    pytest suite (runs offline on synthetic data)
```

## Key design choices

- **One valuation formula for every trade.** Fixed-price and index-priced legs are the same
  formula with different parameters, so exposures, VaR and stress all reuse one function.
- **Full revaluation for historical VaR and stress**, delta-normal for parametric VaR. The two
  are compared every day, and a test checks they agree for small moves.
- **Constant-tenor risk factors that follow the same contract day to day**, so month-end rolls
  don't create artificial returns.
- **Reconciliation as a control.** The P&L explain is checked against MtM-based P&L every day,
  and the unexplained part is reported rather than hidden.
- **All assumptions in config.** A reviewer can see and change every parameter without reading code.

## Data and licences

| Series | Source |
|---|---|
| TTF, Henry Hub, EUR/USD, EUA (CO2.L ETC) | Yahoo Finance via `yfinance` (not redistributed; download locally) |
| German and French day-ahead power | [Energy-Charts](https://energy-charts.info) API, data from Bundesnetzagentur / SMARD, CC BY 4.0 |
| Fallbacks | EIA Henry Hub spot and Federal Reserve H.10 via the datahub.io mirrors |

Trades, counterparties and the company are fictitious. Only the front month of each curve is
observed; later months are modelled (see `docs/methodology.md`, section 4).

## Limitations

See `docs/methodology.md`, section 16. The main ones: modelled (not observed) forward curves,
a day-ahead based proxy for month-ahead power, linear products only, and square-root-of-time
scaling for the 10-day figure.
