# Methodology

Gas & Power Trading Risk Engine. Version 0.1.

This document describes how every number in the daily risk report is produced, the
assumptions behind it and where those assumptions break down. It is written for a reviewer
in market risk or model validation. Section numbers match the code modules where possible.

---

## 1. Purpose and scope

The engine measures the market risk of a hypothetical European energy trading business,
"Thameside Energy Trading Ltd" (fictitious), using real historical market prices and a
synthetic book of trades. It produces, for one close-of-business date:

- mark-to-market (MtM) of every open position, and realised P&L on settled positions
- daily P&L with an attribution ("explain") by risk factor
- sensitivities (volume deltas and EUR exposures) by commodity and tenor
- 1-day Value at Risk (VaR) by historical simulation and parametric (delta-normal) methods
- Expected Shortfall (ES), risk decomposition by risk class and book, and basis risk
- VaR backtesting with Kupiec, Christoffersen and Basel traffic-light tests
- historical and hypothetical stress tests
- limit monitoring with warning and breach thresholds

Out of scope: options and other non-linear products, credit and counterparty risk, liquidity
risk, intraday risk and volumetric (shape/weather) risk on physical assets.

## 2. Portfolio

The book is defined in `config/trade_templates.yaml` and turned into dated trades by
`scripts/build_portfolio.py`. Delivery periods and trade dates are written relative to the
as-of date, so the book stays valid whenever the data is refreshed. Traded prices are taken
from the modelled forward curve on the trade date, plus a small offset to represent crossing
the bid-offer spread.

| Book | Strategy | Main risk |
|---|---|---|
| Generation | 420 MW German CCGT. Power sold forward; gas and EUAs bought as hedges (about 80% hedged) | Clean spark spread, outright power |
| LNG | Three US LNG cargoes bought at 115% Henry Hub + 6.00 USD/MMBtu, valued at TTF. First two cargoes hedged with TTF and NYMEX futures | TTF-HH basis, FX, an unhedged cargo |
| Origination | Fixed-price power to a French customer hedged with German futures; fixed-price gas to a Dutch customer | DE-FR location basis, residual gas |
| Prop | Directional EUA long, summer TTF short, prompt power long, Henry Hub short | Outright |

**Physical vs financial.** Physical trades deliver the commodity and are booked against a
counterparty; financial trades are exchange futures settled in cash. Both are valued as
forwards on the same curve. The flag is carried through for reporting and would drive credit
and delivery-risk treatment in a production system.

**What the book does not contain.** The CCGT itself is not in the book, only its hedges.
When power rallies, the forward power sale shows a large MtM loss, but the plant's future
generation margin rises by a similar amount. A real report would show the asset alongside the
hedges (or apply hedge accounting); here the hedge-only view is kept deliberately so the risk
of the trading positions is visible on its own.

**Day-one P&L.** The LNG cargoes are booked at an index formula well below the TTF forward,
so they show a large positive value on the day they are traded (visible as a step in the
LNG book value). Accounting standards (IFRS 13 / IFRS 9) generally do not allow that gain to
be recognised immediately when it rests on unobservable inputs; it would be deferred or held
as a valuation reserve. The engine reports it transparently as "new trades" P&L instead.

**Index pricing.** An LNG cargo is a purchase at a price formula
(slope × Henry Hub + spread) that is resold at TTF. This creates a long TTF exposure and a
short Henry Hub exposure in the same trade, which is the textbook definition of basis risk.

## 3. Market data

| Factor | Source | Unit | Notes |
|---|---|---|---|
| TTF | Yahoo Finance `TTF=F` | EUR/MWh | ICE Endex front-month future |
| HH | Yahoo Finance `NG=F` (fallback: EIA spot) | USD/MMBtu | NYMEX front-month future |
| PWR_DE | Energy-Charts API, bidding zone DE-LU | EUR/MWh | Day-ahead auction, Bundesnetzagentur / SMARD, CC BY 4.0 |
| PWR_FR | Energy-Charts API, bidding zone FR | EUR/MWh | Day-ahead auction |
| EUA | Yahoo Finance `CO2.L` | EUR/t | SparkChange physical EUA ETC, used as a proxy for the EUA price |
| EURUSD | Yahoo Finance `EURUSD=X` (fallback: Fed H.10) | USD per EUR | |

**Calendar.** All series are aligned to a Monday-Friday calendar. Holidays differ between
exchanges, so gaps of up to three business days are forward-filled (`max_ffill_days`).
The history starts on 18 October 2021, the first date with an EUA price.

**Power prompt proxy.** A single day-ahead price is driven by that day's weather and can
clear negative at weekends. It is far noisier than a month-ahead future, so the engine uses
a trailing 30-calendar-day average of daily baseload prices as the front-month power price:

$$
S^{\text{power}}_t = \frac{1}{30}\sum_{i=0}^{29} P^{\text{DA}}_{t-i}
$$

In words: the month-ahead price is approximated by the average day-ahead price over the last
month. This is transparent and uses only free data, but it lags the true forward price.
See section 15.

**Data quality checks** (report section 7): first/last date, observation count, daily
volatility, largest one-day move and its date, and the longest run of unchanged prices (a
stale feed shows up as a long run).

## 4. Forward curve model

Free data gives one price per commodity per day, but trades deliver in many future months.
Each day's curve is therefore modelled from three ingredients.

$$
\ln F(t, D) = \beta(m)\,x_t + \bigl(1 - \beta(m)\bigr)\,A_t + s(D) + c\,\frac{m - 1}{12}
$$

$$
x_t = \ln S_t - s(\text{front month}), \qquad
A_t = \frac{1}{250}\sum_{i=0}^{249} x_{t-i}, \qquad
\beta(m) = e^{-(m-1)/\kappa}
$$

In words:

- $S_t$ is the observed front-month price and $x_t$ is that price with its seasonal premium removed.
- $A_t$ is a long-run anchor: the average de-seasonalised price over roughly a year.
- $m$ counts months from the front month ($m = 1$ is the front month), and $\beta(m)$ blends
  today's price with the anchor. The front month is exactly the observed price; a contract
  two years out is mostly the anchor.
- $s(D)$ adds the seasonal premium of the delivery month (winter gas is dearer than summer gas).
- $c$ is a cost of carry, used only for EUA where the forward is spot plus financing cost.

**Why this shape.** Real energy curves show the *Samuelson effect*: front months are much
more volatile than back months, because a cold snap or an outage moves next month far more
than it moves Cal+2. The parameter $\kappa$ controls how fast volatility decays. With
$\kappa = 36$ for TTF, the 12th month carries about 74% of the front-month's sensitivity and
the 24th about 53%, which is in line with typical TTF term structures. EUA has no decay
($\kappa$ = null): the whole curve moves with spot.

**Risk factor nodes.** Risk is measured on constant-tenor nodes `TTF:01` to `TTF:36` (and
the same for each commodity) plus EURUSD, giving 181 risk factors. Node $k$ on day $t$ is the
contract delivering $k$ months after the current month. Its daily return is calculated on
*the same contract* across the two days, so returns never jump when the calendar month rolls:

$$
r_{k}(t) = \ln F\bigl(t, D_k(t)\bigr) - \ln F\bigl(t-1, D_k(t)\bigr), \qquad D_k(t) = \text{month}(t) + k
$$

## 5. Valuation

Each trade is split into monthly *legs*. Every leg, fixed-price or index-priced, uses one formula:

$$
V = \sigma \cdot DF \cdot \Bigl( Q\,F_{\text{own}} - Q_{\text{paid}}\,\bigl(a\,F_{\text{index}} + b\bigr) \Bigr)
$$

In words: the value of the commodity we receive minus the value of what we pay for it,
signed by direction ($\sigma = +1$ buy, $-1$ sell) and discounted.

- Fixed-price trade: $a = 0$ and $b = K$ (the traded price), so $V = \sigma\,DF\,Q\,(F - K)$.
- LNG cargo: $F_{\text{own}}$ = TTF, $F_{\text{index}}$ = Henry Hub, $a = 1.15$, $b = 6.00$ USD/MMBtu,
  and $Q_{\text{paid}} = 3.412142\,Q$ to convert MWh to MMBtu.
- USD amounts are divided by EURUSD to convert to EUR.

**Volumes.** Baseload power in MW is multiplied by the hours in the month (daylight-saving
short and long days are ignored); gas in MWh/d or MMBtu/d by days in the month; EUA and
cargo volumes are per month.

**Discounting.** Flat 2.5% continuously compounded, to the middle of the delivery month.

**Settlement.** A leg stops being open on the first day of its delivery month. Its value on
the last business day before delivery becomes *realised* P&L. Total book value is open MtM
plus cumulative realised P&L.

## 6. P&L and P&L attribution

**Daily P&L** is the change in book value between two business days:

$$
\text{P\&L}_t = (\text{MtM}_t + \text{Realised}_t) - (\text{MtM}_{t-1} + \text{Realised}_{t-1})
$$

**Attribution** is done by revaluation, leg by leg:

1. *New trades*: value at today's close of trades booked today (day-one P&L).
2. *Time / carry*: yesterday's market, today's date. Captures roll-down along the curve and
   the unwind of discounting.
3. *Factor effects*: starting from step 2, move one risk factor (TTF, HH, PWR_DE, PWR_FR,
   EUA, EURUSD) from yesterday's to today's state, holding the others. Repeat for each factor.
4. *Unexplained (cross)*: total change minus the sum of the above.

With linear trades the unexplained term is small; it mostly comes from the price × FX
interaction on USD legs. The one-at-a-time approach was chosen over a sequential waterfall
because sequential attribution depends on the order factors are moved, whereas
one-at-a-time makes the interaction explicit.

**Control check.** The report reconciles the sum of the explain against the P&L calculated
from MtM history every day. A break means a trade changed without being captured, which in
a real desk would be investigated before sign-off.

## 7. Sensitivities

For each leg and each node it touches:

$$
E = \frac{\partial V}{\partial \ln F} = \sigma \cdot DF \cdot Q \cdot F \quad (\text{EUR, own leg}), \qquad
\Delta = \sigma \cdot DF \cdot Q \quad (\text{volume})
$$

In words: $E$ is the EUR P&L for a 100% move in the price (so a 1% move is worth about
$E \times 1\%$), and $\Delta$ is the position in MWh, MMBtu or tonnes. Index legs add an
opposite exposure to the index commodity. Any USD cash flow creates an FX exposure equal to
minus its EUR value. Exposures are checked against a numerical bump-and-revalue in the tests.

Deltas are reported in tenor buckets M1-M3, M4-M12 and M13+.

## 8. Value at Risk

All VaR figures are 1-day, reported as a positive loss.

### 8.1 Historical simulation (headline measure)

Take the last 500 business days of node returns. For each day $h$, shock today's forward
prices by that day's returns, revalue every leg in full, and record the portfolio P&L:

$$
\text{P\&L}_h = \sum_{\text{legs}} V\bigl(F\,e^{r(h)},\; FX\,e^{r_{FX}(h)}\bigr) - V(F, FX)
$$

VaR at confidence $\alpha$ is the $\alpha$-quantile of the loss distribution (numpy's linear
interpolation between order statistics). With 500 scenarios, 99% VaR sits between the 5th and
6th worst outcomes.

*Strengths*: no distribution assumption, captures fat tails and the actual correlation of the
period, and full revaluation captures the FX × price interaction.
*Weaknesses*: entirely backward looking, slow to react to new regimes, and subject to
"ghost effects" when a large move drops out of the window (see 2022 in the backtest).

### 8.2 Parametric (delta-normal, RiskMetrics)

Assume node returns are jointly normal with zero mean and covariance $\Sigma$ estimated with
exponentially weighted moving averages:

$$
\Sigma = \sum_{i=0}^{N-1} w_i\, r_{t-i}\, r_{t-i}^{\top}, \qquad w_i = \frac{(1-\lambda)\lambda^{i}}{\sum_j (1-\lambda)\lambda^{j}}, \qquad \lambda = 0.94
$$

$$
\sigma_P = \sqrt{E^{\top}\Sigma E}, \qquad \text{VaR}_\alpha = z_\alpha\,\sigma_P
$$

In words: recent days get more weight, so the estimate reacts quickly to a change in
volatility. Portfolio volatility combines every exposure with every covariance, and VaR is that
volatility scaled by the normal quantile ($z_{0.99} = 2.326$). The mean return is set to zero,
which is standard over a 1-day horizon.

*Strengths*: fast, decomposable, reacts to volatility regime changes.
*Weaknesses*: normality understates tail losses for energy, and the linear (delta)
approximation ignores the FX cross term.

### 8.3 Horizon scaling

The report shows a 10-day figure using $\text{VaR}_{10d} = \sqrt{10}\,\text{VaR}_{1d}$. This assumes
independent, identically distributed returns and constant positions, which does not hold for
mean-reverting energy prices. It is shown for reference only.

## 9. Expected Shortfall

ES is the average loss on the days that are worse than VaR:

$$
\text{ES}_\alpha = \mathbb{E}\bigl[L \mid L \ge \text{VaR}_\alpha\bigr]
$$

Historical ES averages the scenario losses at or beyond VaR. Parametric ES under normality is:

$$
\text{ES}_\alpha = \sigma_P\,\frac{\varphi(z_\alpha)}{1-\alpha}
$$

where $\varphi$ is the standard normal density. ES is reported at 97.5%, the FRTB level; for a
normal distribution 97.5% ES is close to 99% VaR, so the two are directly comparable. Unlike VaR,
ES is sub-additive (coherent) and says something about the size of losses in the tail.

## 10. Risk decomposition

- **Standalone VaR by risk class**: rerun historical VaR shocking only the nodes of one class
  (Gas = TTF + HH; Power = DE + FR; Carbon; FX). The sum of standalone VaRs minus total VaR is
  the diversification benefit.
- **Component VaR (parametric)**: the Euler allocation
  $\text{CVaR}_j = E_j\,(\Sigma E)_j / \sigma_P \times z_\alpha$, which sums exactly to total VaR.
  A negative component means that factor is hedging the rest of the book.
- **ES contribution by book and by trade (historical)**: the average P&L of each book in the
  scenarios beyond the 97.5% VaR. These also sum exactly to total ES.

## 11. Basis risk

For each basis pair (HH vs TTF, PWR_FR vs PWR_DE) write the basis hub's return as the
reference hub's return plus a basis return:

$$
r_{\text{basis hub}} = r_{\text{reference}} + b
$$

The P&L on the basis hub's exposure then splits into an outright part, which moves with the
reference hub, and a basis part, $E_{\text{basis hub}} \times b$. Basis VaR is the 99% historical VaR
of that second term. It is a delta approximation and is reported for monitoring; it is not
added to total VaR, which already contains it.

## 12. Backtesting

The current book is held fixed and revalued with each of the last 250 days' market moves
(*hypothetical* P&L). Each day's P&L is compared with the VaR the model would have produced
using only data up to the previous day. A loss larger than VaR is an *exception*.

**Kupiec proportion of failures.** Tests whether the exception count $x$ in $n$ days is
consistent with the expected rate $p = 1 - \alpha$:

$$
LR_{POF} = -2\ln\bigl[(1-p)^{n-x}p^{x}\bigr] + 2\ln\Bigl[\bigl(1-\tfrac{x}{n}\bigr)^{n-x}\bigl(\tfrac{x}{n}\bigr)^{x}\Bigr] \sim \chi^2_1
$$

In words: compare the likelihood of the observed exceptions under the model's rate with the
likelihood under the rate actually observed. A p-value below 5% rejects the model.

**Christoffersen independence.** Tests whether an exception today makes one tomorrow more
likely (clustering), by comparing the exception rate after a non-exception day with the rate
after an exception day. Clustering means the model is slow to react to volatility changes.

**Basel traffic light.** For 250 days at 99%: Green 0-4 exceptions, Amber 5-9, Red 10+.
The zones are calculated from the cumulative binomial distribution (Green below 95%, Amber
below 99.99%), so they work for any window length.

The same backtest is run for both the historical and parametric methods. The dashboard lets the
user change confidence, window and $\lambda$ and watch the exception count respond.

## 13. Stress testing

**Historical scenarios** replay the cumulative move of every node between two dates on
today's book, in full revaluation:

| Scenario | Window | What happened |
|---|---|---|
| Russia invades Ukraine | 23 Feb - 7 Mar 2022 | TTF more than doubled in nine trading days |
| Freeport LNG outage | 7 - 17 Jun 2022 | US export plant fire: HH fell, TTF rose |
| August 2022 peak | 12 - 26 Aug 2022 | Nord Stream cuts; record gas and power prices |
| Post-peak collapse | 26 Aug - 9 Sep 2022 | Storage targets met early; prices fell sharply |
| Mild winter sell-off | 7 Dec 2022 - 4 Jan 2023 | Warm weather and full storage |
| EUA sell-off 2024 | 2 Jan - 23 Feb 2024 | Carbon fell from about 80 to about 53 EUR/t |

**Hypothetical scenarios** apply percentage shocks to the front month of each commodity.
With `parallel` the same move applies at every tenor; with `samuelson` the move fades along
the curve exactly as the curve model's $\beta(m)$ does. Scenarios are in `config/scenarios.yaml`
and the dashboard has sliders to build a custom one.

## 14. Limits

Limits are set in `config/limits.yaml` and compared daily with the measured value:

$$
\text{utilisation} = \frac{|\text{measured}|}{\text{limit}}
$$

Status is OK below 80%, WARNING from 80% to 100%, and BREACH above 100%. Limit types:
total VaR 99%, VaR by risk class, ES 97.5%, basis VaR, worst stress loss, and net delta by
commodity and tenor bucket (absolute value, because a short position can breach as well as a
long one). The limit values are illustrative and were sized around the book's typical risk so
that the report shows a realistic mix of statuses.

## 15. Daily process and controls

`scripts/run_daily.py` runs, in order: load and check data, build curves, expand trades,
MtM, P&L history and explain, explain reconciliation, exposures, VaR/ES, decomposition,
backtest, stress, limits, then saves every table to `outputs/results/<date>/` and writes
the HTML report. Results are therefore reproducible and auditable after the fact.

## 16. Limitations and possible extensions

| Limitation | Effect | Possible extension |
|---|---|---|
| Only the front month is observed; the rest of the curve is modelled | Curve-shape risk (e.g. winter-summer spread moves) is understated | Use exchange settlement curves (ICE Endex / EEX) if available |
| Power prompt is a trailing average of day-ahead prices | Lags the true forward; understates jump risk | Use EEX month-ahead settlement prices |
| Front-month roll in TTF=F and NG=F | Roll dates can show artificial jumps; partly offset by the seasonal adjustment | Build a roll-adjusted series from individual contracts |
| CO2.L is an ETC, not the EUA future | Small tracking error and different trading hours | ICE EUA Dec futures |
| Linear products only | VaR methods agree more than they would with options | Add options valued with Black-76 and compare delta-normal with full revaluation |
| Flat discount curve, no FX forward points | Small valuation error on deferred USD legs | Bootstrap EUR and USD curves |
| Square-root-of-time scaling | Wrong for mean-reverting prices | Overlapping 10-day historical returns, or Monte Carlo with mean reversion |
| Historical VaR uses equal weights | Slow to react, ghost effects | Filtered historical simulation (scale returns by EWMA volatility) |
| No volumetric risk on the CCGT | Plant dispatch and outage risk ignored | Model the plant as a spark-spread option |
| Asset not in the book | Hedge MtM looks like a pure loss when power rallies | Value the plant's generation margin and report it next to the hedges |
| Day-one P&L recognised immediately | Overstates LNG book value on trade date | Day-one P&L reserve released as inputs become observable |
| Front-month expiry squeezes (e.g. Henry Hub, 29 Jan 2026) | Inflates tail scenarios for HH positions | Exclude or roll-adjust expiry days in the return history |

## 17. References

- J.P. Morgan / Reuters (1996). *RiskMetrics Technical Document*, 4th edition.
- Jorion, P. (2007). *Value at Risk: The New Benchmark for Managing Financial Risk*, 3rd edition.
- Hull, J. (2023). *Risk Management and Financial Institutions*, 6th edition.
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives* 3(2).
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review* 39(4).
- Basel Committee on Banking Supervision (1996). *Supervisory framework for the use of backtesting in conjunction with the internal models approach*.
- Basel Committee on Banking Supervision (2019). *Minimum capital requirements for market risk* (FRTB).
- Geman, H. (2005). *Commodities and Commodity Derivatives*.
- Samuelson, P. (1965). Proof that properly anticipated prices fluctuate randomly. *Industrial Management Review* 6(2).
