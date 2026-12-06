# Build guide: working through the risk engine step by step

This guide is the study plan for the project. It takes you through the code in the order the
data flows, about 35 hours in total. Each phase has the same shape:

1. **Why it exists**: the plain-English idea
2. **Read**: which files, in which order
3. **Run**: a small snippet that lets you see the numbers
4. **Do it yourself**: an exercise that forces you to touch the code
5. **Check yourself**: questions you should be able to answer out loud without notes

The aim is that by the end you can rebuild any module from a blank file and defend every
design choice in an interview. Commit at the end of each phase with a message in your own
words describing what you learnt and changed.

---

## Phase 0: Set up (about 1.5 hours)

```powershell
cd "C:\Users\dappy\Downloads\Public-portfolio\Energy\Risk Engine"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py      # real data (needs internet)
python scripts/build_portfolio.py    # turn the trade templates into dated trades
python scripts/run_daily.py          # full daily run + HTML report
pytest                               # 19 tests should pass
streamlit run dashboard/app.py       # the dashboard
```

Open `outputs/reports/daily_risk_report_<date>.html` in a browser and just read it once, end to
end, as if you were the Head of Market Risk. Write down every term you could not explain to
someone else. That list is your learning plan for the rest of the guide.

**Check yourself**
- What does each of the five scripts / commands above produce?
- Where do the settings live, and why are they in YAML rather than in the code?

---

## Phase 1: Market data (about 3 hours)

**Why it exists.** Every risk number is only as good as the prices underneath it. Before any
modelling, the data has to be on one calendar, in known units, with no gaps or dead feeds.

**Read**
1. `riskengine/data/sources.py`: where each series comes from
2. `riskengine/data/loader.py`: `load_market_data`, `power_prompt_proxy`, `data_quality_summary`
3. `data/raw/SOURCES.md` after you have downloaded

**Run**
```python
from riskengine.config import load_settings
from riskengine.data.loader import load_market_data, data_quality_summary
s = load_settings()
m = load_market_data(s)
print(m.tail())
print(data_quality_summary(m))
```

**Do it yourself**
- Plot raw German day-ahead prices (`data/raw/PWR_DE.csv`) against the 30-day proxy. Find a
  day with a negative day-ahead price. Why can't we use that day's price as a month-ahead price?
- Change `prompt_smoothing_days` to 10 and rerun the daily process. What happens to power VaR, and why?
- Find the largest one-day TTF move in the data quality table. What happened in the market that day?

**Check yourself**
- Why forward-fill only up to three days rather than indefinitely?
- What would a long "stale run" tell you about a feed?
- Why does the history start in October 2021?

---

## Phase 2: Forward curves (about 4 hours)

**Why it exists.** Trades deliver in many future months, but free data only gives the front
month. We need a believable price for every delivery month, and those prices must move in a
realistic way, with front months more volatile than back months.

Start with the intuition. Suppose TTF front month jumps 10% because of a cold snap. Does gas for
delivery in two years also jump 10%? No. The cold snap will be over by then. So the back of the
curve should move by *less*. That is the Samuelson effect, and `beta(m)` is how the model
captures it.

**Read**: `riskengine/market/curves.py`, top to bottom. The formula in the docstring is the whole model.

**Run**
```python
from riskengine.market.curves import ForwardCurves
fc = ForwardCurves(m, s)
d = fc.dates[-1]
print(fc.curve_table(d).round(2).head(14))
r = fc.node_returns()
print(r.std().filter(like="TTF:").iloc[[0, 5, 11, 23, 35]])
```

A simple numerical example: with $\kappa = 36$, month 12 has

$$
\beta = e^{-11/36} \approx 0.74
$$

so a 10% move in the front month moves the 12th month by about 7.4% (in log terms).

**Do it yourself**
- Change TTF `kappa` from 36 to 12. Print the volatility of `TTF:12` and `TTF:24` before and after.
- Set all TTF seasonality values to zero. How does the curve shape change? Which trades' MtM change most?
- Explain, with a sketch on paper, why `node_returns` follows the *same contract* across two days
  instead of "whatever is 3 months out today".

**Check yourself**
- Why is the front month exactly the observed price?
- What is the long-run anchor $A_t$, and what would happen to back-month volatility without it?
- Name two curve risks this model cannot capture. (Hint: the winter-summer spread.)

---

## Phase 3: Trades and valuation (about 4 hours)

**Why it exists.** MtM answers: "if we closed everything at today's prices, what would we make?"
Getting this right for each delivery month is the base of everything after it.

**Read**
1. `config/trade_templates.yaml`: the business story behind each trade
2. `riskengine/portfolio/generator.py`: how templates become dated trades with prices
3. `riskengine/portfolio/trades.py`: legs, volumes, the single valuation formula
4. `riskengine/portfolio/valuation.py`: discounting, open vs settled legs, realised P&L

**Worked example.** Sell 60 MW German baseload for January at 120 EUR/MWh. The forward is now 110.

- Volume: 60 MW × 31 days × 24 h = 44,640 MWh
- Value (ignoring discounting): sign × Q × (F − K) = −1 × 44,640 × (110 − 120) = +446,400 EUR

We sold at 120 and could buy back at 110, so we are in profit. Now check one real leg:

```python
from riskengine.portfolio.trades import load_trades, expand_legs
from riskengine.portfolio.valuation import Valuer
v = Valuer(expand_legs(load_trades(), s), fc, s)
mtm = v.mtm(d)
print(mtm[mtm.trade_id == "GEN-004"][["leg_id", "qty", "f_own", "spread", "df", "mtm"]])
```

**Do it yourself**
- Recalculate the MtM of one leg of `GEN-004` by hand (calculator or Excel) and match it to the cent.
- For `LNG-001`, write out the value formula with the actual numbers. Which parts are in USD?
- Add a new trade to the templates (e.g. buy 100,000 t EUA Dec+1), rebuild the portfolio and rerun.

**Check yourself**
- What is the difference between a physical forward and a financial future here? Where would it matter in a real firm?
- Why does an index-priced LNG cargo create *two* price exposures?
- What happens to a leg on the first day of its delivery month?

---

## Phase 4: P&L and P&L explain (about 4 hours)

**Why it exists.** Every morning someone asks "why did we make or lose money yesterday?". The
answer has to add up to the P&L, to the euro. A gap between "P&L" and "explained P&L" is one of
the most important control signals in a trading business. You will recognise this from controls
work: it is effectively a reconciliation.

**Read**: `riskengine/pnl/attribution.py`

**Intuition first.** Value depends on (date, TTF, HH, power, EUA, FX). Between yesterday and
today all of them changed. Move them one at a time and record how much value changes each time.
What is left over is the effect of them moving *together* (mostly price × FX on USD legs).

**Run**
```python
from riskengine.pnl.attribution import pnl_history, explain_check
summary, explain = pnl_history(v, fc.dates[-21:])
print(explain_check(summary, explain).tail())
print(explain[explain.date == d].groupby("book").sum(numeric_only=True).round(0).T)
```

**Do it yourself**
- Pick the day with the biggest P&L in the last 20 days and write a three-sentence commentary,
  as you would to a trader.
- Change the order of factors in a sequential waterfall (write a small version yourself) and show
  that the allocation changes. This is why the engine uses one-at-a-time with a residual.
- Deliberately break it: change one traded price in `config/portfolio.csv` and rerun. Does the
  explain check catch it? (It should, on the day the change shows up.)

**Check yourself**
- Why is the "time" effect usually small but not zero?
- Why does a leg that starts delivering today contribute nothing to today's P&L?
- What would you do if unexplained P&L were 20% of the total?

---

## Phase 5: Sensitivities and parametric VaR (about 4 hours)

**Why it exists.** Before simulating anything, you want to know: "if TTF moves 1%, how much do I
make or lose?". That is the exposure. Parametric VaR then combines exposures with volatilities and
correlations.

**Read**
1. `riskengine/risk/exposures.py`
2. `parametric_var` and `ewma_covariance` in `riskengine/risk/var.py`

**Simple example (one factor).** Exposure €10m, daily volatility 3%:

$$
\sigma_P = 10{,}000{,}000 \times 0.03 = 300{,}000
$$

$$
\text{VaR}_{99\%} = 2.326 \times 300{,}000 \approx 698{,}000
$$

In words: a typical day moves the position by €300k, and the 1-in-100 bad day loses about €700k.

**Two factors** with correlation $\rho$:

$$
\sigma_P^2 = E_1^2\sigma_1^2 + E_2^2\sigma_2^2 + 2\rho\,E_1E_2\sigma_1\sigma_2
$$

If you are long one and short the other (a hedge) and $\rho$ is high, the last term is large and
negative, so risk falls. That is what the matrix formula $E^{\top}\Sigma E$ does for 181 factors at once.

**Run**
```python
from riskengine.risk.exposures import node_exposures, exposure_vector, delta_ladder
ex = node_exposures(mtm, s)
print(delta_ladder(ex, s))
```

**Do it yourself**
- Reproduce `test_exposures_match_bump_and_revalue` by hand for one leg: bump the price 1%, revalue, compare.
- Change `ewma_lambda` from 0.94 to 0.99 in the dashboard sidebar. Explain why VaR moves the way it does.
- Find a factor with *negative* component VaR. Explain in one sentence why it reduces risk.

**Check yourself**
- Exposure vs delta: what is the difference and who uses each?
- Why assume a zero mean return for 1-day VaR?
- What does $\lambda = 0.94$ mean for how quickly a big day stops mattering? (Hint: weight halves roughly every 11 days.)

---

## Phase 6: Historical VaR, ES and risk decomposition (about 4 hours)

**Why it exists.** Energy returns are not normal. 2022 had days that a normal distribution says
should never happen. Historical simulation uses what actually happened instead of assuming a shape.

**Read**: `scenario_matrix`, `var_es`, `restrict_returns`, `tail_contributions` in `var.py`, then
`var_for_book` and the VaR section of `run()` in `riskengine/engine.py`.

**Intuition.** Take today's book. Replay each of the last 500 days' price moves on it. You get 500
possible P&Ls. Sort them. The 99% VaR is about the 5th worst. ES is the average of the worst ones.

**Easy to confuse**
- *Historical vs parametric*: historical uses the real distribution; parametric assumes normality
  but reacts faster to new volatility (EWMA).
- *Standalone VaR vs component VaR*: standalone shows how risky gas would be *on its own*;
  component shows how much gas contributes *to this portfolio*. Only components add up.
- *VaR vs ES*: VaR is a threshold ("we lose more than X on 1% of days"); ES is the average size of
  the loss once you are past that threshold.

**Do it yourself**
- In the dashboard, switch the window from 500 to 250 days. Does VaR go up or down? Which period
  dropped out of the window?
- Compute 99% VaR by hand from `outputs/results/<date>/scenario_pnl.csv` in Excel (`PERCENTILE`)
  and match the engine.
- Explain why the ES contributions by book add up to total ES, but standalone VaRs by risk class
  do not add up to total VaR.

**Check yourself**
- Why is the headline VaR the historical one rather than parametric?
- What is a "ghost effect"?
- Why does FRTB use 97.5% ES instead of 99% VaR?

---

## Phase 7: Backtesting (about 3 hours)

**Why it exists.** A VaR model makes a testable claim: "losses exceed this number on 1% of days".
Backtesting checks the claim.

**Read**: `riskengine/risk/backtest.py`

**Example.** 250 days at 99% means we expect 2.5 exceptions. Seeing 4 is fine (Green). Seeing 10 means
the model is clearly understating risk (Red). Kupiec turns this into a p-value; Christoffersen asks
whether the exceptions came in clusters (the model was slow to react).

**Do it yourself**
- Run the backtest at 95% and 99% in the dashboard. Are the results consistent?
- Compare the historical and parametric backtest charts. Where does each model fail, and why?
- Look at `test_christoffersen_flags_clustering` and explain the test in plain English.

**Check yourself**
- Hypothetical vs actual P&L backtesting: what is the difference and why use each?
- Why do zones come from the binomial distribution?

---

## Phase 8: Stress testing, basis and limits (about 3 hours)

**Why it exists.** VaR describes a normal bad day. Stress tests ask about the extraordinary: what if
February 2022 happened again tomorrow?

**Read**
1. `config/scenarios.yaml`, `riskengine/risk/stress.py`
2. `basis_pnl` in `var.py` and the basis section of the methodology
3. `config/limits.yaml`, `riskengine/risk/limits.py`

**Basis in one sentence.** The LNG book is long TTF and short Henry Hub. If both rise together we
are roughly flat; if TTF falls while HH rises (Freeport in reverse) we lose on both legs. The
basis VaR isolates that second risk.

**Do it yourself**
- Use the dashboard sliders to find the TTF move that, on its own, would breach the stress limit.
- Add a scenario of your own to `scenarios.yaml` (an event you remember) and rerun.
- Propose a better set of limits for this book and justify each number in one line.

**Check yourself**
- Why are delta limits checked on absolute values?
- Why is basis VaR not added to total VaR?

---

## Phase 9: Report and dashboard (about 3 hours)

**Read**: `riskengine/reporting/report.py` (especially `commentary`), the template, `dashboard/app.py`.

**Do it yourself**
- Rewrite the commentary function so it sounds like *you*. A head of market risk wants three things:
  what changed, why, and whether anything needs action.
- Add one chart or table to the report that you think is missing.

---

## Phase 10: Write-up and interview preparation (about 2.5 hours)

- Write a one-page summary of the project in your own words for your CV / LinkedIn.
- Rehearse a five-minute walkthrough: business, data, curve model, VaR methods, backtest, one finding.
- Prepare answers to the questions below.

**Interview questions this project prepares you for**
1. Walk me through how you would explain a €5m loss to a trader.
2. Historical or parametric VaR for an energy book, and why?
3. Your backtest shows 7 exceptions in 250 days. What do you do?
4. What is basis risk? Give an example from your book.
5. How would you add options to this engine, and what changes in VaR?
6. Why is square-root-of-time scaling questionable for energy?
7. What are the main weaknesses of your forward curve model?
8. How would you set limits for a new desk?
9. What controls would you put around the daily P&L process?
10. What does "unexplained P&L" tell you, and when should it worry you?

---

## Making it your own

The test of ownership is simple: could you rebuild it without this repository? To get there:

- Rebuild at least three modules from a blank file (suggested: `attribution.py`, `var.py`,
  `backtest.py`) using only the methodology document, then diff against the original.
- Change the book: add a trade type (for example a gas storage position or a peak power product).
- Extend one limitation from methodology section 16 (filtered historical simulation is a
  good, contained extension).
- Commit as you go with your own commit messages, so the history shows how the project grew.
