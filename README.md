![Market Risk Suite — India](assets/banner.png)

# Market Risk Suite — India

**Market risk, measured on Indian data.** Three connected engines —
**VaR / Expected Shortfall**, **India G-Sec fixed-income risk**, and
**options Greeks / implied volatility** — built to the standard a risk desk
actually backtests against. Every headline number is reproducible from this
repo, and every model that fails is reported failing.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-35%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)
![Data](https://img.shields.io/badge/data-real%20NSE%20%2B%20observed%20G--Sec-teal)

| 📉 VaR / ES | 🏛️ G-Sec fixed income | 🎯 Options Greeks |
|---|---|---|
| 8 estimators incl. weighted HS + GARCH-FHS, FRTB ES97.5, Kupiec + Christoffersen backtests, Basel traffic light, component ES | NSS curve on observed yields, duration / convexity / DV01, key-rate DV01, exact-repricing shocks, hedge sizing | BSM + 1st/2nd-order Greeks, hybrid Newton–bisection IV, parity checks, delta-hedge simulation |
| **Gaussian rejected: 49 exceptions vs 26.7 expected** | **10Y DV01 ₹6,946/bp per ₹1 crore** | **IV round-trip error 3.4e-11** |

Plus: **stress replay + EVT tail + regime split** (`src/stress_evt.py`),
**faithful replicas** of three anonymized-resume project specs (`replicas/`),
a **dashboard**, and a **CLI that writes a risk report for any portfolio CSV**:

```bash
python -m src.cli --csv prices.csv --weights 0.7,0.3 --book 1000000 --out report.html
python run_all.py                 # full suite
python replicas/run_replicas.py   # the three replicas
python -m pytest tests -q         # 35 tests
```

```mermaid
flowchart LR
    D[Real data<br/>NSE closes · observed G-Sec yields] --> V[VaR/ES engine<br/>8 estimators]
    D --> F[G-Sec engine<br/>NSS curve]
    O[Options engine<br/>Greeks · IV · hedging] --> R[results.json · charts · dashboard]
    V --> R
    F --> R
    V --> B[Backtests<br/>Kupiec · Christoffersen · Basel]
    B --> R
```

## Headline results (demo run, `python run_all.py`)

| Engine | Result |
|---|---|
| VaR/ES | **Real NSE data**: NIFTY 70% + BANKNIFTY 30%, 2,916 trading days (2015–2026), 17.4% annualised vol. 8 estimators; 99% VaR 2.26% (age-weighted HS) to 3.38% (GARCH-FHS) on a ₹10 lakh book (₹22,593–₹33,781). Rolling 250-day backtests over 2,666 out-of-sample days **reject all three simple methods** (Historical 39 exceptions vs 26.7 expected, Kupiec p=0.025; Gaussian 49, p<0.001) but **not the weighted-HS fixes**: age-weighted (λ=0.99) 29 exceptions, Kupiec p=0.65, Christoffersen p=0.32; volatility-weighted 33, p=0.23/0.43 — all still Basel **yellow** (6–9 exceptions in last 250) |
| Fixed income | Nelson–Siegel–Svensson fit to **observed G-Sec/T-bill yields, 21–29 Dec 2026** (10Y benchmark 7.21% 2036 closing at 7.2621% on 29 Dec; source per point in `data/gsec_curve.csv`), fit **RMSE 7.3 bp**; 10Y bond modified duration **7.00**, convexity **62.9**, DV01 **₹6,946/bp per ₹1 crore face**; key-rate DV01 sums to parallel DV01 (0.0693 vs 0.0695 per 100) |
| Options | BSM + 1st/2nd-order Greeks (delta, gamma, vega, theta, rho, vanna, vomma, charm, color); hybrid Newton–bisection IV solver, max round-trip error **3.4e-11**; max put–call parity residual **2.7e-12** across a 15-option chain (7/30/90d × 90–110% strikes) |

Charts and full tables land in `results/` (`results.json`, CSVs, PNGs).

## What's inside

### 1. `src/var_es.py` — VaR & Expected Shortfall
- Historical, parametric Normal **and Student-t**, EWMA (λ=0.94), Monte Carlo,
  and **GARCH(1,1) filtered historical simulation** (MLE fit; standardised
  residuals rescaled by next-day volatility — keeps fat tails, updates scale).
- **Weighted HS (the fix plain HS needed):** Boudoukh–Richardson–Whitelaw
  age weighting (λ=0.99; effective sample 169 of each 250-day window) cuts
  backtest exceptions **39 → 29** vs 26.7 expected and un-rejects the model
  (Kupiec p 0.025 → 0.65, clustering p 0.02 → 0.32); Hull–White volatility
  weighting (past returns rescaled to today's EWMA vol) gives 33 exceptions
  and the best ES score below. Decay sensitivity is reported, not hidden
  (`results/age_weighted_hs_sensitivity.csv`): λ=0.98 over-discounts history
  (ESS 98/window) and fails again with 40 exceptions, λ=0.995 gives 32.
  Full-sample VaR99: age-weighted **2.26%** (recent regime is calmer than the
  2015–26 average), vol-weighted **3.14%** (today's vol above its history).
- **FRTB lens:** 97.5% ES reported beside 99% VaR, the Basel internal-models
  capital metric.
- Backtesting done properly: **Kupiec** (exception count) *and*
  **Christoffersen** (exception clustering) — a model can pass the first and
  fail the second, which is exactly when it matters.
- **ES backtested too (Acerbi–Székely Z1/Z2, 97.5% FRTB lens):** rolling
  250-day out-of-sample over 2,666 days, every simple method's ES ran low —
  Z2 = **+0.39 (Historical), +0.59 (Gaussian), +0.61 (EWMA)** vs 0 for a
  correct forecast (86/85/95 exceptions vs 66.7 expected; Z1 severity
  +0.08/+0.25/+0.13). Weighting helps here too: **vol-weighted Z2 +0.16**
  (74 exceptions, Z1 +0.04) and age-weighted +0.30 (83) — still low, but
  the least wrong ES in the suite; Gaussian tail severity worst.
- Basel traffic-light zone, and **component ES** (Euler allocation, sums to
  portfolio ES — enforced by test).

### 2. `src/fixed_income.py` — G-Sec curve & bond risk
- **Nelson–Siegel–Svensson** curve fit (multi-start), bonds priced off the
  curve by exact cash-flow discounting.
- Macaulay/modified duration, convexity, DV01 — plus **key-rate DV01**
  (triangular node bumps), because parallel DV01 hides curve-twist risk.
- Shocks by **exact repricing**: parallel ±100/+200 bp, steepener, flattener,
  butterfly — each compared against duration-only and duration+convexity
  approximations so the approximation error is measured, not assumed.
- DV01 hedge sizing (₹1 crore 10Y → ₹1.70 crore face 5Y), with the residual
  key-rate profile stated.
- **Implied forwards (fitted curve, semiannual spot convention):** segment
  forwards rise 6.75% (0-1y) → **7.71% (5y5y)** → 7.76% (15-30y), every
  segment above the spot yield at its end — the upward observed curve
  prices higher future rates, it does not forecast them. 10y10y **7.76%**
  vs 10Y spot fitted 7.40%. Exact DF identity enforced by test
  (`results/implied_forwards.csv`); implied by the NSS fit, not traded quotes.
- **Carry + roll-down + breakeven (1y, static observed curve):** 10Y carry
  **7.27%** + roll-down **0.27%** = **7.54%** total if the curve is unchanged
  (coupons at face value, no reinvestment); a parallel rise of **+121 bp**
  at the horizon wipes it out. The cushion shrinks with duration — 5Y
  breakeven **+222 bp**, 30Y only **+69 bp** — same carry, far less room
  for yields to rise.

### 3. `src/options_greeks.py` — Greeks, IV, hedging
- BSM price and Greeks with explicit units (vega per vol point, theta per day).
- **Hybrid IV solver:** no-arbitrage bounds first (impossible prices return
  NaN, never a fantasy IV), Newton steps with bisection fallback for
  deep-OTM / near-expiry options where vega → 0.
- Vol-smile construction, **full-revaluation scenario P&L** vs
  delta-gamma-vega-theta approximation (error quantified), and a
  **delta-hedging simulation**: short ATM option hedged daily — mean P&L ≈ 0
  when realised vol = implied, losses when realised (18%) > implied (12%),
  which is the gamma/theta tradeoff in numbers.
- **Charm + color (overnight hedge drift, spot/vol unchanged):** an ATM
  hedge set today is stale tomorrow even with no market move — charm
  **−0.00237/day at 7d** (delta 0.5332 → 0.5307 exact next day) vs
  −0.00113/day at 30d and −0.00063/day at 90d, while gamma grows
  **+8.07% overnight at 7d** (+1.76% at 30d, +0.61% at 90d, exact
  repricing; linear color prediction stated beside it in
  `results.json`). Scenario spot/vol, labelled as such.

## Honest limits — read before quoting numbers

- VaR runs on **real NIFTY/BANKNIFTY daily closes** (`data/nse_index_closes.csv`,
  Yahoo Finance EOD via [nifty-research-desk](https://github.com/risootooo/nifty-research-desk),
  2015-01-02 to 2026-11-09). Index closes are not tradable prices and ignore
  costs/liquidity. The companion engine is
  [var-risk-engine](https://github.com/risootooo/var-risk-engine)
  (4,988 trading days, 13 estimators, GARCH-FHS Basel green on a global book).
- G-Sec curve points are **observed yields from 21–29 Dec 2026** with mixed
  observation dates (T-bill auctions 21/23 Dec, gilt closes 29 Dec) — stated per point in `data/gsec_curve.csv`, not hidden. NSS
  smoothing leaves a 7.3 bp RMSE; residuals are in `results/results.json`.
- Option spot (25,000) is a **scenario input**, not a market quote. The
  real-chain companion is [greeks-lab](https://github.com/risootooo/greeks-lab)
  (actual NSE bhavcopy, IV smile, dealer GEX, parity diagnostics).
- Educational research software — **not investment advice**.

## Run it

```bash
pip install numpy pandas scipy matplotlib pytest
python run_all.py            # writes results/ (json, csv, charts)
python -m pytest tests -q    # 35 tests
```

Tests enforce: ES ≥ VaR for every method, FRTB ES97.5 ≈ VaR99 under normality,
Kupiec rejecting a bad model, Christoffersen detecting clustered exceptions,
component ES summing to portfolio ES, age-weighted HS recovering plain HS as λ→1 and reacting to loss recency (plain HS cannot), vol-weighted HS lifting VaR in a stressed current regime, carry+roll-down decomposition and breakeven repricing to zero, forward-rate DF identity and forwards above spot on the upward curve, Acerbi–Székely Z1/Z2 = 0 on a perfect ES forecast and +1 when ES is halved, NSS fit tightness, duration+convexity
beating duration-only at +200 bp, key-rate DV01 summing to parallel DV01,
put–call parity, IV round-trips and no-arb bounds, Greeks vs finite
differences, charm/color vs finite differences (call and put, q≠0),
hedge-drift prediction vs exact next-day Greeks, EVT threshold-stability identities (VaR99 = threshold at q=0.99, beta* = beta - xi*u), G-Sec CSV yields matching
the fitted code yields with date/source per point, gamma sharpening near
expiry, and delta-hedge P&L ≈ 0 when realised vol equals implied.

## Advanced (`src/advanced.py`) + virtual certificate
Cornish-Fisher VaR **5.94%** — the expansion *breaks* at excess kurtosis 20.3
(skew -1.32), overshooting Historical 2.83% by 2.1x: reported as a failure,
not hidden. Liquidity-adjusted VaR 2.86% (5bp spread); incremental VaR:
removing NIFTY *raises* VaR (incremental -0.81%), BANKNIFTY adds +0.14%;
marginal/component VaR NIFTY 3.05% + BANKNIFTY 1.71%; overlapping 10-day
VaR 8.19% vs sqrt-10 scaled 8.95% (ratio 0.91 — sqrt-of-time overstates here).
`python -m src.certificate --name "Your Name"` issues a virtual project
certificate stamped with the verified headline numbers (showcase only,
not an accredited qualification — stated on its face).

## Stress, EVT tail, regimes (`src/stress_evt.py`)
On the real NSE book: worst day **-15.23% (23 Mar 2020)**; Covid crash window
19 Feb-23 Mar 2020 cumulative **-39.1%**; peaks-over-threshold GPD tail
xi=0.29 (fat tail), 99% VaR 3.07% / ES 4.75%, 99.5% VaR 3.99% / ES 6.04%.
**Threshold-stability diagnostic:** refitting the GPD at threshold quantiles
0.90-0.99 (`results/evt_threshold_stability.csv`), VaR99 moves only
**2.83-3.09%** (0.26pp range) — the headline is not an artefact of the
arbitrary 95% threshold — but xi drifts **0.27 to 0.57** as exceedances thin
from 292 to 59, so ES99 (4.69-5.21%) is honestly less pinned down than VaR.
Regime split VaR99 calm 1.90% vs stressed 4.11% — a single unconditional VaR
number hides a 2.2x regime gap. `results/dashboard.html` summarises the run.

## Replicas (`replicas/`)
Faithful rebuilds of three anonymized-resume project specs (7-asset NSE
VaR/ES over exactly 1,233 days / 982 backtest windows; 9-tenor G-Sec par
curve with the 3Y 6%-at-5% validation bond at Rs 102.754 vs Rs 102.72
reported; Reliance 11-strike IV + NIFTY 1-day Greeks) — his numbers quoted
for comparison, never claimed. See `replicas/README.md`.

## Companion repos

- [var-risk-engine](https://github.com/risootooo/var-risk-engine) — real-data VaR/ES, 19 years
- [greeks-lab](https://github.com/risootooo/greeks-lab) — real NSE option chain analytics
- [rates-lab](https://github.com/risootooo/rates-lab) — US curve bootstrapping, PCA, swaptions

MIT License.
