# Replicas — the three project specs, rebuilt

Faithful rebuilds of the three project specifications from an anonymized
market-risk resume, with our own implementation and data. His reported
numbers are quoted for comparison only, never claimed as ours.
Run: `python replicas/run_replicas.py` → `replicas/results/`.

## Replica 1 — 7-asset NSE VaR/ES (Rs 10 lakh)
Our book: INFY, TCS, WIPRO, HCLTECH, TECHM, NIFTY, BANKNIFTY, equal weight
(his assets/weights undisclosed), Yahoo EOD closes, **1,233 trading days,
2021-11-04 to 2026-11-03** — the same day count he reported. Annualised vol
**18.0%** vs his 11.66% (asset choice drives this: ours is IT-heavy).
10-day 99% VaR/ES (sqrt-10 scaling): Historical **Rs 104,551 / Rs 122,031**;
Gaussian parametric Rs 83,431 / Rs 95,571; Gaussian Monte Carlo nearly
identical (Rs 83,559) — reproducing his pattern where parametric and MC fail
together; Student-t MC Rs 92,253 / Rs 121,987. Overlapping 10-day historical
(no sqrt scaling): Rs 97,143 / Rs 106,155.
1-day rolling-250 backtest, **982 windows** (same as his): Historical
16 exceptions vs 9.8 expected (Kupiec p=0.069), parametric 20 (p=0.004,
rejected), EWMA 22 (p<0.001, rejected); Basel yellow. His: Historical 12
(p=0.499, passed), parametric/MC 18 (p=0.019, rejected). Same conclusion,
stronger rejection on our book: normality understates the Indian tail.

## Replica 2 — G-Sec par curve, 9 tenors
Observed G-Sec/T-bill yields 21–24 Dec 2026 (source per point in
`../data/gsec_curve.csv`), NSS fit RMSE 7.1 bp. Par yields 1Y–30Y:
6.77, 6.79, 6.86, 7.05, 7.21, 7.36, 7.49, 7.55, 7.62%.
Validation bond (3Y, 6% coupon, 5% YTM, semiannual): **Rs 102.754** vs his
reported Rs 102.72 — 3.4 paise apart, a compounding/day-count convention
difference, stated not hidden. 10Y duration/convexity/DV01 and 6 parallel
shocks (±50/100/200 bp) with exact vs duration vs duration+convexity errors
in `results/replicas_results.json`.

## Replica 3 — Reliance IV + NIFTY Greeks
His snapshot inputs: RELIANCE spot 1,284.70, 18% vol, 11 synthetic strikes —
IV round-trip max error **6.1e-14** (his tolerance 1e-5). NIFTY spot
25,921.80, ±10% band, T=0.0027: ATM gamma 0.002467, theta **−Rs 35.05/day**
per unit — the near-expiry gamma/theta instability he highlighted, in numbers.
