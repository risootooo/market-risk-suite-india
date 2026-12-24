"""Faithful replicas of the three project SPECS from an anonymized market-risk
resume (B.Com / FRM-candidate), rebuilt with our own implementation and data.
His reported numbers are quoted for comparison only — never claimed as ours.

Replica 1: 7-asset NSE portfolio, Rs 10 lakh, 1,233 trading days (2021-2026),
  Historical/Parametric/Monte Carlo 10-day 99% VaR/ES + 1-day rolling-250
  Kupiec backtest. Our assets: INFY, TCS, WIPRO, HCLTECH, TECHM, NIFTY,
  BANKNIFTY (equal weight; his weights/assets undisclosed), Yahoo EOD closes.
Replica 2: G-Sec par curve, 9 tenors 1Y-30Y, duration/convexity/DV01,
  3Y 6% bond at 5% YTM validation, 10Y 6 parallel shocks to +/-200bp,
  exact vs duration vs duration+convexity. Our curve: observed Dec-2026
  yields (../data/gsec_curve.csv) fitted NSS, par yields read off the fit.
Replica 3: RELIANCE spot 1,284.70, 18% vol, 11 synthetic strikes, Newton-
  Raphson IV; NIFTY spot 25,921.80, +/-10% band, T=0.0027 Greeks curves.
  (His snapshot inputs, labelled as such.)"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import var_es as V, fixed_income as F, options_greeks as O

HERE = Path(__file__).parent; OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
R = {}

# ---- Replica 1: 7-asset VaR/ES ----
closes = pd.read_csv(HERE / "data_7asset_nse.csv", index_col=0, parse_dates=True)
rets = np.log(closes / closes.shift(1)).dropna()
w = np.full(7, 1 / 7); port = rets.values @ w; book = 1_000_000
ann_vol = float(port.std(ddof=1) * np.sqrt(252) * 100)
methods = {}
for name, fn in [("historical", lambda a: V.historical(port, a)),
                 ("parametric_normal", lambda a: V.parametric(port, a, "normal")),
                 ("monte_carlo_gaussian", None), ("monte_carlo_t5", lambda a: V.monte_carlo(port, a))]:
    if fn is None:  # his MC behaved Gaussian (same exceptions as parametric)
        rng = np.random.default_rng(7)
        sim = port.mean() + port.std(ddof=1) * rng.standard_normal(200_000)
        v1, e1 = V.var_es_from_losses(-sim, 0.99)
    else:
        v1, e1 = fn(0.99)
    methods[name] = {"var99_1d_pct": v1 * 100, "es99_1d_pct": e1 * 100,
                     "var99_10d_sqrt10_inr": v1 * np.sqrt(10) * book,
                     "es99_10d_sqrt10_inr": e1 * np.sqrt(10) * book}
# 10-day overlapping historical (no sqrt scaling) for contrast
ten = np.convolve(port, np.ones(10), mode="valid")
hv10, he10 = V.var_es_from_losses(-ten, 0.99)
backtests = [V.rolling_backtest(port, 250, 0.99, m) for m in ("historical", "parametric", "ewma")]
R["replica1_var_es"] = {
    "assets": list(closes.columns), "weights": "equal (his undisclosed)",
    "n_days": int(len(closes)), "start": str(closes.index.min().date()),
    "end": str(closes.index.max().date()), "ann_vol_pct": ann_vol,
    "book_inr": book, "methods": methods,
    "historical_10d_overlapping": {"var99_inr": hv10 * book, "es99_inr": he10 * book,
                                   "n_windows": int(len(ten))},
    "backtests_1d_rolling250": backtests,
    "his_reported": {"n_days": 1233, "ann_vol_pct": 11.66, "peak_var_inr": 49684,
                     "peak_es_inr": 57905, "historical_exceptions": 12,
                     "historical_kupiec_p": 0.499, "parametric_mc_exceptions": 18,
                     "parametric_mc_kupiec_p": 0.019}}
pd.DataFrame(methods).T.to_csv(OUT / "replica1_methods.csv")
pd.DataFrame(backtests).to_csv(OUT / "replica1_backtests.csv", index=False)

# ---- Replica 2: G-Sec par curve ----
params, fitted, rmse = F.fit_nss()
tenors9 = np.array([1, 2, 3, 5, 7, 10, 15, 20, 30], float)
par = F.nss(tenors9, *params)
# validation bond: 3Y 6% coupon at 5% YTM, semiannual
times, cf = F.cashflows(3, 0.06)
price_3y = float(np.sum(cf / (1 + 0.05 / 2) ** (2 * times)))
bonds = {}
for mat, cpn in [(5, 0.0653), (10, 0.0721), (30, 0.0763)]:
    bonds[f"{mat}Y"] = F.risk_measures(mat, cpn, params)
shocks = {}
base = F.risk_measures(10, 0.0721, params)
for bp in (-200, -100, -50, 50, 100, 200):
    dy = bp / 10_000
    exact = F.price_on_curve(10, 0.0721, params, lambda t: np.full_like(t, dy)) - base["price"]
    dur = -base["modified"] * base["price"] * dy
    dc = dur + 0.5 * base["convexity"] * base["price"] * dy**2
    shocks[f"{bp:+d}bp"] = {"exact": exact, "duration_approx": dur,
                            "duration_convexity_approx": dc,
                            "duration_error": dur - exact, "dur_conv_error": dc - exact}
R["replica2_gsec"] = {
    "curve_source": "observed G-Sec/T-bill yields 21-24 Dec 2026, NSS fit",
    "fit_rmse_bp": rmse, "tenors_9": tenors9.tolist(),
    "par_yields_pct": (par * 100).tolist(),
    "validation_3y_6pct_at_5ytm": {"our_price": price_3y, "his_reported": 102.72,
                                   "abs_diff": abs(price_3y - 102.72)},
    "bonds": bonds, "shocks_10y_6_parallel": shocks,
    "his_reported": {"tenors": "9 (1Y-30Y)", "data": "10y RBI yields",
                     "benchmark_10y_yield_nov2026_pct": 7.3398}}
pd.DataFrame({"tenor": tenors9, "par_yield_pct": par * 100}).to_csv(
    OUT / "replica2_par_curve.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(tenors9, par * 100, marker="o", label="Par curve (NSS fit to observed Dec-2026 yields)")
ax.scatter(F.TENORS, F.YIELDS * 100, color="crimson", label="Observed points")
ax.set_xlabel("Tenor (years)"); ax.set_ylabel("Yield %")
ax.set_title("Replica 2: G-Sec par curve, 9 tenors"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "replica2_curve.png", dpi=150); plt.close(fig)

# ---- Replica 3: Reliance IV + NIFTY Greeks ----
S_rel, sig_rel, T_rel, r = 1284.70, 0.18, 30 / 365, 0.065
strikes = np.round(S_rel * np.linspace(0.85, 1.15, 11) / 10) * 10
chain = []
for K in strikes:
    price = O.bsm_price(S_rel, K, T_rel, r, sig_rel, "call")
    iv, iters, meth = O.implied_vol(price, S_rel, K, T_rel, r, "call")
    chain.append({"strike": float(K), "call_price": price, "iv_recovered": iv,
                  "iv_error": abs(iv - sig_rel), "iters": iters, "method": meth})
S_nif, T_1d = 25921.80, 0.0027
spots = np.linspace(0.9 * S_nif, 1.1 * S_nif, 401)
greek_curves = {g: [O.greeks(s, S_nif, T_1d, r, 0.12)[g] for s in spots]
                for g in ("delta", "gamma", "vega_per_volpt", "theta_per_day")}
atm = O.greeks(S_nif, S_nif, T_1d, r, 0.12)
R["replica3_options"] = {
    "reliance": {"spot_his_snapshot": S_rel, "vol": sig_rel, "strikes_11": strikes.tolist(),
                 "max_iv_error": float(max(c["iv_error"] for c in chain)), "chain": chain},
    "nifty": {"spot_his_snapshot": S_nif, "T": T_1d, "band_pct": 10,
              "atm_greeks": atm,
              "gamma_atm": atm["gamma"], "theta_atm_per_day": atm["theta_per_day"]},
    "his_reported": {"iv_tolerance": 1e-5, "max_iterations": 100,
                     "snapshot_date": "15 Dec 2026"}}
pd.DataFrame(chain).to_csv(OUT / "replica3_reliance_chain.csv", index=False)
fig, axes = plt.subplots(2, 2, figsize=(9, 6))
for ax, g in zip(axes.flat, greek_curves):
    ax.plot(spots, greek_curves[g]); ax.set_title(g); ax.set_xlabel("NIFTY spot")
fig.suptitle("Replica 3: NIFTY Greeks, +/-10% band, T=0.0027 (1 day)")
fig.tight_layout(); fig.savefig(OUT / "replica3_greeks.png", dpi=150); plt.close(fig)

(OUT / "replicas_results.json").write_text(json.dumps(R, indent=2))
print(json.dumps({
    "r1_days": R["replica1_var_es"]["n_days"], "r1_ann_vol": round(ann_vol, 2),
    "r1_methods_10d_inr": {k: [round(v["var99_10d_sqrt10_inr"]), round(v["es99_10d_sqrt10_inr"])]
                           for k, v in methods.items()},
    "r1_hist10d_overlap_inr": [round(hv10 * book), round(he10 * book)],
    "r1_backtests": backtests,
    "r2_rmse_bp": round(rmse, 2), "r2_par_pct": [round(x, 3) for x in par * 100],
    "r2_validation_price": round(price_3y, 4),
    "r3_max_iv_err": R["replica3_options"]["reliance"]["max_iv_error"],
    "r3_atm_gamma": atm["gamma"], "r3_atm_theta_day": atm["theta_per_day"]}, indent=2))
