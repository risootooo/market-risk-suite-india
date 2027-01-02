"""Run all three engines, write results/results.json + CSVs + charts.
G-Sec curve = observed yields 21-29 Dec 2026. VaR demo data is seeded
synthetic until real prices are loaded; option spot is a scenario input."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent / "src"))
import var_es as V, fixed_income as F, options_greeks as O, stress_evt as SE, advanced as ADV

OUT = Path(__file__).parent / "results"; OUT.mkdir(exist_ok=True)
R = {}

# ---- 1. VaR / ES (REAL NSE index data, Rs 10 lakh book) ----
# NIFTY + BANKNIFTY daily closes 2015-2026 (Yahoo Finance EOD, via
# risootooo/nifty-research-desk). 70/30 portfolio.
closes = pd.read_csv(Path(__file__).parent / "data" / "nse_index_closes.csv",
                     index_col=0, parse_dates=True)
Rr = np.log(closes / closes.shift(1)).dropna().values
w = np.array([0.70, 0.30])
port = Rr @ w; book = 1_000_000
methods = {}
for name, fn in [("historical", lambda a: V.historical(port, a)),
                 ("parametric_normal", lambda a: V.parametric(port, a, "normal")),
                 ("parametric_student_t", lambda a: V.parametric(port, a, "t")),
                 ("ewma_0.94", lambda a: V.ewma_var_es(port, a)),
                 ("monte_carlo_t5", lambda a: V.monte_carlo(port, a)),
                 ("age_weighted_hs_0.99", lambda a: V.age_weighted_var_es(port, a, 0.99)),
                 ("vol_weighted_hs_0.94", lambda a: V.volatility_weighted_var_es(port, a, 0.94))]:
    v99, e99 = fn(0.99); v975, e975 = fn(0.975)
    methods[name] = {"var99_pct": v99*100, "es99_pct": e99*100,
                     "var975_pct": v975*100, "es975_frtb_pct": e975*100,
                     "var99_inr": v99*book, "es975_inr": e975*book}
fv, fe, ginfo = V.garch_fhs(port, 0.99); fv2, fe2, _ = V.garch_fhs(port, 0.975)
methods["garch_fhs"] = {"var99_pct": fv*100, "es99_pct": fe*100, "var975_pct": fv2*100,
                        "es975_frtb_pct": fe2*100, "var99_inr": fv*book, "es975_inr": fe2*book}
_bt_methods = ("historical", "parametric", "ewma", "age_weighted", "vol_weighted")
backtests = [V.rolling_backtest(port, 250, 0.99, m) for m in _bt_methods]
es_backtests = [V.rolling_es_backtest(port, 250, 0.975, m) for m in _bt_methods]
# Age-weight decay sensitivity, reported so lam=0.99 is not a cherry-pick:
# faster decay (0.98) throws away too much tail history and fails again.
age_lambda_sensitivity = []
for lam in (0.98, 0.99, 0.995):
    bt = V.rolling_backtest(port, 250, 0.99, "age_weighted") if lam == 0.99 else None
    if bt is None:
        exc = np.array([1 if -port[t] > V.age_weighted_var_es(port[t-250:t], 0.99, lam)[0]
                        else 0 for t in range(250, len(port))])
        _, kp = V.kupiec(int(exc.sum()), len(exc), 0.99)
        bt = {"exceptions": int(exc.sum()), "kupiec_p": kp,
              "last250_exceptions": int(exc[-250:].sum())}
    age_lambda_sensitivity.append(
        {"lam": lam, "ess_full_sample": V.effective_sample_size(V.age_weights(len(port), lam)),
         "ess_window250": V.effective_sample_size(V.age_weights(250, lam)),
         "exceptions": bt["exceptions"], "kupiec_p": bt["kupiec_p"],
         "last250_exceptions": bt["last250_exceptions"]})
cvar, ces, comp = V.component_es(Rr, w, 0.975)
R["var_es"] = {"data": "REAL NSE index closes (NIFTY 70% + BANKNIFTY 30%), Yahoo EOD via nifty-research-desk, " + str(closes.index.min().date()) + " to " + str(closes.index.max().date()),
               "n_days": len(port), "ann_vol_pct": float(port.std(ddof=1)*np.sqrt(252)*100),
               "book_inr": book, "methods": methods, "garch": ginfo,
               "backtests_99_rolling250": backtests,
               "es_backtests_975_rolling250": es_backtests,
               "age_lambda_sensitivity": age_lambda_sensitivity,
               "component_es975_pct": (comp*100).tolist(),
               "component_es_sum_check_pct": float(comp.sum()*100), "es975_pct": ces*100}
pd.DataFrame(methods).T.to_csv(OUT / "var_es_methods.csv")
pd.DataFrame(backtests).to_csv(OUT / "var_es_backtests.csv", index=False)
pd.DataFrame(es_backtests).to_csv(OUT / "es_backtests.csv", index=False)
pd.DataFrame(age_lambda_sensitivity).to_csv(OUT / "age_weighted_hs_sensitivity.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(-port*100, bins=80, color="#33526e"); ax.axvline(methods["historical"]["var99_pct"], color="crimson", label="HS VaR99")
ax.axvline(methods["garch_fhs"]["es975_frtb_pct"], color="darkorange", label="GARCH-FHS ES97.5 (FRTB)")
ax.set_xlabel("Daily loss %"); ax.set_title("NIFTY/BANKNIFTY portfolio loss distribution — VaR vs ES"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "chart_var_es.png", dpi=150); plt.close(fig)

# ---- 2. Fixed income (illustrative G-Sec curve) ----
params, fitted, rmse = F.fit_nss()
bonds = {"5Y_6.53_2031": (5, 0.0653), "10Y_7.21_2036": (10, 0.0721), "30Y_7.63_2056": (30, 0.0763)}
fi = {"curve": "OBSERVED G-Sec/T-bill yields 21-29 Dec 2026 (data/gsec_curve.csv, source per point)",
      "nss_params": params.tolist(), "fit_rmse_bp": rmse,
      "tenors": F.TENORS.tolist(), "input_yields_pct": (F.YIELDS*100).tolist(),
      "fitted_yields_pct": (fitted*100).tolist(), "bonds": {}, "shocks_10y": {}}
for name, (mat, cpn) in bonds.items():
    rm = F.risk_measures(mat, cpn, params); kr = F.key_rate_dv01(mat, cpn, params)
    fi["bonds"][name] = {**rm, "key_rate_dv01": kr, "key_rate_sum": float(sum(kr.values()))}
mat, cpn = bonds["10Y_7.21_2036"]; base = F.risk_measures(mat, cpn, params)
for sname, shock in F.SHOCKS.items():
    exact = F.price_on_curve(mat, cpn, params, shock) - base["price"]
    dy = float(shock(np.array([10.0]))[0])
    dur_approx = -base["modified"] * base["price"] * dy
    dc_approx = dur_approx + 0.5 * base["convexity"] * base["price"] * dy**2
    fi["shocks_10y"][sname] = {"exact_pnl_per100": exact, "duration_approx": dur_approx,
                               "duration_convexity_approx": dc_approx,
                               "duration_error": dur_approx - exact,
                               "dur_conv_error": dc_approx - exact}
# DV01 hedge: Rs 1 crore face 10Y hedged with 5Y
face = 10_000_000
dv01_10 = fi["bonds"]["10Y_7.21_2036"]["dv01_per100"] * face / 100
dv01_5_per100 = fi["bonds"]["5Y_6.53_2031"]["dv01_per100"]
fi["implied_forwards"] = F.implied_forwards(params)
fi["carry_rolldown_1y_static_curve"] = {
    name: F.carry_rolldown(mat, cpn, params) for name, (mat, cpn) in bonds.items()}
fi["hedge"] = {"position": "long Rs 1 crore face 10Y", "dv01_inr_per_bp": dv01_10,
               "hedge_5y_face_inr": dv01_10 / dv01_5_per100 * 100,
               "note": "DV01-neutral only; key-rate profile shows residual curve (twist) risk"}
R["fixed_income"] = fi
pd.DataFrame(fi["bonds"]).T.drop(columns=["key_rate_dv01"]).to_csv(OUT / "fixed_income_bonds.csv")
pd.DataFrame(fi["implied_forwards"]["segments"]).to_csv(OUT / "implied_forwards.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 4))
tt = np.linspace(0.25, 30, 200)
ax.plot(tt, F.nss(tt, *params)*100, label="NSS fit (spot)"); ax.scatter(F.TENORS, F.YIELDS*100, color="crimson", label="Observed yields 21-29 Dec 2026")
_seg = fi["implied_forwards"]["segments"]
ax.step([r["start_years"] for r in _seg] + [_seg[-1]["end_years"]],
        [r["forward_pct"] for r in _seg] + [_seg[-1]["forward_pct"]],
        where="post", color="darkorange", label="Implied forward (segment)")
ax.set_xlabel("Tenor (years)"); ax.set_ylabel("Yield %"); ax.set_title(f"India G-Sec curve (observed Dec 2026), NSS fit RMSE {rmse:.2f} bp"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "chart_yield_curve.png", dpi=150); plt.close(fig)

# ---- 3. Options (scenario spot, not live) ----
S, r = 25000.0, 0.065
opt = {"inputs": "SCENARIO inputs: spot 25,000, r 6.5%, smile vol; not live market quotes", "chain": []}
max_parity = 0.0; iv_errors = []
for days in (7, 30, 90):
    for krel in (0.90, 0.95, 1.00, 1.05, 1.10):
        K, T = S * krel, days / 365; sig = float(O.smile_vol(krel))
        g = O.greeks(S, K, T, r, sig, "call")
        put = O.bsm_price(S, K, T, r, sig, "put")
        max_parity = max(max_parity, abs(O.parity_residual(S, K, T, r, g["price"], put)))
        iv, iters, meth = O.implied_vol(g["price"], S, K, T, r, "call")
        iv_errors.append(abs(iv - sig))
        opt["chain"].append({"days": days, "strike": K, "sigma": sig, **g,
                             "iv_recovered": iv, "iv_iters": iters, "iv_method": meth})
opt["max_parity_residual"] = max_parity
opt["max_iv_roundtrip_error"] = float(max(iv_errors))
opt["scenario_30d_atm_call"] = O.scenario_pnl(S, S, 30/365, r, float(O.smile_vol(1.0)))
opt["delta_hedge_realised_eq_implied"] = O.delta_hedge_sim()
opt["delta_hedge_realised_18_vs_implied_12"] = O.delta_hedge_sim(realised_vol=0.18)
# Overnight hedge drift (charm/color), ATM scenario spot/vol, no market move
opt["hedge_drift_atm_1d"] = {f"{d}d": O.hedge_drift(S, S, d/365, r, 0.12)
                             for d in (7, 30, 90)}
R["options"] = opt
pd.DataFrame(opt["chain"]).to_csv(OUT / "options_chain.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
spots = np.linspace(0.85*S, 1.15*S, 200)
for days in (7, 30, 90):
    gam = [O.greeks(s, S, days/365, r, 0.12)["gamma"] for s in spots]
    axes[0].plot(spots, gam, label=f"{days}d")
axes[0].set_title("Gamma peaks at strike, sharpens near expiry"); axes[0].legend(); axes[0].set_xlabel("Spot")
krels = np.linspace(0.85, 1.15, 100)
axes[1].plot(krels*100, O.smile_vol(krels)*100); axes[1].set_title("Illustrative IV smile (skew)")
axes[1].set_xlabel("Strike / spot %"); axes[1].set_ylabel("IV %")
fig.tight_layout(); fig.savefig(OUT / "chart_options.png", dpi=150); plt.close(fig)

# ---- 4. Stress, EVT tail, regimes (on the real NSE book) ----
dates = closes.index[1:]
R["stress_evt"] = {
    "worst_10_days": SE.worst_days(port, dates),
    "covid_crash": SE.window_loss(port, dates, "2020-02-19", "2020-03-23"),
    "gpd_tail_99": SE.gpd_tail_var_es(port, 0.99),
    "gpd_tail_995": SE.gpd_tail_var_es(port, 0.995),
    "evt_threshold_stability": SE.evt_threshold_stability(port),
    "regimes": SE.regime_split(port)}
pd.DataFrame(R["stress_evt"]["worst_10_days"]).to_csv(OUT / "worst_days.csv", index=False)
pd.DataFrame(R["stress_evt"]["evt_threshold_stability"]["rows"]).to_csv(
    OUT / "evt_threshold_stability.csv", index=False)

# ---- 4b. Advanced: Cornish-Fisher, liquidity, incremental/marginal, multi-day ----
cf_var, cf_es, cf_diag = ADV.cornish_fisher_var_es(port, 0.99)
R["advanced"] = {
    "cornish_fisher": {"var99_pct": cf_var * 100, "es99_pct": cf_es * 100, **cf_diag},
    "liquidity_adjusted": ADV.liquidity_adjusted_var(
        R["var_es"]["methods"]["historical"]["var99_pct"], spread_bps=5),
    "incremental_var": ADV.incremental_var(Rr, [0.7, 0.3]),
    "marginal_var": ADV.marginal_var(Rr, [0.7, 0.3]),
    "multiday_10d": ADV.multiday_var(port, 10, 0.99)}

# ---- 5. Dashboard (self-contained HTML, no CDN) ----
m = R["var_es"]["methods"]; bt = R["var_es"]["backtests_99_rolling250"]
rows = "".join(f"<tr><td>{k}</td><td>{v['var99_pct']:.2f}%</td><td>{v['es975_frtb_pct']:.2f}%</td>"
               f"<td>Rs {v['var99_inr']:,.0f}</td></tr>" for k, v in m.items())
brows = "".join(f"<tr><td>{b['method']}</td><td>{b['exceptions']}/{b['T']}</td>"
                f"<td>{b['kupiec_p']:.3f}</td><td>{b['christoffersen_p']:.3f}</td>"
                f"<td>{b['basel_zone']}</td></tr>" for b in bt)
erows = "".join(f"<tr><td>{b['method']}</td><td>{b['exceptions']}/{b['T']}</td>"
                f"<td>{b['z1']:.3f}</td><td>{b['z2']:.3f}</td></tr>" for b in es_backtests)
crows = "".join(f"<tr><td>{k}</td><td>{v['carry_pct']:.2f}%</td><td>{v['rolldown_pct']:.2f}%</td>"
                f"<td>{v['total_return_pct']:.2f}%</td><td>+{v['breakeven_parallel_rise_bp']:.0f} bp</td></tr>"
                for k, v in fi["carry_rolldown_1y_static_curve"].items())
frows = "".join(f"<tr><td>{v['start_years']:.0f}y-{v['end_years']:.0f}y</td><td>{v['forward_pct']:.2f}%</td>"
                f"<td>{v['spot_end_pct']:.2f}%</td><td>{v['df_end']:.4f}</td></tr>"
                for v in fi["implied_forwards"]["segments"])
orows = "".join(f"<tr><td>ATM {k}</td><td>{v['delta_now']:.4f}</td>"
                f"<td>{v['charm_per_day']:+.5f}</td><td>{v['delta_exact_later']:.4f}</td>"
                f"<td>{v['gamma_growth_pct_exact']:+.2f}%</td></tr>"
                for k, v in opt["hedge_drift_atm_1d"].items())
html = f"""<!DOCTYPE html><html><head><meta charset='utf-8'>
<title>Market Risk Suite India — Dashboard</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem;background:#0f1c28;color:#e8eef4}}
table{{border-collapse:collapse;margin:1rem 0}}td,th{{border:1px solid #33526e;padding:.4rem .8rem}}
h1,h2{{color:#9fc7e8}}</style></head><body>
<h1>Market Risk Suite — India</h1>
<p>Real NSE book (NIFTY 70% + BANKNIFTY 30%, {R['var_es']['n_days']} days) ·
G-Sec curve observed 21-29 Dec 2026 · Options scenario engine.
Full numbers: results.json. Educational, not investment advice.</p>
<h2>VaR 99% / FRTB ES 97.5% (Rs 10 lakh book)</h2>
<table><tr><th>Method</th><th>VaR99</th><th>ES97.5</th><th>VaR99 Rs</th></tr>{rows}</table>
<h2>Backtests (rolling 250d, 99%)</h2>
<table><tr><th>Method</th><th>Exceptions</th><th>Kupiec p</th><th>Christoffersen p</th><th>Basel</th></tr>{brows}</table>
<h2>ES backtests (Acerbi-Szekely, rolling 250d, 97.5% FRTB; 0 = correct, &gt;0 = ES too low)</h2>
<table><tr><th>Method</th><th>Exceptions</th><th>Z1 (severity)</th><th>Z2 (unconditional)</th></tr>{erows}</table>
<h2>G-Sec carry + roll-down (1y, static observed curve; breakeven = parallel rise that wipes it out)</h2>
<table><tr><th>Bond</th><th>Carry</th><th>Roll-down</th><th>Total</th><th>Breakeven</th></tr>{crows}</table>
<h2>G-Sec implied forwards (fitted NSS curve, semiannual spot convention; not traded quotes)</h2>
<table><tr><th>Segment</th><th>Forward</th><th>Spot at end</th><th>DF at end</th></tr>{frows}</table>
<p>5y5y {fi['implied_forwards']['fwd_5y5y_pct']:.2f}% · 10y10y {fi['implied_forwards']['fwd_10y10y_pct']:.2f}% — forwards above spot: the upward curve prices higher future rates.</p>
<h2>Options hedge drift overnight (charm/color, ATM scenario, spot/vol unchanged)</h2>
<table><tr><th>Option</th><th>Delta now</th><th>Charm/day</th><th>Delta tomorrow (exact)</th><th>Gamma growth</th></tr>{orows}</table>
<h2>Stress</h2><p>Covid crash window: {R['stress_evt']['covid_crash']}</p>
<p>GPD tail (99%): {R['stress_evt']['gpd_tail_99']}</p>
<p>EVT threshold stability (q=0.90-0.99): VaR99 {R['stress_evt']['evt_threshold_stability']['var99_min_pct']:.2f}-{R['stress_evt']['evt_threshold_stability']['var99_max_pct']:.2f}% (range {R['stress_evt']['evt_threshold_stability']['var99_range_pp']:.2f}pp), xi {R['stress_evt']['evt_threshold_stability']['xi_min']:.2f}-{R['stress_evt']['evt_threshold_stability']['xi_max']:.2f} — full table in evt_threshold_stability.csv</p>
<p>Regimes: {R['stress_evt']['regimes']}</p>
</body></html>"""
(OUT / "dashboard.html").write_text(html)

(OUT / "results.json").write_text(json.dumps(R, indent=2))
print(json.dumps({"var_methods": {k: round(v["var99_pct"], 3) for k, v in methods.items()},
                  "backtests": backtests, "nss_rmse_bp": round(rmse, 3),
                  "bonds": {k: {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)}
                            for k, v in fi["bonds"].items()},
                  "max_parity": max_parity, "max_iv_err": opt["max_iv_roundtrip_error"],
                  "hedge": fi["hedge"]}, indent=2))
