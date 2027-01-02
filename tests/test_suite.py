import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import var_es as V, fixed_income as F, options_greeks as O

rng = np.random.default_rng(0)
R = rng.normal(0, 0.01, 2000)

def test_es_ge_var():
    for fn in (V.historical, V.parametric, V.ewma_var_es, V.monte_carlo):
        var, es = fn(R, 0.99); assert es >= var > 0

def test_frtb_es975_close_to_var99_normal():
    _, es975 = V.parametric(R, 0.975); var99, _ = V.parametric(R, 0.99)
    assert abs(es975 / var99 - 1) < 0.05  # Basel calibration logic

def test_kupiec_expected_count_not_rejected():
    _, p = V.kupiec(25, 2500, 0.99); assert p > 0.5
    _, p_bad = V.kupiec(80, 2500, 0.99); assert p_bad < 0.01

def test_christoffersen_clustering_detected():
    clustered = np.zeros(500, int); clustered[100:120] = 1
    spread = np.zeros(500, int); spread[::25] = 1
    assert V.christoffersen(clustered)[1] < V.christoffersen(spread)[1]

def test_basel_zones():
    assert V.basel_zone(4) == "green" and V.basel_zone(7) == "yellow" and V.basel_zone(10) == "red"

def test_component_es_sums():
    A = V.demo_portfolio(800); w = np.array([.2,.15,.15,.1,.15,.15,.1])
    _, es, comp = V.component_es(A, w); assert abs(comp.sum() - es) < 1e-9

def test_garch_fhs_runs():
    var, es, info = V.garch_fhs(V.demo_portfolio(1000) @ np.full(7, 1/7))
    assert es >= var > 0 and 0 < info["persistence"] < 1

def test_nss_fit_tight():
    _, _, rmse = F.fit_nss(); assert rmse < 15  # bp

def test_bond_price_falls_when_yields_rise():
    params, _, _ = F.fit_nss()
    p0 = F.price_on_curve(10, 0.071, params)
    p1 = F.price_on_curve(10, 0.071, params, F.SHOCKS["parallel_+100bp"])
    assert p1 < p0

def test_duration_convexity_beats_duration_at_200bp():
    params, _, _ = F.fit_nss(); base = F.risk_measures(10, 0.071, params)
    exact = F.price_on_curve(10, 0.071, params, F.SHOCKS["parallel_+200bp"]) - base["price"]
    dur = -base["modified"] * base["price"] * 0.02
    dc = dur + 0.5 * base["convexity"] * base["price"] * 0.02**2
    assert abs(dc - exact) < abs(dur - exact)

def test_key_rate_sum_approx_dv01():
    params, _, _ = F.fit_nss()
    kr = F.key_rate_dv01(10, 0.071, params)
    dv01 = F.risk_measures(10, 0.071, params)["dv01_per100"]
    assert abs(sum(kr.values()) - dv01) / dv01 < 0.15

def test_put_call_parity():
    c = O.bsm_price(25000, 26000, 30/365, 0.065, 0.14, "call")
    p = O.bsm_price(25000, 26000, 30/365, 0.065, 0.14, "put")
    assert abs(O.parity_residual(25000, 26000, 30/365, 0.065, c, p)) < 1e-8

def test_iv_roundtrip_and_bounds():
    price = O.bsm_price(25000, 23750, 30/365, 0.065, 0.17, "put")
    iv, _, _ = O.implied_vol(price, 25000, 23750, 30/365, 0.065, "put")
    assert abs(iv - 0.17) < 1e-6
    assert np.isnan(O.implied_vol(1.0, 25000, 20000, 30/365, 0.065, "call")[0])

def test_greeks_vs_finite_difference():
    S, K, T, r, sig = 25000, 25000, 30/365, 0.065, 0.12
    g = O.greeks(S, K, T, r, sig)
    fd_delta = (O.bsm_price(S+1, K, T, r, sig) - O.bsm_price(S-1, K, T, r, sig)) / 2
    fd_vega = (O.bsm_price(S, K, T, r, sig+0.001) - O.bsm_price(S, K, T, r, sig-0.001)) / 0.002 / 100
    assert abs(g["delta"] - fd_delta) < 1e-4
    assert abs(g["vega_per_volpt"] - fd_vega) < 1e-3
    assert g["gamma"] > 0 and g["theta_per_day"] < 0

def test_gamma_sharpens_near_expiry():
    g7 = O.greeks(25000, 25000, 7/365, 0.065, 0.12)["gamma"]
    g90 = O.greeks(25000, 25000, 90/365, 0.065, 0.12)["gamma"]
    assert g7 > g90

def test_delta_hedge_mean_near_zero_when_vol_matches():
    out = O.delta_hedge_sim(n_paths=500)
    assert abs(out["mean_pnl"]) < 3 * out["sd_pnl"] / np.sqrt(500) + 5

import stress_evt as S
def test_gpd_tail_fat_and_es_ge_var():
    out = S.gpd_tail_var_es(V.demo_portfolio(2000) @ np.full(7, 1/7), 0.99)
    assert out["es_pct"] >= out["var_pct"] > 0 and out["n_excess"] > 50

def test_evt_threshold_stability_identities():
    out = S.evt_threshold_stability(V.demo_portfolio(2000) @ np.full(7, 1/7))
    rows = out["rows"]
    assert [r["threshold_q"] for r in rows] == sorted(r["threshold_q"] for r in rows)
    assert all(rows[i]["n_excess"] > rows[i + 1]["n_excess"]
               for i in range(len(rows) - 1))          # exceedances thin out
    assert all(r["es99_pct"] >= r["var99_pct"] > 0 for r in rows)
    # exact identity: at threshold_q == alpha, POT VaR collapses to u itself
    top = rows[-1]
    assert top["threshold_q"] == 0.99
    assert abs(top["var99_pct"] - top["threshold_pct"]) < 1e-9
    # modified scale beta* = beta - xi*u, and summary range is honest
    assert all(abs(r["beta_star_pct"] - (r["beta_pct"] - r["xi"] * r["threshold_pct"]))
               < 1e-12 for r in rows)
    assert abs(out["var99_range_pp"]
               - (out["var99_max_pct"] - out["var99_min_pct"])) < 1e-12

def test_regime_stressed_var_above_calm():
    out = S.regime_split(V.demo_portfolio(2000) @ np.full(7, 1/7))
    assert out["stressed"]["var99_pct"] > out["calm"]["var99_pct"]

def test_worst_days_sorted():
    r = np.array([0.01, -0.05, 0.02, -0.03])
    w = S.worst_days(r, n=2)
    assert w[0]["return_pct"] == -5.0 and w[1]["return_pct"] == -3.0

def test_cli_report_builds_and_matches(tmp_path=None):
    import sys; sys.path.insert(0, "src")
    import cli
    r = cli.build_report("data/nse_index_closes.csv", [0.7, 0.3], 1_000_000)
    assert r["n_days"] == 2916
    assert abs(r["methods"]["Historical"]["var99_pct"] - 2.83) < 0.01
    assert r["methods"]["GARCH-FHS"]["var99_pct"] > r["methods"]["Parametric Normal"]["var99_pct"]
    html = cli.render_html(r)
    assert "Portfolio Risk Report" in html and "Basel" in html

import advanced as ADV
def test_cornish_fisher_above_gaussian_on_fat_tails():
    port = V.demo_portfolio(2000) @ np.full(7, 1/7)
    cf, es, d = ADV.cornish_fisher_var_es(port, 0.99)
    g, _ = V.parametric(port, 0.99, "normal")
    assert cf > g and es > cf

def test_multiday_and_incremental():
    R = V.demo_portfolio(1500); w = np.full(7, 1/7)
    md = ADV.multiday_var(R @ w, 10, 0.99)
    assert md["n_windows"] == 1491 and md["es_pct"] > md["var_pct"] > 0
    iv = ADV.incremental_var(R, w)
    assert len(iv["incremental_var_pct"]) == 7
    mv = ADV.marginal_var(R, w)
    assert abs(sum(mv["component_var_pct"]) - mv["var_pct"]) < 1.5

def test_certificate_issues_with_disclaimer():
    import sys; sys.path.insert(0, "src")
    import certificate
    html, cid = certificate.certificate_html("Test Name", "2026-12-25")
    assert "Test Name" in html and "Not an accredited" in html and len(cid) == 16

def test_acerbi_szekely_perfect_and_understated_es():
    # 2.5% exceptions, each loss exactly = forecast ES -> Z1 = Z2 = 0
    losses = np.zeros(1000); losses[:25] = 0.04
    out = V.acerbi_szekely(losses, np.full(1000, 0.03), np.full(1000, 0.04), 0.975)
    assert abs(out["z1"]) < 1e-12 and abs(out["z2"]) < 1e-12 and out["exceptions"] == 25
    # Same losses, ES forecast halved -> tail losses double the forecast
    bad = V.acerbi_szekely(losses, np.full(1000, 0.03), np.full(1000, 0.02), 0.975)
    assert abs(bad["z1"] - 1.0) < 1e-12 and abs(bad["z2"] - 1.0) < 1e-12

def test_rolling_es_backtest_out_of_sample_shape():
    out = V.rolling_es_backtest(R, window=250, alpha=0.975, method="historical")
    assert out["T"] == len(R) - 250 and out["mean_es_pct"] > 0
    assert np.isfinite(out["z2"])

def test_carry_rolldown_decomposition_and_breakeven():
    params, _, _ = F.fit_nss()
    out = F.carry_rolldown(10, 0.0721, params, horizon=1.0)
    assert abs(out["carry_pct"] + out["rolldown_pct"] - out["total_return_pct"]) < 1e-9
    assert out["rolldown_pct"] > 0  # upward-sloping observed curve: aging rolls to lower yields
    s = out["breakeven_parallel_rise_bp"] / 10_000
    p_h = F.price_on_curve(9, 0.0721, params,
                           lambda t: np.full_like(np.asarray(t, float), s))
    assert abs(p_h - out["price_now"] + out["coupons_received"]) < 1e-6

def test_breakeven_cushion_shrinks_with_duration():
    params, _, _ = F.fit_nss()
    be = [F.carry_rolldown(m, c, params)["breakeven_parallel_rise_bp"]
          for m, c in [(5, 0.0653), (10, 0.0721), (30, 0.0763)]]
    assert be[0] > be[1] > be[2] > 0
    try:
        F.carry_rolldown(10, 0.0721, params, horizon=0.3); assert False
    except ValueError:
        pass

def test_charm_color_vs_finite_difference():
    # q != 0 so the dividend terms in charm/color are exercised, both kinds
    S, K, T, r, sig, q = 25000, 24000, 30/365, 0.065, 0.14, 0.012
    h = 1e-5
    for kind in ("call", "put"):
        g = O.greeks(S, K, T, r, sig, kind, q)
        fd_charm = -(O.greeks(S, K, T+h, r, sig, kind, q)["delta"]
                     - O.greeks(S, K, T-h, r, sig, kind, q)["delta"]) / (2*h) / 365
        fd_color = -(O.greeks(S, K, T+h, r, sig, kind, q)["gamma"]
                     - O.greeks(S, K, T-h, r, sig, kind, q)["gamma"]) / (2*h) / 365
        assert abs(g["charm_per_day"] - fd_charm) < 1e-8
        assert abs(g["color_per_day"] - fd_color) < 1e-10

def test_hedge_drift_prediction_and_expiry_acceleration():
    atm7 = O.hedge_drift(25000, 25000, 7/365, 0.065, 0.12)
    atm30 = O.hedge_drift(25000, 25000, 30/365, 0.065, 0.12)
    # Linear charm/color prediction tracks exact next-day Greeks closely
    assert abs(atm30["delta_predicted"] - atm30["delta_exact_later"]) < 2e-5
    assert abs(atm30["gamma_predicted"] - atm30["gamma_exact_later"]) < 1e-6
    # ATM delta drifts down as expiry nears (r > 0), faster at 7d than 30d,
    # and gamma grows overnight -- faster near expiry
    assert atm7["charm_per_day"] < atm30["charm_per_day"] < 0
    assert atm7["gamma_growth_pct_exact"] > atm30["gamma_growth_pct_exact"] > 0
    try:
        O.hedge_drift(25000, 25000, 7/365, 0.065, 0.12, days=7); assert False
    except ValueError:
        pass

def test_forward_rate_discount_identity():
    params, _, _ = F.fit_nss()
    # Exact identity: DF(t2) = DF(t1) / (1 + f/2)^(2*(t2-t1)) for every segment
    for a, b in F.FORWARD_SEGMENTS:
        f = F.forward_rate(params, a, b)
        rebuilt = F.discount_factor(a, params) / (1 + f / 2) ** (2 * (b - a))
        assert abs(rebuilt - F.discount_factor(b, params)) < 1e-12
    # Forward from today is just the spot yield; DF(0)=1, DF strictly falls
    assert abs(F.forward_rate(params, 0, 10)
               - float(F.nss(np.array([10.0]), *params)[0])) < 1e-12
    dfs = [F.discount_factor(t, params) for t in (0, 0.25, 1, 5, 10, 30)]
    assert dfs[0] == 1.0 and all(dfs[i] > dfs[i + 1] > 0 for i in range(len(dfs) - 1))
    try:
        F.forward_rate(params, 10, 5); assert False
    except ValueError:
        pass

def test_implied_forwards_above_spot_on_upward_curve():
    # Observed Dec-2026 curve slopes up, so implied forwards sit above the
    # spot yield at the segment end (the curve prices higher future rates)
    params, _, _ = F.fit_nss()
    out = F.implied_forwards(params)
    for row in out["segments"][1:]:
        assert row["forward_pct"] > row["spot_end_pct"] > 0
    assert out["fwd_5y5y_pct"] > float(F.nss(np.array([5.0]), *params)[0]) * 100
    assert out["fwd_10y10y_pct"] > out["fwd_5y5y_pct"]

def test_gsec_curve_csv_matches_code_and_has_provenance():
    # Data/code drift guard: the yields the engine fits must be exactly the
    # observed prints documented (instrument, date, source) in the CSV.
    import csv
    path = Path(__file__).parent.parent / "data" / "gsec_curve.csv"
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == len(F.TENORS)
    for row, tenor, y in zip(rows, F.TENORS, F.YIELDS):
        assert float(row["tenor_years"]) == tenor
        assert abs(float(row["yield_pct"]) / 100 - y) < 1e-12
        assert row["instrument"] and row["observation_date"] and row["source"]

def test_age_weighted_hs_identities():
    w = V.age_weights(250, 0.99)
    assert abs(w.sum() - 1) < 1e-12 and w[-1] > w[0]      # recent days weigh more
    assert abs(V.effective_sample_size(np.full(100, 0.01)) - 100) < 1e-9
    assert V.effective_sample_size(w) < 250                # weighting costs sample
    # lam -> 1 recovers plain historical simulation
    var_aw, es_aw = V.age_weighted_var_es(R, 0.99, lam=0.999999)
    var_hs, es_hs = V.historical(R, 0.99)
    assert abs(var_aw - var_hs) < 0.002 and es_aw >= var_aw
    # Same losses, different order: big losses recently -> higher VaR
    calm = np.full(500, -0.001); crash = np.full(20, -0.05)
    recent = np.concatenate([calm, crash]); old = np.concatenate([crash, calm])
    assert V.age_weighted_var_es(recent, 0.99)[0] > V.age_weighted_var_es(old, 0.99)[0]
    assert V.historical(recent, 0.99)[0] == V.historical(old, 0.99)[0]  # HS is blind to order

def test_volatility_weighted_hs_reacts_to_current_regime():
    # Same standardised shocks: calm first half, stressed second half.
    shocks = rng.normal(0, 1, 1000)
    stressed_now = np.concatenate([0.005 * shocks[:500], 0.02 * shocks[500:]])
    calm_now = stressed_now[::-1].copy()
    var_vw, es_vw = V.volatility_weighted_var_es(stressed_now, 0.99)
    var_hs, _ = V.historical(stressed_now, 0.99)
    assert es_vw >= var_vw > var_hs       # today's vol regime lifts the whole history
    assert V.volatility_weighted_var_es(calm_now, 0.99)[0] < var_vw
    # Both weighted methods run through the out-of-sample backtest harness
    for m in ("age_weighted", "vol_weighted"):
        out = V.rolling_backtest(R, 250, 0.99, m)
        assert out["T"] == len(R) - 250 and 0 <= out["exceptions"] <= out["T"]
