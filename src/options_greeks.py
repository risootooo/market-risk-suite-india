"""Options analytics: Black-Scholes-Merton price + 1st/2nd-order Greeks
(incl. charm/color: delta/gamma drift per calendar day passing),
hybrid Newton-bisection implied-vol solver with no-arbitrage bounds,
put-call parity check, vol-smile construction, full-revaluation scenario
P&L vs delta / delta-gamma-vega approximations, delta-hedge simulation.
Units: vega per 1 vol point, theta/charm/color per calendar day passing
(spot/vol unchanged), rho per 1 rate point."""
import numpy as np
from scipy import stats

def _d1d2(S, K, T, r, q, sigma):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)

def bsm_price(S, K, T, r, sigma, kind="call", q=0.0):
    if T <= 0:
        return float(max(S - K, 0) if kind == "call" else max(K - S, 0))
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    if kind == "call":
        return float(S * np.exp(-q * T) * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2))
    return float(K * np.exp(-r * T) * stats.norm.cdf(-d2) - S * np.exp(-q * T) * stats.norm.cdf(-d1))

def greeks(S, K, T, r, sigma, kind="call", q=0.0):
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    pdf, cdf = stats.norm.pdf(d1), stats.norm.cdf
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    delta = disc_q * cdf(d1) if kind == "call" else -disc_q * cdf(-d1)
    gamma = disc_q * pdf / (S * sigma * np.sqrt(T))
    vega_raw = S * disc_q * pdf * np.sqrt(T)
    theta_call = (-S * disc_q * pdf * sigma / (2 * np.sqrt(T))
                  - r * K * disc_r * cdf(d2) + q * S * disc_q * cdf(d1))
    theta_put = (-S * disc_q * pdf * sigma / (2 * np.sqrt(T))
                 + r * K * disc_r * cdf(-d2) - q * S * disc_q * cdf(-d1))
    rho = (K * T * disc_r * cdf(d2) if kind == "call" else -K * T * disc_r * cdf(-d2)) / 100
    # Charm/color: d(delta)/dt and d(gamma)/dt as calendar time passes
    # (T shrinks), spot/vol unchanged. d1_T = d(d1)/dT.
    d1_T = -d2 / (2 * T) + (r - q) / (sigma * np.sqrt(T))
    delta_T = (-q * disc_q * cdf(d1) if kind == "call"
               else q * disc_q * cdf(-d1)) + disc_q * pdf * d1_T
    gamma_T = gamma * (-q - d1 * d1_T - 1 / (2 * T))
    return {"price": bsm_price(S, K, T, r, sigma, kind, q), "delta": float(delta),
            "gamma": float(gamma), "vega_per_volpt": float(vega_raw / 100),
            "theta_per_day": float((theta_call if kind == "call" else theta_put) / 365),
            "rho_per_ratept": float(rho),
            "vanna": float(-disc_q * pdf * d2 / sigma),
            "vomma_per_volpt": float(vega_raw * d1 * d2 / sigma / 100),
            "charm_per_day": float(-delta_T / 365),
            "color_per_day": float(-gamma_T / 365)}

def hedge_drift(S, K, T, r, sigma, kind="call", q=0.0, days=1):
    """Overnight hedge drift if spot/vol are unchanged: charm/color linear
    prediction vs exact Greeks `days` later. A delta hedge set today is
    stale tomorrow by charm even with no market move -- near expiry the
    drift (and gamma growth, color) accelerates."""
    if T - days / 365 <= 0:
        raise ValueError("horizon must end before expiry")
    now = greeks(S, K, T, r, sigma, kind, q)
    later = greeks(S, K, T - days / 365, r, sigma, kind, q)
    return {"days": days, "delta_now": now["delta"], "gamma_now": now["gamma"],
            "charm_per_day": now["charm_per_day"],
            "color_per_day": now["color_per_day"],
            "delta_predicted": now["delta"] + now["charm_per_day"] * days,
            "delta_exact_later": later["delta"],
            "gamma_predicted": now["gamma"] + now["color_per_day"] * days,
            "gamma_exact_later": later["gamma"],
            "gamma_growth_pct_exact": (later["gamma"] / now["gamma"] - 1) * 100}

def implied_vol(price, S, K, T, r, kind="call", q=0.0, tol=1e-10):
    """Hybrid solver: no-arb bounds first, Newton steps, bisection fallback.
    Returns (sigma, iterations, method) or (nan, 0, 'outside_no_arb_bounds')."""
    lo_b = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0) if kind == "call" \
        else max(K * np.exp(-r * T) - S * np.exp(-q * T), 0)
    hi_b = S * np.exp(-q * T) if kind == "call" else K * np.exp(-r * T)
    if not (lo_b < price < hi_b):
        return float("nan"), 0, "outside_no_arb_bounds"
    sigma, lo, hi = 0.20, 1e-4, 3.0
    for i in range(1, 101):
        diff = bsm_price(S, K, T, r, sigma, kind, q) - price
        if abs(diff) < tol and (hi - lo) < 1e-7:
            return float(sigma), i, "newton"
        vega = greeks(S, K, T, r, sigma, kind, q)["vega_per_volpt"] * 100
        if diff > 0: hi = sigma
        else: lo = sigma
        step = sigma - diff / vega if vega > 1e-8 else np.nan
        sigma = step if np.isfinite(step) and lo < step < hi else 0.5 * (lo + hi)
    return float(sigma), 100, "bisection"

def parity_residual(S, K, T, r, call, put, q=0.0):
    return float((call - put) - (S * np.exp(-q * T) - K * np.exp(-r * T)))

def smile_vol(moneyness, atm=0.12, skew=-0.35, curv=1.2):
    """Illustrative equity-index smile: sigma(K) as function of ln(K/S)."""
    m = np.log(moneyness)
    return atm + skew * m + curv * m**2

def scenario_pnl(S, K, T, r, sigma, kind="call", spot_shocks=(-0.10, -0.05, 0.05, 0.10),
                 vol_shock=0.05, days=1):
    base = greeks(S, K, T, r, sigma, kind)
    rows = []
    for ds in spot_shocks:
        S2, T2, sig2 = S * (1 + ds), max(T - days / 365, 1e-6), sigma + vol_shock
        full = bsm_price(S2, K, T2, r, sig2, kind) - base["price"]
        approx = (base["delta"] * (S2 - S) + 0.5 * base["gamma"] * (S2 - S) ** 2
                  + base["vega_per_volpt"] * vol_shock * 100 + base["theta_per_day"] * days)
        rows.append({"spot_shock_pct": ds * 100, "full_reval_pnl": full,
                     "delta_gamma_vega_theta_approx": approx,
                     "approx_error": approx - full})
    return rows

def delta_hedge_sim(S0=25000, K=25000, T_days=30, r=0.065, sigma=0.12,
                    realised_vol=0.12, n_paths=2000, seed=11, kind="call"):
    """Short option, delta-hedged daily. P&L mean ~0 if realised vol = implied;
    dispersion and gamma/theta tradeoff are the point."""
    rng = np.random.default_rng(seed); dt = 1 / 365
    pnl = np.empty(n_paths)
    premium = bsm_price(S0, K, T_days / 365, r, sigma, kind)
    for i in range(n_paths):
        S, cash, shares = S0, premium, 0.0
        for d in range(T_days):
            T = (T_days - d) / 365
            delta = greeks(S, K, T, r, sigma, kind)["delta"]
            cash -= (delta - shares) * S; shares = delta
            S *= np.exp((r - 0.5 * realised_vol**2) * dt
                        + realised_vol * np.sqrt(dt) * rng.standard_normal())
            cash *= np.exp(r * dt)
        payoff = max(S - K, 0) if kind == "call" else max(K - S, 0)
        pnl[i] = cash + shares * S - payoff
    return {"premium": premium, "mean_pnl": float(pnl.mean()),
            "sd_pnl": float(pnl.std(ddof=1)),
            "p5": float(np.quantile(pnl, .05)), "p95": float(np.quantile(pnl, .95))}
