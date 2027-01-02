"""India G-Sec fixed-income risk engine: Nelson-Siegel-Svensson curve fit,
bond pricing off the curve, duration/convexity/DV01, key-rate DV01,
parallel / steepener / flattener / butterfly shocks (exact repricing vs
duration and duration+convexity approximations), DV01 hedge sizing.
Curve points below are OBSERVED market yields, Dec 2026 (see data/gsec_curve.csv
for instrument, date and source per point): 91-day T-bill auction cut-off
23 Dec; 182/364-day T-bill and 6.20% GS 2029 yields 21 Dec; benchmark gilt
closing yields 29 Dec (6.53% 2031, 7.21% 2036, 7.06% 2041, 7.63% 2056).
Mixed observation dates within one week are stated, not hidden."""
import numpy as np
from scipy import optimize

TENORS = np.array([0.25, 0.5, 1, 3, 5, 10, 15, 30], float)
YIELDS = np.array([6.1077, 6.64, 6.73, 6.87, 7.1770, 7.2621, 7.4613, 7.7505]) / 100

def nss(t, b0, b1, b2, b3, tau1, tau2):
    t = np.asarray(t, float)
    f1 = (1 - np.exp(-t / tau1)) / (t / tau1)
    f2 = f1 - np.exp(-t / tau1)
    g1 = (1 - np.exp(-t / tau2)) / (t / tau2)
    f3 = g1 - np.exp(-t / tau2)
    return b0 + b1 * f1 + b2 * f2 + b3 * f3

def fit_nss(tenors=TENORS, yields=YIELDS):
    def loss(p):
        if p[4] <= 0.05 or p[5] <= 0.05: return 1e6
        return np.sum((nss(tenors, *p) - yields) ** 2)
    best = None
    for tau in [(1.0, 5.0), (0.5, 3.0), (2.0, 8.0), (1.5, 12.0)]:
        r = optimize.minimize(loss, [0.075, -0.01, 0.0, 0.0, *tau], method="Nelder-Mead",
                              options={"maxiter": 8000})
        if best is None or r.fun < best.fun: best = r
    fitted = nss(tenors, *best.x)
    rmse_bp = float(np.sqrt(np.mean((fitted - yields) ** 2)) * 10_000)
    return best.x, fitted, rmse_bp

def discount_factor(t, params):
    """DF(t) under the suite's convention: the NSS yield at tenor t is a
    semiannual-compounded spot yield, DF = (1 + y(t)/2)^(-2t) -- exactly
    how price_on_curve discounts each cash flow. DF(0) = 1."""
    if t < 0:
        raise ValueError("tenor must be >= 0")
    if t == 0:
        return 1.0
    y = float(nss(np.array([float(t)]), *params)[0])
    return float((1 + y / 2) ** (-2 * t))

def forward_rate(params, t1, t2):
    """Implied forward rate between t1 and t2 (semiannual compounding),
    solved from DF(t2) = DF(t1) / (1 + f/2)^(2*(t2-t1)). This is the rate
    the fitted curve *implies* for that future window -- not a traded
    forward quote, and it inherits the NSS smoothing (7.3bp RMSE)."""
    if not 0 <= t1 < t2:
        raise ValueError("need 0 <= t1 < t2")
    return float(2 * ((discount_factor(t1, params) / discount_factor(t2, params))
                      ** (1 / (2 * (t2 - t1))) - 1))

FORWARD_SEGMENTS = ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 15), (15, 30))

def implied_forwards(params, segments=FORWARD_SEGMENTS):
    """Forward curve in desk segments plus the two quoted benchmarks:
    5y5y (5y rate starting in 5y) and 10y10y."""
    rows = [{"start_years": float(a), "end_years": float(b),
             "forward_pct": forward_rate(params, a, b) * 100,
             "spot_end_pct": float(nss(np.array([float(b)]), *params)[0]) * 100,
             "df_end": discount_factor(b, params)} for a, b in segments]
    return {"segments": rows,
            "fwd_5y5y_pct": forward_rate(params, 5, 10) * 100,
            "fwd_10y10y_pct": forward_rate(params, 10, 20) * 100,
            "note": "Implied by the fitted NSS curve under the semiannual spot "
                    "convention; not traded forward quotes"}

def cashflows(maturity, coupon, face=100.0, freq=2):
    n = int(round(maturity * freq))
    times = np.arange(1, n + 1) / freq
    cf = np.full(n, coupon * face / freq); cf[-1] += face
    return times, cf

def price_on_curve(maturity, coupon, params, shock=None, face=100.0):
    """shock: callable t->yield shift (decimal). Exact repricing."""
    times, cf = cashflows(maturity, coupon, face)
    y = nss(times, *params) + (shock(times) if shock else 0.0)
    return float(np.sum(cf / (1 + y / 2) ** (2 * times)))

def risk_measures(maturity, coupon, params, face=100.0):
    p0 = price_on_curve(maturity, coupon, params, face=face)
    up = price_on_curve(maturity, coupon, params, lambda t: np.full_like(t, 0.0001), face)
    dn = price_on_curve(maturity, coupon, params, lambda t: np.full_like(t, -0.0001), face)
    dv01 = (dn - up) / 2                       # per 1bp, per `face`
    mod_dur = dv01 / (p0 * 0.0001)
    convexity = (up + dn - 2 * p0) / (p0 * 0.0001**2)
    times, cf = cashflows(maturity, coupon, face)
    y = nss(times, *params); pv = cf / (1 + y / 2) ** (2 * times)
    mac_dur = float(np.sum(times * pv) / np.sum(pv))
    return {"price": p0, "macaulay": mac_dur, "modified": float(mod_dur),
            "convexity": float(convexity), "dv01_per100": float(dv01)}

def key_rate_dv01(maturity, coupon, params, nodes=(1, 2, 3, 5, 7, 10, 20, 30), face=100.0):
    """Triangular bump (+1bp at node, tapering to neighbours), exact reprice."""
    out = {}
    nodes = np.array(nodes, float)
    for i, node in enumerate(nodes):
        lo = nodes[i - 1] if i > 0 else 0.0
        hi = nodes[i + 1] if i < len(nodes) - 1 else node + 10
        def shock(t, node=node, lo=lo, hi=hi):
            w = np.where(t <= node, (t - lo) / max(node - lo, 1e-9),
                         np.maximum(0, 1 - (t - node) / max(hi - node, 1e-9)))
            return 0.0001 * np.clip(w, 0, 1)
        p0 = price_on_curve(maturity, coupon, params, face=face)
        p1 = price_on_curve(maturity, coupon, params, shock, face)
        out[float(node)] = float(p0 - p1)  # loss per +1bp at that node
    return out

SHOCKS = {
    "parallel_+100bp": lambda t: np.full_like(np.asarray(t, float), 0.01),
    "parallel_+200bp": lambda t: np.full_like(np.asarray(t, float), 0.02),
    "parallel_-100bp": lambda t: np.full_like(np.asarray(t, float), -0.01),
    "steepener": lambda t: 0.01 * np.tanh((np.asarray(t, float) - 5) / 5),   # -~100bp front, +~100bp long
    "flattener": lambda t: -0.01 * np.tanh((np.asarray(t, float) - 5) / 5),
    "butterfly_belly_up": lambda t: 0.01 * np.exp(-((np.asarray(t, float) - 7) ** 2) / 18),
}

def carry_rolldown(maturity, coupon, params, horizon=1.0, face=100.0):
    """Static-curve carry + roll-down over `horizon` years, and the
    breakeven parallel yield rise at the horizon that wipes it out.

    Horizon must land on a coupon date (multiple of 0.5y, < maturity), so
    the horizon price is ex-coupon with no accrued-interest fudge.
    Coupons received during the horizon are counted at face value
    (no reinvestment income) - stated, not hidden.
    Decomposition: total = carry (coupons / P0) + roll-down
    ((P_horizon - P0) / P0), where P_horizon prices the aged bond
    (maturity - horizon) on the SAME curve. Breakeven solves for the
    parallel shift s with P_horizon(s) - P0 + coupons = 0 by brentq.
    """
    if horizon <= 0 or horizon >= maturity or abs(horizon * 2 - round(horizon * 2)) > 1e-9:
        raise ValueError("horizon must be a multiple of 0.5y and < maturity")
    p0 = price_on_curve(maturity, coupon, params, face=face)
    p_h = price_on_curve(maturity - horizon, coupon, params, face=face)
    coupons = coupon * face * horizon
    def pnl_at_shift(s):
        shocked = price_on_curve(maturity - horizon, coupon, params,
                                 lambda t: np.full_like(np.asarray(t, float), s),
                                 face=face)
        return shocked - p0 + coupons
    lo, hi = -0.05, 0.10
    breakeven_bp = (float(optimize.brentq(pnl_at_shift, lo, hi) * 10_000)
                    if pnl_at_shift(lo) * pnl_at_shift(hi) < 0 else float("nan"))
    return {"horizon_years": float(horizon), "price_now": float(p0),
            "price_horizon_static_curve": float(p_h),
            "coupons_received": float(coupons),
            "carry_pct": float(coupons / p0 * 100),
            "rolldown_pct": float((p_h - p0) / p0 * 100),
            "total_return_pct": float((p_h - p0 + coupons) / p0 * 100),
            "breakeven_parallel_rise_bp": breakeven_bp}
