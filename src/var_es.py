"""VaR / Expected Shortfall engine: HS (plain, age- and volatility-weighted),
parametric (Normal & Student-t), EWMA,
Monte Carlo, GARCH(1,1) filtered historical simulation, Kupiec + Christoffersen
backtests, Basel traffic light, FRTB 97.5% ES, component ES.
Losses are positive numbers. Returns are decimals."""
import numpy as np
from scipy import stats, optimize

def var_es_from_losses(losses, alpha=0.99):
    losses = np.asarray(losses, float)
    var = np.quantile(losses, alpha)
    tail = losses[losses >= var]
    return float(var), float(tail.mean()) if len(tail) else float(var)

def historical(returns, alpha=0.99):
    return var_es_from_losses(-np.asarray(returns, float), alpha)

def weighted_var_es(losses, weights, alpha=0.99):
    """Weighted empirical VaR/ES. ES averages the worst (1-alpha) of weighted
    mass, splitting the atom at VaR, so ES >= VaR by construction."""
    L = np.asarray(losses, float); w = np.asarray(weights, float)
    if len(L) == 0 or len(L) != len(w) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("losses/weights must be non-empty, equal length, weights >= 0")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    order = np.argsort(L); L, w = L[order], w[order] / w.sum()
    cw = np.cumsum(w); i = int(np.searchsorted(cw, alpha))
    i = min(i, len(L) - 1)
    es = ((cw[i] - alpha) * L[i] + float(np.sum(w[i + 1:] * L[i + 1:]))) / (1 - alpha)
    return float(L[i]), float(es)

def age_weights(n, lam=0.99):
    """Boudoukh-Richardson-Whitelaw (1998) exponential age weights, oldest
    first: w_i proportional to lam^(age), normalised to sum to 1."""
    if n <= 0 or not 0 < lam <= 1:
        raise ValueError("n must be positive and lam in (0, 1]")
    ages = np.arange(n - 1, -1, -1, dtype=float)
    w = lam ** ages
    return w / w.sum()

def effective_sample_size(weights):
    """ESS = 1 / sum(w_i^2): how many equally-weighted days the weighting
    scheme is effectively using. The honest cost of down-weighting history."""
    w = np.asarray(weights, float); w = w / w.sum()
    return float(1.0 / np.sum(w ** 2))

def age_weighted_var_es(returns, alpha=0.99, lam=0.99):
    """Age-weighted HS: recent days count more, so the estimate reacts to
    regime change without discarding the tail history outright. lam -> 1
    recovers plain historical simulation."""
    r = np.asarray(returns, float)
    return weighted_var_es(-r, age_weights(len(r), lam), alpha)

def volatility_weighted_var_es(returns, alpha=0.99, lam=0.94):
    """Hull-White (1998) volatility-weighted HS: each past return is rescaled
    by sigma_now / sigma_then (EWMA vols, sigma_then forecast from data
    before that day), so calm-period history is inflated to today's vol
    regime and stressed history deflated, keeping the empirical shape."""
    r = np.asarray(returns, float)
    if len(r) < 2:
        raise ValueError("need at least 2 returns")
    v = np.empty(len(r)); v[0] = r.var()
    for t in range(1, len(r)):
        v[t] = lam * v[t - 1] + (1 - lam) * r[t - 1] ** 2
    v_next = lam * v[-1] + (1 - lam) * r[-1] ** 2
    scaled = r * np.sqrt(v_next / v)
    return historical(scaled, alpha)

def parametric(returns, alpha=0.99, dist="normal"):
    r = np.asarray(returns, float); mu, sd = r.mean(), r.std(ddof=1)
    if dist == "normal":
        z = stats.norm.ppf(alpha)
        var = -(mu - z * sd)
        es = -mu + sd * stats.norm.pdf(z) / (1 - alpha)
        return float(var), float(es)
    nu, loc, scale = stats.t.fit(r)
    q = stats.t.ppf(1 - alpha, nu)
    var = -(loc + scale * q)
    # ES for Student-t (closed form)
    g = stats.t.pdf(q, nu) / (1 - alpha)
    es = -loc + scale * g * (nu + q**2) / (nu - 1) if nu > 1 else np.nan
    return float(var), float(es)

def ewma_vol(returns, lam=0.94):
    r = np.asarray(returns, float); v = r[:50].var()
    for x in r[50:]:
        v = lam * v + (1 - lam) * x**2
    return float(np.sqrt(v))

def ewma_var_es(returns, alpha=0.99, lam=0.94):
    sd = ewma_vol(returns, lam); z = stats.norm.ppf(alpha)
    return float(z * sd), float(sd * stats.norm.pdf(z) / (1 - alpha))

def monte_carlo(returns, alpha=0.99, n=200_000, seed=7, nu=5):
    """Student-t Monte Carlo calibrated to sample mean/vol (fat tails)."""
    r = np.asarray(returns, float); rng = np.random.default_rng(seed)
    shocks = rng.standard_t(nu, n) / np.sqrt(nu / (nu - 2))
    sim = r.mean() + r.std(ddof=1) * shocks
    return var_es_from_losses(-sim, alpha)

def fit_garch11(returns):
    """Gaussian GARCH(1,1) MLE. Returns (omega, alpha, beta, cond_vol series)."""
    r = np.asarray(returns, float) * 100  # percent for optimiser stability
    def nll(p):
        w, a, b = p
        if w <= 0 or a < 0 or b < 0 or a + b >= 0.999: return 1e10
        v = np.empty_like(r); v[0] = r.var()
        for t in range(1, len(r)):
            v[t] = w + a * r[t-1]**2 + b * v[t-1]
        return 0.5 * np.sum(np.log(v) + r**2 / v)
    res = optimize.minimize(nll, [0.02, 0.08, 0.90], method="Nelder-Mead",
                            options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
    w, a, b = res.x
    v = np.empty_like(r); v[0] = r.var()
    for t in range(1, len(r)):
        v[t] = w + a * r[t-1]**2 + b * v[t-1]
    return float(w), float(a), float(b), np.sqrt(v) / 100

def garch_fhs(returns, alpha=0.99):
    """Filtered historical simulation: standardised residuals rescaled by
    next-day GARCH volatility. Keeps empirical skew/fat tails, updates scale."""
    r = np.asarray(returns, float)
    w, a, b, vol = fit_garch11(r)
    resid = (r - r.mean()) / vol
    next_var = (w + a * (r[-1] * 100)**2 + b * (vol[-1] * 100)**2) / 100**2
    scenarios = r.mean() + np.sqrt(next_var) * resid
    var, es = var_es_from_losses(-scenarios, alpha)
    return var, es, {"omega": w, "alpha_g": a, "beta_g": b,
                     "persistence": a + b, "next_vol_pct": float(np.sqrt(next_var) * 100)}

def kupiec(n_exc, T, alpha=0.99):
    p = 1 - alpha; phat = n_exc / T
    def ll(prob, n): return n * np.log(max(prob, 1e-12)) + (T - n) * np.log(max(1 - prob, 1e-12))
    lr = -2 * (ll(p, n_exc) - ll(phat, n_exc)) if 0 < n_exc < T else -2 * ll(p, n_exc)
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))

def christoffersen(exceptions):
    e = np.asarray(exceptions, int)
    n00 = int(np.sum((e[:-1] == 0) & (e[1:] == 0))); n01 = int(np.sum((e[:-1] == 0) & (e[1:] == 1)))
    n10 = int(np.sum((e[:-1] == 1) & (e[1:] == 0))); n11 = int(np.sum((e[:-1] == 1) & (e[1:] == 1)))
    def term(n, p): return n * np.log(p) if n and 0 < p < 1 else 0.0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    pi0 = n01 / max(n00 + n01, 1); pi1 = n11 / max(n10 + n11, 1)
    lr = -2 * (term(n00 + n10, 1 - pi) + term(n01 + n11, pi)
               - term(n00, 1 - pi0) - term(n01, pi0) - term(n10, 1 - pi1) - term(n11, pi1))
    return float(max(lr, 0)), float(1 - stats.chi2.cdf(max(lr, 0), 1)), (n00, n01, n10, n11)

def basel_zone(n_exc_250):
    return "green" if n_exc_250 <= 4 else ("yellow" if n_exc_250 <= 9 else "red")

def rolling_backtest(returns, window=250, alpha=0.99, method="historical"):
    r = np.asarray(returns, float); exc = []
    for t in range(window, len(r)):
        hist = r[t - window:t]
        if method == "historical": var, _ = historical(hist, alpha)
        elif method == "parametric": var, _ = parametric(hist, alpha)
        elif method == "ewma": var, _ = ewma_var_es(hist, alpha)
        elif method == "age_weighted": var, _ = age_weighted_var_es(hist, alpha)
        elif method == "vol_weighted": var, _ = volatility_weighted_var_es(hist, alpha)
        else: raise ValueError(method)
        exc.append(1 if -r[t] > var else 0)
    exc = np.array(exc); T = len(exc); n = int(exc.sum())
    _, kp = kupiec(n, T, alpha); _, cp, _ = christoffersen(exc)
    last250 = int(exc[-250:].sum())
    return {"method": method, "T": T, "exceptions": n, "expected": round(T * (1 - alpha), 1),
            "kupiec_p": kp, "christoffersen_p": cp,
            "last250_exceptions": last250, "basel_zone": basel_zone(last250)}

def acerbi_szekely(losses, var_forecasts, es_forecasts, alpha=0.975):
    """Acerbi-Szekely (2014) ES backtest statistics. Both have expectation 0
    under a correct ES forecast; positive values mean realised tail losses
    exceeded forecast ES (ES too low), negative mean ES was conservative.
    Z1 conditions on VaR exceptions only (tail severity); Z2 is unconditional
    (severity x exception frequency, the FRTB-relevant lens)."""
    L = np.asarray(losses, float); v = np.asarray(var_forecasts, float)
    e = np.asarray(es_forecasts, float)
    if not (len(L) == len(v) == len(e)) or len(L) == 0:
        raise ValueError("losses/var/es forecasts must be non-empty, equal length")
    if np.any(e <= 0):
        raise ValueError("ES forecasts must be positive")
    exc = L > v; n = int(exc.sum())
    z1 = float(np.mean((L / e)[exc]) - 1) if n else float("nan")
    z2 = float(np.sum(exc * L / e) / (len(L) * (1 - alpha)) - 1)
    return {"alpha": alpha, "T": len(L), "exceptions": n,
            "expected_exceptions": round(len(L) * (1 - alpha), 1),
            "z1": z1, "z2": z2, "mean_es_pct": float(e.mean() * 100)}

def rolling_es_backtest(returns, window=250, alpha=0.975, method="historical"):
    """Out-of-sample ES backtest: each day's VaR/ES forecast uses only the
    trailing `window` days, then Acerbi-Szekely Z1/Z2 score the forecasts."""
    r = np.asarray(returns, float); losses, vfs, efs = [], [], []
    for t in range(window, len(r)):
        hist = r[t - window:t]
        if method == "historical": var, es = historical(hist, alpha)
        elif method == "parametric": var, es = parametric(hist, alpha)
        elif method == "ewma": var, es = ewma_var_es(hist, alpha)
        elif method == "age_weighted": var, es = age_weighted_var_es(hist, alpha)
        elif method == "vol_weighted": var, es = volatility_weighted_var_es(hist, alpha)
        else: raise ValueError(method)
        losses.append(-r[t]); vfs.append(var); efs.append(es)
    return {"method": method, **acerbi_szekely(losses, vfs, efs, alpha)}

def component_es(asset_returns, weights, alpha=0.975):
    """Euler allocation of ES to assets (sums to portfolio ES)."""
    R = np.asarray(asset_returns, float); w = np.asarray(weights, float)
    port = R @ w; losses = -port
    var = np.quantile(losses, alpha); tail = losses >= var
    comp = -(R[tail] * w).mean(axis=0)
    return float(var), float(losses[tail].mean()), comp

def demo_portfolio(n_days=2500, seed=42):
    """SEEDED SYNTHETIC demo data (labelled as such everywhere): 7 correlated
    assets, GARCH volatility clustering + Student-t(5) shocks. Swap in a real
    price CSV via load_returns_csv() for production use."""
    rng = np.random.default_rng(seed)
    base_vol = np.array([.011, .013, .010, .016, .012, .009, .014])
    corr = np.full((7, 7), 0.45); np.fill_diagonal(corr, 1.0)
    L = np.linalg.cholesky(corr)
    vol = base_vol.copy(); out = []
    for _ in range(n_days):
        z = rng.standard_t(5, 7) / np.sqrt(5 / 3)
        shock = L @ z
        ret = 0.0004 + vol * shock
        out.append(ret)
        vol = np.sqrt(0.06 * base_vol**2 + 0.10 * ret**2 + 0.84 * vol**2)
    return np.array(out)

def load_returns_csv(path):
    import pandas as pd
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    return np.log(prices / prices.shift(1)).dropna()
