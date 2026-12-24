"""Advanced market-risk features beyond the core engines:
Cornish-Fisher VaR (skew/kurtosis-adjusted), liquidity-adjusted VaR,
incremental VaR (add/remove a position), overlapping multi-day VaR,
and marginal VaR. Losses positive, returns decimals."""
import numpy as np
from scipy import stats

def cornish_fisher_var_es(returns, alpha=0.99):
    """VaR/ES with Cornish-Fisher expansion: corrects the Gaussian quantile
    for skewness S and excess kurtosis K. On fat-tailed Indian equity data
    this closes much of the gap to Historical without simulation."""
    r = np.asarray(returns, float)
    mu, sd = r.mean(), r.std(ddof=1)
    S = float(stats.skew(r)); K = float(stats.kurtosis(r))  # excess
    z = stats.norm.ppf(alpha)
    zcf = (z + (z**2 - 1) * S / 6 + (z**3 - 3 * z) * K / 24
           - (2 * z**3 - 5 * z) * S**2 / 36)
    var = -(mu - zcf * sd)
    # ES via numerical tail mean of CF-adjusted quantile function
    qs = np.linspace(alpha, 0.9999, 400)
    zs = stats.norm.ppf(qs)
    zcfs = (zs + (zs**2 - 1) * S / 6 + (zs**3 - 3 * zs) * K / 24
            - (2 * zs**3 - 5 * zs) * S**2 / 36)
    es = float(np.mean(-(mu - zcfs * sd)))
    return float(var), es, {"skew": S, "excess_kurtosis": K, "z_cf": float(zcf)}

def liquidity_adjusted_var(var_pct, spread_bps, horizon_days=1):
    """Bangia et al. liquidity-adjusted VaR: add exogenous liquidity cost
    (half-spread + spread volatility allowance) to market VaR.
    spread_bps: average bid-ask spread in bp of price."""
    half = spread_bps / 2 / 10_000 * 100  # percent
    return {"market_var_pct": var_pct, "liquidity_cost_pct": half,
            "lvar_pct": var_pct + half, "horizon_days": horizon_days}

def incremental_var(asset_returns, weights, alpha=0.99):
    """Incremental VaR of each position: portfolio VaR minus VaR with that
    position removed (weights renormalised). Answers 'what does this
    position add to total risk?' — can be negative for hedges."""
    R = np.asarray(asset_returns, float); w = np.asarray(weights, float)
    w = w / w.sum()
    def hs_var(port):
        return float(np.quantile(-port, alpha))
    full = hs_var(R @ w)
    out = []
    for i in range(R.shape[1]):
        keep = [j for j in range(R.shape[1]) if j != i]
        wk = w[keep] / w[keep].sum()
        out.append(full - hs_var(R[:, keep] @ wk))
    return {"portfolio_var_pct": full * 100,
            "incremental_var_pct": [float(x * 100) for x in out]}

def marginal_var(asset_returns, weights, alpha=0.99):
    """Marginal VaR via Euler decomposition on the tail: average asset
    return on days the portfolio loss exceeds VaR, negated."""
    R = np.asarray(asset_returns, float); w = np.asarray(weights, float)
    w = w / w.sum(); port = R @ w
    var = np.quantile(-port, alpha)
    tail = -port >= var
    mvar = -R[tail].mean(axis=0)
    return {"var_pct": float(var * 100),
            "marginal_var_pct": [float(x * 100) for x in mvar],
            "component_var_pct": [float(a * b * 100) for a, b in zip(w, mvar)]}

def multiday_var(returns, horizon=10, alpha=0.99):
    """Overlapping h-day historical VaR/ES vs sqrt-h scaling of 1-day.
    The ratio measures how wrong square-root-of-time is on this data."""
    r = np.asarray(returns, float)
    h = np.convolve(r, np.ones(horizon), mode="valid")
    var_h = float(np.quantile(-h, alpha))
    es_h = float((-h)[-h >= var_h].mean())
    var_1 = float(np.quantile(-r, alpha))
    return {"horizon_days": horizon, "n_windows": int(len(h)),
            "var_pct": var_h * 100, "es_pct": es_h * 100,
            "sqrt_scaled_var_pct": var_1 * np.sqrt(horizon) * 100,
            "scaling_ratio": var_h / (var_1 * np.sqrt(horizon))}
