"""Stress testing + extreme-value tail + regime analysis for the VaR book.
Historical stress replay (worst days, named crisis windows), peaks-over-
threshold GPD tail fit for VaR/ES beyond the data, volatility-regime split."""
import numpy as np
from scipy import stats

def worst_days(returns, dates=None, n=10):
    r = np.asarray(returns, float)
    idx = np.argsort(r)[:n]
    return [{"date": str(dates[i].date()) if dates is not None else int(i),
             "return_pct": float(r[i] * 100)} for i in idx]

def window_loss(returns, dates, start, end):
    """Cumulative portfolio loss over a named window (e.g. Covid crash)."""
    import pandas as pd
    s = pd.Series(np.asarray(returns, float), index=pd.DatetimeIndex(dates))
    w = s.loc[start:end]
    if len(w) == 0:
        return {"window": f"{start}..{end}", "n_days": 0}
    cum = float(np.exp(w.sum()) - 1)
    return {"window": f"{start}..{end}", "n_days": int(len(w)),
            "cumulative_return_pct": cum * 100,
            "worst_day_pct": float(w.min() * 100),
            "worst_day": str(w.idxmin().date())}

def gpd_tail_var_es(returns, alpha=0.99, threshold_q=0.95):
    """Peaks-over-threshold: fit Generalised Pareto to losses above the
    threshold_q quantile; extrapolate VaR/ES at alpha. Returns xi (tail
    index: >0 fat tail), beta, VaR, ES as positive loss fractions."""
    losses = -np.asarray(returns, float)
    u = np.quantile(losses, threshold_q)
    excess = losses[losses > u] - u
    xi, _, beta = stats.genpareto.fit(excess, floc=0)
    p_u = 1 - threshold_q
    var = u + beta / xi * (((1 - alpha) / p_u) ** (-xi) - 1) if abs(xi) > 1e-8 \
        else u - beta * np.log((1 - alpha) / p_u)
    es = (var + beta - xi * u) / (1 - xi) if xi < 1 else float("nan")
    return {"threshold_pct": float(u * 100), "n_excess": int(len(excess)),
            "xi": float(xi), "beta_pct": float(beta * 100),
            "var_pct": float(var * 100), "es_pct": float(es * 100)}

def evt_threshold_stability(returns,
                            thresholds=(0.90, 0.925, 0.95, 0.96, 0.97, 0.98, 0.99)):
    """Threshold-choice diagnostic for the POT/GPD tail: refit at several
    threshold quantiles and report how much the answer moves. A GPD tail
    that only works at one threshold is curve-fitting, not measurement.
    Under a true GPD tail xi and the modified scale beta* = beta - xi*u
    are threshold-invariant; drift in either (usually as exceedances thin
    out at high thresholds) is reported, not hidden."""
    rows = []
    for q in thresholds:
        a = gpd_tail_var_es(returns, 0.99, threshold_q=q)
        b = gpd_tail_var_es(returns, 0.995, threshold_q=q)
        rows.append({"threshold_q": float(q),
                     "threshold_pct": a["threshold_pct"],
                     "n_excess": a["n_excess"], "xi": a["xi"],
                     "beta_pct": a["beta_pct"],
                     "beta_star_pct": a["beta_pct"] - a["xi"] * a["threshold_pct"],
                     "var99_pct": a["var_pct"], "es99_pct": a["es_pct"],
                     "var995_pct": b["var_pct"]})
    var99 = [r["var99_pct"] for r in rows]; xi = [r["xi"] for r in rows]
    return {"rows": rows,
            "var99_min_pct": min(var99), "var99_max_pct": max(var99),
            "var99_range_pp": max(var99) - min(var99),
            "xi_min": min(xi), "xi_max": max(xi)}

def regime_split(returns, window=60):
    """Split days by trailing realised-vol tercile; report next-day loss
    tail in each regime — VaR models that ignore regime fail here."""
    r = np.asarray(returns, float)
    vol = np.array([r[max(0, i - window):i].std(ddof=1) if i >= 20 else np.nan
                    for i in range(len(r))])
    ok = ~np.isnan(vol)
    qs = np.nanquantile(vol, [1 / 3, 2 / 3])
    out = {}
    for name, mask in [("calm", ok & (vol <= qs[0])),
                       ("normal", ok & (vol > qs[0]) & (vol <= qs[1])),
                       ("stressed", ok & (vol > qs[1]))]:
        losses = -r[mask]
        out[name] = {"n_days": int(mask.sum()),
                     "ann_vol_pct": float(r[mask].std(ddof=1) * np.sqrt(252) * 100),
                     "var99_pct": float(np.quantile(losses, 0.99) * 100),
                     "worst_day_pct": float(losses.max() * 100)}
    return out
