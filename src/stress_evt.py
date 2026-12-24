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
