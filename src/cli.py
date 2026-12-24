"""Risk report for YOUR portfolio, one command:

    python -m src.cli --csv prices.csv --weights 0.7,0.3 --book 1000000 \
        --out report.html

CSV: first column dates, then one close-price column per asset.
Writes a self-contained HTML report (no CDN) and prints a summary.
Educational tool, not investment advice."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import var_es as V, stress_evt as SE

CSS = """body{font-family:system-ui,sans-serif;margin:0;background:#0b1622;color:#e8eef4}
.wrap{max-width:900px;margin:0 auto;padding:2.5rem 1.2rem}
h1{font-size:2rem;margin:.2rem 0}h2{color:#2dd4bf;margin-top:2rem}
.sub{color:#9fc7e8}.card{background:#10202f;border:1px solid #1e3a52;border-radius:14px;
padding:1.1rem 1.3rem;margin:1rem 0}table{border-collapse:collapse;width:100%}
td,th{padding:.45rem .6rem;border-bottom:1px solid #1e3a52;text-align:right}
td:first-child,th:first-child{text-align:left}.gold{color:#f5c451;font-weight:700}
.small{color:#8aa5ba;font-size:.85rem}"""

def build_report(csv, weights, book):
    closes = pd.read_csv(csv, index_col=0, parse_dates=True).dropna()
    assets = list(closes.columns)
    w = np.array(weights, float); w = w / w.sum()
    rets = np.log(closes / closes.shift(1)).dropna()
    port = rets.values @ w
    methods = {}
    for name, fn in [("Historical", lambda a: V.historical(port, a)),
                     ("Parametric Normal", lambda a: V.parametric(port, a, "normal")),
                     ("Parametric Student-t", lambda a: V.parametric(port, a, "t")),
                     ("EWMA (lambda=0.94)", lambda a: V.ewma_var_es(port, a)),
                     ("Monte Carlo t5", lambda a: V.monte_carlo(port, a)),
                     ("GARCH-FHS", lambda a: V.garch_fhs(port, a)[:2])]:
        v99, _ = fn(0.99); _, e975 = fn(0.975)
        methods[name] = {"var99_pct": v99 * 100, "es975_pct": e975 * 100,
                         "var99_amt": v99 * book, "es975_amt": e975 * book}
    backtests = [V.rolling_backtest(port, 250, 0.99, m)
                 for m in ("historical", "parametric", "ewma")]
    comp = V.component_es(rets.values, w, 0.975)
    return {"assets": assets, "weights": w.tolist(), "book": book,
            "n_days": int(len(rets)), "start": str(rets.index.min().date()),
            "end": str(rets.index.max().date()),
            "ann_vol_pct": float(port.std(ddof=1) * np.sqrt(252) * 100),
            "methods": methods, "backtests": backtests,
            "component_es975_pct": {a: float(c * 100) for a, c in zip(assets, comp)},
            "worst_days": SE.worst_days(port, rets.index, 5),
            "gpd_tail_99": SE.gpd_tail_var_es(port, 0.99),
            "regimes": SE.regime_split(port)}

def render_html(r):
    mrows = "".join(
        f"<tr><td>{k}</td><td>{v['var99_pct']:.2f}%</td><td>{v['es975_pct']:.2f}%</td>"
        f"<td class='gold'>{v['var99_amt']:,.0f}</td><td>{v['es975_amt']:,.0f}</td></tr>"
        for k, v in r["methods"].items())
    brows = "".join(
        f"<tr><td>{b['method']}</td><td>{b['exceptions']} / {b['T']}</td>"
        f"<td>{b['expected']:.1f}</td><td>{b['kupiec_p']:.3f}</td>"
        f"<td>{b['christoffersen_p']:.3f}</td><td>{b['basel_zone']}</td></tr>"
        for b in r["backtests"])
    crows = "".join(f"<tr><td>{a}</td><td>{w:.1%}</td><td>{r['component_es975_pct'][a]:.2f}%</td></tr>"
                    for a, w in zip(r["assets"], r["weights"]))
    wrows = "".join(f"<tr><td>{d['date']}</td><td>{d['return_pct']:.2f}%</td></tr>"
                    for d in r["worst_days"])
    reg = r["regimes"]
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'>
<title>Market Risk Report</title><style>{CSS}</style></head><body><div class='wrap'>
<p class='sub'>MARKET RISK SUITE — INDIA</p><h1>Portfolio Risk Report</h1>
<p class='sub'>{' + '.join(r['assets'])} · book {r['book']:,.0f} · {r['n_days']} return days
({r['start']} to {r['end']}) · annualised vol {r['ann_vol_pct']:.1f}%</p>
<div class='card'><h2>VaR 99% &amp; FRTB ES 97.5%</h2>
<table><tr><th>Method</th><th>VaR99</th><th>ES97.5</th><th>VaR99 amount</th><th>ES97.5 amount</th></tr>{mrows}</table>
<p class='small'>Six estimators, one book. Where they disagree is the information:
Gaussian methods hide the tail that Historical/GARCH-FHS price in.</p></div>
<div class='card'><h2>Backtests — rolling 250d, 99%</h2>
<table><tr><th>Method</th><th>Exceptions</th><th>Expected</th><th>Kupiec p</th><th>Christoffersen p</th><th>Basel</th></tr>{brows}</table></div>
<div class='card'><h2>Component ES 97.5% (Euler allocation)</h2>
<table><tr><th>Asset</th><th>Weight</th><th>Component ES</th></tr>{crows}</table></div>
<div class='card'><h2>Stress &amp; tail</h2>
<table><tr><th>Worst day</th><th>Return</th></tr>{wrows}</table>
<p>GPD tail (peaks-over-threshold): xi={r['gpd_tail_99']['xi']:.2f},
VaR99 {r['gpd_tail_99']['var_pct']:.2f}%, ES99 {r['gpd_tail_99']['es_pct']:.2f}%.</p>
<p>Regime VaR99 — calm {reg['calm']['var99_pct']:.2f}% · normal {reg['normal']['var99_pct']:.2f}%
· stressed {reg['stressed']['var99_pct']:.2f}%. One unconditional number hides this gap.</p></div>
<p class='small'>Generated by market-risk-suite-india. Index/close prices are not tradable
prices; costs and liquidity ignored. Educational, not investment advice.</p>
</div></body></html>"""

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True, help="date + close-price columns")
    ap.add_argument("--weights", default=None, help="comma list; default equal")
    ap.add_argument("--book", type=float, default=1_000_000)
    ap.add_argument("--out", default="risk_report.html")
    a = ap.parse_args(argv)
    n = len(pd.read_csv(a.csv, nrows=1).columns) - 1
    weights = ([float(x) for x in a.weights.split(",")] if a.weights
               else [1.0] * n)
    if len(weights) != n:
        ap.error(f"{len(weights)} weights for {n} asset columns")
    r = build_report(a.csv, weights, a.book)
    Path(a.out).write_text(render_html(r))
    print(json.dumps({"report": a.out, "n_days": r["n_days"],
                      "ann_vol_pct": round(r["ann_vol_pct"], 2),
                      "var99_pct": {k: round(v["var99_pct"], 2)
                                    for k, v in r["methods"].items()},
                      "backtests": r["backtests"]}, indent=2))
    return r

if __name__ == "__main__":
    main()
