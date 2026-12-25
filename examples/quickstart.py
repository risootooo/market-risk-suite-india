"""60-second tour: VaR on real NSE data, G-Sec DV01, options IV.
Run from repo root: python examples/quickstart.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import var_es as V, fixed_income as F, options_greeks as O

closes = pd.read_csv(Path(__file__).parent.parent / "data/nse_index_closes.csv",
                     index_col=0, parse_dates=True)
port = np.log(closes / closes.shift(1)).dropna().values @ np.array([0.7, 0.3])
print(f"NIFTY/BANKNIFTY book, {len(port)} days")
for name, fn in [("Historical", lambda: V.historical(port, 0.99)),
                 ("Gaussian", lambda: V.parametric(port, 0.99, "normal")),
                 ("GARCH-FHS", lambda: V.garch_fhs(port, 0.99)[:2])]:
    var, es = fn()
    print(f"  {name:12s} VaR99 {var*100:.2f}%  ES99 {es*100:.2f}%")

curve = pd.read_csv(Path(__file__).parent.parent / "data/gsec_curve.csv")
params, fitted, rmse_bp = F.fit_nss(curve["tenor_years"].values, curve["yield_pct"].values / 100)
print(f"G-Sec NSS fit RMSE {rmse_bp:.1f} bp on observed yields")

price = O.bsm_price(25000, 25000, 30/365, 0.065, 0.12, "call")
iv, iters, method = O.implied_vol(price, 25000, 25000, 30/365, 0.065, "call")
print(f"ATM call {price:.2f}, IV recovered {iv:.4%} via {method}")
