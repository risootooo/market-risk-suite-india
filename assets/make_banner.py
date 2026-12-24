"""Generate the repo banner from real suite data: NSE loss tail + G-Sec curve."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).parent.parent
NAVY, TEAL, GOLD, INK = "#0b1622", "#2dd4bf", "#f5c451", "#e8eef4"
closes = pd.read_csv(ROOT / "data/nse_index_closes.csv", index_col=0, parse_dates=True)
rets = np.log(closes / closes.shift(1)).dropna()
port = rets.values @ np.array([0.7, 0.3])
losses = -port * 100
curve = pd.read_csv(ROOT / "data/gsec_curve.csv")

fig = plt.figure(figsize=(16, 5), dpi=150)
fig.patch.set_facecolor(NAVY)
gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1, 1], wspace=0.12,
                      left=0.04, right=0.98, top=0.78, bottom=0.14)

ax = fig.add_subplot(gs[0]); ax.set_facecolor(NAVY)
ax.hist(losses, bins=90, color=TEAL, alpha=0.85, edgecolor="none")
var99 = np.quantile(losses, 0.99)
ax.axvline(var99, color=GOLD, lw=2.5)
ax.annotate(f"VaR 99%  {var99:.2f}%", (var99, ax.get_ylim()[1] * 0.92),
            color=GOLD, fontsize=13, fontweight="bold", ha="left")
ax.set_title("Daily loss distribution — NIFTY/BANKNIFTY, 2,916 days",
             color=INK, fontsize=13, loc="left")
ax.tick_params(colors=INK); [s.set_visible(False) for s in ax.spines.values()]

ax = fig.add_subplot(gs[1]); ax.set_facecolor(NAVY)
ax.plot(curve.tenor_years, curve.yield_pct, color=GOLD, lw=2.5, marker="o",
        ms=6, mfc=NAVY, mec=GOLD, mew=2)
ax.fill_between(curve.tenor_years, curve.yield_pct, 5.9, color=GOLD, alpha=0.15)
ax.set_title("India G-Sec curve — observed Dec 2026", color=INK, fontsize=13, loc="left")
ax.tick_params(colors=INK); [s.set_visible(False) for s in ax.spines.values()]

ax = fig.add_subplot(gs[2]); ax.set_facecolor(NAVY)
spots = np.linspace(0.9, 1.1, 300)
from scipy.stats import norm
gamma = norm.pdf(np.log(spots) / 0.0062) / (spots * 0.0062)
ax.plot(spots * 100, gamma / gamma.max(), color=TEAL, lw=2.5)
ax.fill_between(spots * 100, gamma / gamma.max(), color=TEAL, alpha=0.18)
ax.set_title("Near-expiry gamma — the 1-day cliff", color=INK, fontsize=13, loc="left")
ax.tick_params(colors=INK); [s.set_visible(False) for s in ax.spines.values()]

fig.text(0.04, 0.93, "MARKET RISK SUITE — INDIA", color=INK, fontsize=26,
         fontweight="bold", family="DejaVu Sans")
fig.text(0.04, 0.885, "VaR / Expected Shortfall  ·  G-Sec fixed income  ·  Options Greeks  —  backtested, not just formulas",
         color="#9fc7e8", fontsize=13)
fig.savefig(ROOT / "assets/banner.png", facecolor=NAVY)
print("banner written", var99)
