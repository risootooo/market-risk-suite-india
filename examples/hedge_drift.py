"""Overnight hedge drift: how much delta/gamma move if spot does nothing.

Scenario inputs (labelled, not live quotes): spot 25,000, vol 12%, r 6.5%.
Run: python examples/hedge_drift.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.options_greeks import hedge_drift

for days_to_expiry in (7, 30, 90):
    d = hedge_drift(25000, 25000, days_to_expiry / 365, 0.065, 0.12)
    print(f"ATM call {days_to_expiry:>2}d: delta {d['delta_now']:.4f} -> "
          f"{d['delta_exact_later']:.4f} (charm {d['charm_per_day']:+.5f}/day), "
          f"gamma {d['gamma_now']:.6f} -> {d['gamma_exact_later']:.6f} "
          f"({d['gamma_growth_pct_exact']:+.2f}% overnight)")
print("Lesson: near expiry the hedge decays even in a flat market — "
      "rebalance for time, not just spot.")
