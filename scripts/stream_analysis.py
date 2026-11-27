"""Feedback-gate diagnostics per stream (one held-out lab x seed x local share).

For each feedback variant: observed wrong-trigger rate, the value of the long-run bound
eps + (1 + eta/q - theta0 + C)/(eta * acts) on that stream, how often the gate locked out
(theta above every later score with >= 10 awakenings left), the share of the stream lost to
lock-out, and the reports requested (awakenings caused) per 100 awakenings.

Usage: python scripts/stream_analysis.py --tag mm_late_all_stage
Writes results/streams_<tag>_{bylab,overall}.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="mm_late_all_stage")
ap.add_argument("--frac", type=float, default=0.3)
ap.add_argument("--eps", type=float, default=0.1)
a = ap.parse_args()
s = pd.read_csv(ROOT / f"results/rev_{a.tag}_streams.csv")
s = s[np.isclose(s.frac, a.frac) & np.isclose(s.eps, a.eps)]
agg = dict(streams=("T", "size"), T=("T", "median"), acts=("acts", "sum"), wrong=("wrong", "sum"),
           queries=("queries", "sum"), n=("T", "sum"), bound_median=("bound", "median"),
           theta0=("theta0", "median"), locked=("locked", "mean"), lost=("lost_share", "mean"))
for by, name in ((["gate", "lab"], "bylab"), (["gate"], "overall")):
    g = s.groupby(by).agg(**agg).reset_index()
    g["wrong_rate"] = g.wrong / g.acts.clip(lower=1)
    g["act_rate"] = g.acts / g.n
    g["queries_per_100"] = 100 * np.where(g.gate.str.contains("-q"), g.queries, g.acts) / g.n
    g.to_csv(ROOT / f"results/streams_{a.tag}_{name}.csv", index=False)
    pd.set_option("display.width", 220)
    print(g.round(3).to_string(index=False))
# acts needed for the start-up term to fall below 5 points, with the median theta0
th = s[s.gate == "online|Feedback"].theta0.median()
print(f"median theta0 (cold start) {th:.3f}: acts for start-up term <= 0.05: {(1 + 0.05 - th) / (0.05 * 0.05):.0f}")
