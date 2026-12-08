"""How many labelled local awakenings does a high-probability certificate need?

For Learn-then-Test with a binomial tail p-value, a gate that acts on n calibration
awakenings with true selective risk r is certified at level eps with prob. 1 - delta only if
the observed errors k satisfy BinomCDF(k; n, eps) <= delta. We report the smallest n at which
the median number of wrong actions, median(Binomial(n, r)), is certified for the risk levels observed in
the data, and compare with the number of acted-on awakenings available per lab.

Usage: python scripts/certify_budget.py   -> results/certify_budget.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]


def median_n(r, eps, delta, n_max=20000):
    """Smallest n at which a calibration set with the median number of wrong actions,
    k = median(Binomial(n, r)), is certified: BinomCDF(k; n, eps) <= delta."""
    for n in range(5, n_max):
        k = int(binom.median(n, r))
        if binom.cdf(k, n, eps) <= delta:
            return n
    return np.nan


rows = [{"eps": e, "delta": dl, "risk": r, "n_median": median_n(r, e, dl)}
        for e in (0.05, 0.1) for dl in (0.05, 0.1) for r in (0.0, 0.02, 0.04, 0.06, 0.08) if r < e]
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results/certify_budget.csv", index=False)
print(out.to_string(index=False))
