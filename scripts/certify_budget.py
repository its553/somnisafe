"""How many labelled local awakenings does a high-probability certificate need?

For Learn-then-Test with a binomial tail p-value, a gate that acts on n calibration
awakenings with true selective risk r is certified at level eps with prob. 1 - delta only if
the observed errors k satisfy BinomCDF(k; n, eps) <= delta. We report the smallest n at which
this happens with probability >= 0.5 (median sample size) for the risk levels observed in
the data, and compare with the number of acted-on awakenings available per lab.

Usage: python scripts/certify_budget.py   -> results/certify_budget.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]


def median_n(r, eps, delta, n_max=20000):
    for n in np.unique(np.r_[np.arange(5, 200), np.geomspace(200, n_max, 200).astype(int)]):
        kmax = binom.ppf(delta, n, eps)          # largest k with cdf <= delta (approx.)
        while kmax >= 0 and binom.cdf(kmax, n, eps) > delta:
            kmax -= 1
        if kmax >= 0 and binom.cdf(kmax, n, r) >= 0.5:
            return int(n)
    return np.nan


rows = [{"eps": e, "delta": dl, "risk": r, "n_median": median_n(r, e, dl)}
        for e in (0.05, 0.1) for dl in (0.05, 0.1) for r in (0.0, 0.02, 0.04, 0.06, 0.08) if r < e]
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results/certify_budget.csv", index=False)
print(out.to_string(index=False))
