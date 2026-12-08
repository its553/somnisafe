"""Summarise the semi-synthetic sensitivity sweep (scripts/synth_sweep.sh).

For each site-shift size (mild/base/strong), marker seed (1-3) and local share (10/30/50%):
within-stage held-out-lab AUROC of the detector at each marker strength, and the crossover AUROC
at which (a) local Platt reaches the prior-only gate's wrong-trigger rate (linear interpolation
of their difference over marker strengths) and (b) other-lab SCP reaches eps = 0.1.
The crossover is an empirical quantity under these simulation assumptions, not a universal
threshold. Usage: python scripts/synth_sweep_analysis.py -> results/synth_sweep_{curves,crossover}.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DELTAS = [0, 0.5, 1, 1.5, 2, 2.5, 3]
GATES = ["local|Prior-only@0.1", "local|Platt@0.1", "local|SCP@0.1", "other|SCP@0.1", "online|Feedback+local@0.1"]
stage = pd.read_parquet(ROOT / "data/cache/features_mm_w30.parquet", columns=["stage"]).stage.astype(str).to_numpy()


def within(d):
    out = []
    for _, g in d.groupby(["seed", "lab"]):
        st = stage[g.idx.to_numpy()]
        for v in np.unique(st):
            m = st == v
            if (g.y[m] == 0).sum() >= 10 and (g.y[m] == 1).sum() >= 10:
                out.append(roc_auc_score(g.y[m], g.p[m]))
    return np.mean(out)


def cross(x, diff):
    """First x where diff crosses from > 0 to <= 0 (linear interpolation); nan if never."""
    for i in range(1, len(x)):
        if diff[i - 1] > 0 >= diff[i]:
            return x[i - 1] + (x[i] - x[i - 1]) * diff[i - 1] / (diff[i - 1] - diff[i])
    return x[0] if diff[0] <= 0 else np.nan


rows = []
for shift in ("mild", "base", "strong"):
    for s in (1, 2, 3):
        for dl in DELTAS:
            f = ROOT / f"results/rev_mm_logreg_all_stage_cf_synth{dl:g}_{shift}_s{s}_decisions.parquet"
            if not f.exists():
                continue
            d0 = pd.read_parquet(f)
            for frac, d in d0.groupby("frac"):
                r = {"shift": shift, "seed": s, "frac": frac, "delta": dl, "within_auc": within(d)}
                for gt in GATES:
                    a = d[gt].astype(bool)
                    r[gt + "|wrong"] = (a & (d.y == 0)).sum() / max(a.sum(), 1)
                    r[gt + "|recall"] = (a & (d.y == 1)).sum() / (d.y == 1).sum()
                rows.append(r)
c = pd.DataFrame(rows)
c.to_csv(ROOT / "results/synth_sweep_curves.csv", index=False)
xo = []
for (shift, s, frac), g in c.groupby(["shift", "seed", "frac"]):
    g = g.sort_values("within_auc")
    x = g.within_auc.to_numpy()
    xo.append({"shift": shift, "seed": s, "frac": frac,
               "platt_vs_prior": cross(x, (g["local|Platt@0.1|wrong"] - g["local|Prior-only@0.1|wrong"]).to_numpy()),
               "otherSCP_meets_eps": cross(x, (g["other|SCP@0.1|wrong"] - 0.1).to_numpy()),
               "auc_range": f"{x.min():.2f}-{x.max():.2f}"})
xo = pd.DataFrame(xo)
xo.to_csv(ROOT / "results/synth_sweep_crossover.csv", index=False)
pd.set_option("display.width", 200)
print(xo.round(3).to_string(index=False))
for col in ("platt_vs_prior", "otherSCP_meets_eps"):
    v = xo[col]
    print(col, "median", round(v.median(), 3), "range", round(v.min(), 3), "-", round(v.max(), 3), "n/a:", int(v.isna().sum()))
    print(xo.groupby(["shift", "frac"])[col].median().round(3).unstack())
