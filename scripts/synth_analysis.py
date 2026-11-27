"""Semi-synthetic experiment: how strong must a within-stage signal be before detector-based
gates beat the prior-only gate?

Reads results/rev_mm_logreg_all_stage_cf_synth<delta>_decisions.parquet for each delta and
reports, per gate at eps = 0.1: wrong-trigger rate (95% subject-bootstrap CI), recall,
held-out-lab within-stage AUROC of the detector, and the matched-act-rate comparison
(detector + local Platt vs local prior ranking at the act rate of the local-SCP gate).

Usage: python scripts/synth_analysis.py  -> results/synth_summary.csv
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ra, sa = load("rev_analysis"), load("site_analysis")
DELTAS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2]
GATES = ["local|Prior-only", "local|Platt", "local|SCP", "local|CS", "other|SCP",
         "online|Feedback", "online|Feedback+local", "local|LTT"]


def main(vary=False):
    sfx = "v" if vary else ""
    df = pd.read_parquet(ROOT / "data/cache/features_mm_w30.parquet").reset_index(drop=True)
    stage = df.stage.astype(str).to_numpy()
    rows = []
    for dl in DELTAS:
        d = pd.read_parquet(ROOT / f"results/rev_mm_logreg_all_stage_cf_synth{dl:g}{sfx}_decisions.parquet")
        pols = [f"{g}@0.1" for g in GATES]
        s = ra.summarise(ra.per_subject_sums(d, pols), pols)
        # within-stage AUROC of the detector on held-out-lab test subjects
        ws = []
        for (seed, lab), g in d.groupby(["seed", "lab"]):
            st = stage[g.idx.to_numpy()]
            for v in np.unique(st):
                m = st == v
                if (g.y[m] == 0).sum() >= 10 and (g.y[m] == 1).sum() >= 10:
                    ws.append(roc_auc_score(g.y[m], g.p[m]))
        auc = np.mean(ws)
        rate = s.loc[s.policy == "local|SCP@0.1", "act_rate"].item()
        mt = {}
        for name, sc in {"platt": "p_platt", "prior": "pi_loc"}.items():
            mt[name] = sa.risk_at_rate(d.assign(pi_loc=d.pi_loc + np.random.default_rng(0).uniform(0, 1e-6, len(d))),
                                       sc, rate)
        for _, r in s.iterrows():
            rows.append({"delta": dl, "marker_auc": norm.cdf(dl / np.sqrt(2)), "within_stage_auc": auc,
                         "matched_rate": rate, "matched_platt": mt["platt"], "matched_prior": mt["prior"],
                         **r.to_dict()})
        print(f"delta {dl}: marker AUROC {norm.cdf(dl / np.sqrt(2)):.2f}, within-stage held-out AUROC {auc:.3f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / f"results/synth_summary{'_vary' if vary else ''}.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.pivot(index="delta", columns="policy", values="wrong").round(3).to_string())
    print(out.pivot(index="delta", columns="policy", values="recall").round(3).to_string())
    print(out.groupby("delta")[["within_stage_auc", "matched_rate", "matched_platt", "matched_prior"]].first().round(3))


if __name__ == "__main__":
    import sys
    main(vary="--vary" in sys.argv)
