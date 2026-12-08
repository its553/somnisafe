"""Uncertainty and confirmatory statistics for the main experiment (late fusion, 30% local).

1. Counts: subjects, awakenings and labs behind the main gate results.
2. Held-out-lab AUROC of the detector on test subjects, per lab and averaged over labs, with
   95% CIs from a subject-cluster bootstrap (stratified by lab).
3. Wrong-trigger rate and recall CIs for the gates in Table II.
4. Primary comparisons, fixed in this revision before running the tests (they were chosen after
   earlier exploratory analyses of the same data, so the correction controls multiplicity, not
   selection): paired differences in wrong-trigger rate with bootstrap CIs, two-sided bootstrap
   p-values and Holm adjustment across the six comparisons. Everything else is exploratory.

Usage: python scripts/stats_primary.py -> results/stats_{counts,auroc,gates,primary}.csv
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ra", ROOT / "scripts/rev_analysis.py")
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)
B = 2000
PRIMARY = [("other|SCP@0.1", "local|SCP@0.1"), ("online|Feedback@0.1", "other|SCP@0.1"),
           ("online|Feedback+local@0.1", "local|SCP@0.1"), ("online|Feedback+local@0.1", "local|Prior-only@0.1"),
           ("online|Feedback@0.1", "online|Retune@0.1"), ("online|Feedback+local@0.1", "online|Retune+local@0.1")]
TABLE = ["ref|Always", "other|SCP@0.1", "other|CS@0.1", "free|wSCP@0.1", "free|Prior EM@0.1",
         "local|Prior-only@0.1", "local|Platt@0.1", "local|SCP@0.1", "local|CS@0.1",
         "online|ACI@0.1", "online|Retune@0.1", "online|Feedback@0.1", "online|ACI+local@0.1",
         "online|Retune+local@0.1", "online|Feedback+local@0.1", "online|Feedback+local-q0.25@0.1"]


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(run, 1.0)
    return adj


def main():
    d0 = pd.read_parquet(ROOT / "results/rev_mm_late_all_stage_decisions.parquet")
    d = d0[np.isclose(d0.frac, 0.3)].reset_index(drop=True)
    counts = d.groupby("lab").agg(test_awakenings_per_seed=("y", lambda s: len(s) / 5),
                                  test_subjects_per_seed=("subject", lambda s: s.nunique()))
    counts.loc["all"] = counts.sum()
    counts["seeds"] = 5
    counts.to_csv(ROOT / "results/stats_counts.csv")
    print(counts)

    rng = np.random.default_rng(0)
    rows = []
    labs = sorted(d.lab.unique())
    per = {}
    for lab in labs:
        g = d[d.lab == lab]
        if (g.y == 0).sum() / 5 < 10:
            continue
        subj = g.subject.to_numpy()
        us = np.unique(subj)
        idx = {u: np.flatnonzero(subj == u) for u in us}
        def auc_of(ix):
            gg = g.iloc[ix]
            return np.mean([roc_auc_score(x.y, x.p) for _, x in gg.groupby("seed") if x.y.nunique() == 2])
        est = auc_of(np.arange(len(g)))
        bs = np.array([auc_of(np.concatenate([idx[u] for u in rng.choice(us, len(us))])) for _ in range(300)])
        per[lab] = bs
        rows.append({"lab": lab, "auroc": est, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                     "test_subjects": len(us)})
    mean_bs = np.mean(np.vstack(list(per.values())), axis=0)
    rows.append({"lab": "mean of labs", "auroc": np.mean([r["auroc"] for r in rows]),
                 "lo": np.percentile(mean_bs, 2.5), "hi": np.percentile(mean_bs, 97.5)})
    au = pd.DataFrame(rows)
    au.to_csv(ROOT / "results/stats_auroc.csv", index=False)
    print(au.round(3))

    sums = ra.per_subject_sums(d, TABLE)
    s = ra.summarise(sums, TABLE)
    idxs = next(iter(sums.values())).index
    mults = np.array([ra.boot_index(idxs, rng) for _ in range(B)])
    rec = []
    for p in TABLE:
        H, D = sums[p].hit.to_numpy(float), sums[p].dream.to_numpy(float)
        rb = (mults @ H) / (mults @ D)
        rec.append((np.percentile(rb, 2.5), np.percentile(rb, 97.5)))
    s["recall_lo"], s["recall_hi"] = zip(*rec)
    s.to_csv(ROOT / "results/stats_gates.csv", index=False)
    print(s[["policy", "act_rate", "wrong", "wrong_lo", "wrong_hi", "recall", "recall_lo", "recall_hi"]].round(3).to_string(index=False))

    pr = []
    allp = sorted({x for pair in PRIMARY for x in pair})
    sm = ra.per_subject_sums(d, allp)
    for a, b in PRIMARY:
        da = (mults @ sm[a].wrong.to_numpy(float)) / (mults @ sm[a].act.to_numpy(float))
        db = (mults @ sm[b].wrong.to_numpy(float)) / (mults @ sm[b].act.to_numpy(float))
        diff = da - db
        est = sm[a].wrong.sum() / sm[a].act.sum() - sm[b].wrong.sum() / sm[b].act.sum()
        p = min(1.0, 2 * min(np.mean(diff <= 0), np.mean(diff >= 0)) + 1 / B)
        ha = (mults @ sm[a].hit.to_numpy(float)) / (mults @ sm[a].dream.to_numpy(float))
        hb = (mults @ sm[b].hit.to_numpy(float)) / (mults @ sm[b].dream.to_numpy(float))
        pr.append({"a": a, "b": b, "diff_wrong_pts": 100 * est, "lo": 100 * np.percentile(diff, 2.5),
                   "hi": 100 * np.percentile(diff, 97.5), "p_boot": p,
                   "diff_recall_pts": 100 * (np.mean(ha - hb) if False else (sm[a].hit.sum() / sm[a].dream.sum() - sm[b].hit.sum() / sm[b].dream.sum())),
                   "recall_lo": 100 * np.percentile(ha - hb, 2.5), "recall_hi": 100 * np.percentile(ha - hb, 97.5)})
    pr = pd.DataFrame(pr)
    pr["p_holm"] = holm(pr.p_boot)
    pr.to_csv(ROOT / "results/stats_primary.csv", index=False)
    pd.set_option("display.width", 220)
    print(pr.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
