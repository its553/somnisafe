"""Per-site guarantees, matched act-rate comparison and per-lab budget rule.

1. Site table: for each gate at eps, how many held-out labs it acts in, how many of those meet
   eps (point estimate, and 95% subject-bootstrap upper bound), and the worst lab.
2. Matched act rate: at the same share of awakenings acted on, is ranking by the EEG/PSG
   score (locally Platt-scaled) better than ranking by the local dream prior alone?
   Risk-coverage curves pooled over labs and seeds, with subject-bootstrap CIs.
3. Budget rule per lab: smallest local calibration share at which a gate meets eps in that lab.

Usage: python scripts/site_analysis.py --tag mm_late_all_stage [--eps 0.1]
Writes results/site_<tag>_{guarantees,matched,budget_perlab}.csv
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ra", ROOT / "scripts/rev_analysis.py")
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)


def guarantees(d, pols, eps):
    pl = ra.per_lab(d, pols).reset_index(drop=True)
    rows = []
    for p, g in pl.groupby("policy"):
        acting = g[(g.n_act >= 5) & (g.n_test_mean >= 30)]  # TWC (24 awakenings) excluded
        meet = acting[acting.wrong <= eps]
        meet_ci = acting[acting.wrong_hi <= eps]
        worst = acting.loc[acting.wrong.idxmax()] if len(acting) else None
        rows.append({"policy": p, "labs_acting": len(acting), "labs_meet": len(meet),
                     "labs_meet_ci": len(meet_ci),
                     "worst_lab": worst.lab if worst is not None else "",
                     "worst_wrong": worst.wrong if worst is not None else np.nan,
                     "labs": ";".join(f"{r.lab}:{r.wrong:.2f}/{r.act_rate:.2f}" for r in acting.itertuples())})
    return pd.DataFrame(rows), pl


def risk_at_rate(d, score, rate, rng=None):
    """Act on the top `rate` share of each seed's pooled test awakenings by `score`."""
    wrong = acts = 0
    for _, g in d.groupby("seed"):
        s = g[score].to_numpy() + (rng.uniform(0, 1e-9, len(g)) if rng is not None else 0)
        k = int(round(rate * len(g)))
        if k == 0:
            continue
        top = np.argsort(-s)[:k]
        wrong += (g.y.to_numpy()[top] == 0).sum()
        acts += k
    return wrong / acts if acts else np.nan


def matched(d, rates=np.arange(0.05, 0.61, 0.05), B=200):
    rng = np.random.default_rng(0)
    d = d.copy().reset_index(drop=True)
    d["score_prior"] = d.pi_loc + rng.uniform(0, 1e-6, len(d))  # ties broken at random
    d["score_shift"] = 1 / (1 + np.exp(-(np.log(d.p / (1 - d.p)) + np.log(d.pi_loc / (1 - d.pi_loc)))))
    scores = {"Local prior only": "score_prior", "Detector + local Platt": "p_platt",
              "Detector + prior shift": "score_shift", "Detector, uncalibrated": "p"}
    subj = (d.lab + "|" + d.subject).to_numpy()
    rows_of = pd.Series(np.arange(len(d))).groupby(subj).apply(np.array).to_dict()
    lab_subj = {lab: np.unique(subj[d.lab.to_numpy() == lab]) for lab in d.lab.unique()}
    boots = []
    for b in range(B):
        idx = np.concatenate([rows_of[s] for lab, ss in lab_subj.items() for s in rng.choice(ss, len(ss))])
        boots.append(d.iloc[idx])
    rows = []
    for rate in rates:
        for name, sc in scores.items():
            bs = [risk_at_rate(db, sc, rate) for db in boots]
            rows.append({"rate": rate, "score": name, "wrong": risk_at_rate(d, sc, rate),
                         "lo": np.nanpercentile(bs, 2.5), "hi": np.nanpercentile(bs, 97.5)})
    return pd.DataFrame(rows)


def matched_per_lab(d, labs=("Noreika", "Wamsley", "DeGennaro"), rates=np.arange(0.1, 1.01, 0.1), B=500):
    """Within one site the prior ranks all awakenings equally, so acting on a share r by the
    prior errs at the site's no-dream rate; the detector (local Platt) ranks within the site."""
    rng = np.random.default_rng(0)
    rows = []
    for lab in labs:
        g = d[d.lab == lab].reset_index(drop=True)
        subj = g.subject.to_numpy()
        us = np.unique(subj)
        idx_of = {u: np.flatnonzero(subj == u) for u in us}
        boots = [g.iloc[np.concatenate([idx_of[u] for u in rng.choice(us, len(us))])] for _ in range(B)]
        for r in rates:
            est = risk_at_rate(g, "p_platt", r)
            bs = [risk_at_rate(b, "p_platt", r) for b in boots]
            rows.append({"lab": lab, "rate": r, "wrong": est, "lo": np.nanpercentile(bs, 2.5),
                         "hi": np.nanpercentile(bs, 97.5), "base": (g.y == 0).mean()})
    return pd.DataFrame(rows)


def budget_per_lab(d0, pols, eps):
    rows = []
    for (frac, lab), g in d0.groupby(["frac", "lab"]):
        n_subj = g.groupby("seed").n_loc_subj.first().median()
        for p in pols:
            a = g[p].astype(bool)
            rows.append({"frac": frac, "lab": lab, "loc_subj": n_subj, "policy": p,
                         "act_rate": a.mean(), "wrong": ((a) & (g.y == 0)).sum() / max(a.sum(), 1),
                         "n_act": int(a.sum())})
    b = pd.DataFrame(rows)
    rule = []
    for (lab, p), g in b.groupby(["lab", "policy"]):
        ok = g[(g.n_act >= 5) & (g.wrong <= eps)].sort_values("frac")
        rule.append({"lab": lab, "policy": p, "min_loc_subj": ok.loc_subj.iloc[0] if len(ok) else np.nan,
                     "min_frac": ok.frac.iloc[0] if len(ok) else np.nan})
    return b, pd.DataFrame(rule)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="mm_late_all_stage")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--frac", type=float, default=0.3)
    args = ap.parse_args()
    d0 = pd.read_parquet(ROOT / f"results/rev_{args.tag}_decisions.parquet")
    d = d0[np.isclose(d0.frac, args.frac)].reset_index(drop=True)
    pols = [c for c in d.columns if "|" in c and (c.endswith(f"@{args.eps}") or "@" not in c)]
    g, pl = guarantees(d, pols, args.eps)
    g.to_csv(ROOT / f"results/site_{args.tag}_guarantees.csv", index=False)
    pl.to_csv(ROOT / f"results/site_{args.tag}_perlab_all.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(g.round(3).to_string(index=False))
    if "pi_loc" in d:
        m = matched(d)
        m.to_csv(ROOT / f"results/site_{args.tag}_matched.csv", index=False)
        ml = matched_per_lab(d)
        ml.to_csv(ROOT / f"results/site_{args.tag}_matched_perlab.csv", index=False)
        print(ml.round(3).to_string(index=False))
        print(m.round(3).pivot(index="rate", columns="score", values="wrong").to_string())
    if d0.frac.nunique() > 1:
        bp = [f"local|{k}@{args.eps}" for k in ("SCP", "CS", "Threshold", "Prior-only", "Platt", "LTT")] + \
             [f"online|Feedback+local@{args.eps}"]
        b, rule = budget_per_lab(d0, [p for p in bp if p in d0], args.eps)
        b.to_csv(ROOT / f"results/site_{args.tag}_budget_perlab.csv", index=False)
        rule.to_csv(ROOT / f"results/site_{args.tag}_budget_rule.csv", index=False)
        print(rule.pivot(index="lab", columns="policy", values="min_loc_subj").to_string())


if __name__ == "__main__":
    main()
