"""Summaries of results/rev_<tag>_decisions.parquet.

Pooled metrics over held-out labs and seeds (total wrong triggers / total actions), with
95% CIs from a subject-level cluster bootstrap stratified by lab (all seeds' rows of a
resampled subject move together). Base-rate-adjusted error ratio:
    R = wrong triggers / sum_lab(actions_lab * no-dream rate_lab)
i.e. observed errors relative to a gate that acted on the same number of awakenings in each
lab at random. R < 1 means the gate selects within labs better than the lab's base rate.

Usage: python scripts/rev_analysis.py [--tag logreg_all] [--frac 0.3]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
B = 2000


def per_subject_sums(d: pd.DataFrame, pols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Sums per (lab, subject) of acts, wrong acts, dream acts and expected wrong acts."""
    base0 = d.groupby(["seed", "lab"]).y.transform(lambda s: (s == 0).mean())
    keys = d.lab + "|" + d.subject
    out = {}
    for p in pols:
        a = d[p].astype(bool)
        t = pd.DataFrame({"k": keys, "lab": d.lab, "act": a, "wrong": a & (d.y == 0),
                          "hit": a & (d.y == 1), "exp": a * base0, "dream": d.y == 1, "n": 1})
        out[p] = t.groupby(["lab", "k"]).sum(numeric_only=True)
    return out


def boot_index(index: pd.MultiIndex, rng) -> np.ndarray:
    """Multiplicity of each (lab, subject) in one stratified bootstrap replicate."""
    labs = index.get_level_values(0).to_numpy()
    mult = np.zeros(len(index))
    for lab in np.unique(labs):
        pos = np.flatnonzero(labs == lab)
        mult[pos] = np.bincount(rng.integers(0, len(pos), len(pos)), minlength=len(pos))
    return mult


def summarise(sums: dict, pols: list[str], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = next(iter(sums.values())).index
    mults = np.array([boot_index(idx, rng) for _ in range(B)])  # (B, n_subj)
    rows = []
    for p in pols:
        s = sums[p]
        A, W, H, E, D, N = (s[c].to_numpy(float) for c in ("act", "wrong", "hit", "exp", "dream", "n"))
        with np.errstate(invalid="ignore", divide="ignore"):
            err_b = (mults @ W) / (mults @ A)
            ratio_b = (mults @ W) / (mults @ E)
        rows.append({"policy": p, "act_rate": A.sum() / N.sum(), "wrong": W.sum() / max(A.sum(), 1),
                     "wrong_lo": np.nanpercentile(err_b, 2.5), "wrong_hi": np.nanpercentile(err_b, 97.5),
                     "recall": H.sum() / D.sum(), "ratio": W.sum() / E.sum() if E.sum() else np.nan,
                     "ratio_lo": np.nanpercentile(ratio_b, 2.5), "ratio_hi": np.nanpercentile(ratio_b, 97.5),
                     "n_act": int(A.sum())})
    return pd.DataFrame(rows)


def paired(d: pd.DataFrame, a: str, b: str, sums: dict) -> dict:
    """Other-lab vs local: per (lab, seed) wrong-trigger rates, Wilcoxon over pairs where
    both acted, and a bootstrap CI of the pooled difference (same resamples)."""
    g = d.groupby(["lab", "seed"])
    ra = g.apply(lambda x: (x[a] & (x.y == 0)).sum() / x[a].sum() if x[a].sum() else np.nan)
    rb = g.apply(lambda x: (x[b] & (x.y == 0)).sum() / x[b].sum() if x[b].sum() else np.nan)
    ok = ra.notna() & rb.notna()
    stat = wilcoxon(ra[ok], rb[ok]) if ok.sum() >= 6 else None
    rng = np.random.default_rng(1)
    idx = sums[a].index
    mults = np.array([boot_index(idx, rng) for _ in range(B)])
    da = (mults @ sums[a].wrong.to_numpy(float)) / (mults @ sums[a].act.to_numpy(float))
    db = (mults @ sums[b].wrong.to_numpy(float)) / (mults @ sums[b].act.to_numpy(float))
    diff = da - db
    return {"a": a, "b": b, "pairs": int(ok.sum()), "median_diff": float((ra - rb)[ok].median()),
            "wilcoxon_p": float(stat.pvalue) if stat else np.nan,
            "pooled_diff": float(sums[a].wrong.sum() / sums[a].act.sum() - sums[b].wrong.sum() / sums[b].act.sum()),
            "diff_lo": float(np.nanpercentile(diff, 2.5)), "diff_hi": float(np.nanpercentile(diff, 97.5))}


def per_lab(d: pd.DataFrame, pols: list[str]) -> pd.DataFrame:
    rows = []
    for lab, g in d.groupby("lab"):
        sums = per_subject_sums(g, pols)
        s = summarise(sums, pols)
        s.insert(0, "lab", lab)
        s["n_test_mean"] = len(g) / g.seed.nunique()
        s["no_dream"] = (g.y == 0).mean()
        s["auroc"] = np.nan
        rows.append(s)
    return pd.concat(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="logreg_all")
    ap.add_argument("--frac", type=float, default=0.3)
    args = ap.parse_args()
    d0 = pd.read_parquet(ROOT / f"results/rev_{args.tag}_decisions.parquet")
    pols = [c for c in d0.columns if "|" in c]
    d = d0[np.isclose(d0.frac, args.frac)].reset_index(drop=True)
    sums = per_subject_sums(d, pols)
    s = summarise(sums, pols)
    s.to_csv(ROOT / f"results/rev_{args.tag}_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"== {args.tag}, local share {args.frac}: n test rows {len(d)} "
          f"({d.seed.nunique()} seeds), no-dream rate {(d.y == 0).mean():.3f}")
    print(s.round(3).to_string(index=False))

    pr = []
    for eps in (0.05, 0.1):
        for a, b in [("other|SCP", "local|SCP"), ("other|CS", "local|CS"),
                     ("local|SCP", "local|Prior-only"), ("local|CS", "local|Prior-only"),
                     ("free|wCS", "other|CS"), ("online|Feedback", "other|SCP"),
                     ("online|Feedback+local", "local|SCP"), ("online|Feedback+local", "local|Prior-only")]:
            if f"{a}@{eps}" in d and f"{b}@{eps}" in d:
                pr.append({"eps": eps, **paired(d, f"{a}@{eps}", f"{b}@{eps}", sums)})
    pr = pd.DataFrame(pr)
    pr.to_csv(ROOT / f"results/rev_{args.tag}_paired.csv", index=False)
    print("\nPaired comparisons (a - b):")
    print(pr.round(4).to_string(index=False))

    key = [p for p in pols if p.split("@")[0] in ("ref|Always", "other|SCP", "other|CS", "local|SCP",
                                                    "local|CS", "local|Prior-only", "local|Platt",
                                                    "local|Threshold", "free|wSCP", "free|Prior EM",
                                                    "online|Feedback", "online|Feedback+local",
                                                    "local|LTT", "other|LTT", "free|WCS")
           and (p.endswith("@0.1") or "@" not in p)]
    pl = per_lab(d, key)
    auc = pd.read_csv(ROOT / f"results/rev_{args.tag}_auroc.csv")
    auc = auc[np.isclose(auc.frac, args.frac)].groupby("lab").auroc.mean()
    pl["auroc"] = pl.lab.map(auc)
    pl.to_csv(ROOT / f"results/rev_{args.tag}_perlab.csv", index=False)
    print("\nPer lab (eps 0.1):")
    print(pl[["lab", "policy", "n_test_mean", "no_dream", "auroc", "act_rate", "wrong", "wrong_lo",
              "wrong_hi", "ratio"]].round(3).to_string(index=False))

    # budget table over local shares
    bud = []
    for frac, g in d0.groupby("frac"):
        sm = per_subject_sums(g, pols)
        ss = summarise(sm, [p for p in pols if p.split("@")[0] in
                            ("local|SCP", "local|CS", "local|MCP", "local|Prior-only", "local|Threshold")])
        meta = g.groupby(["seed", "lab"])[["n_loc", "n_loc_subj", "n_loc_c0"]].first().median()
        for _, r in ss.iterrows():
            bud.append({"frac": frac, "loc_subj": meta.n_loc_subj, "loc_n": meta.n_loc,
                        "loc_c0": meta.n_loc_c0, **r.to_dict()})
    bud = pd.DataFrame(bud)
    bud.to_csv(ROOT / f"results/rev_{args.tag}_budget.csv", index=False)
    print("\nBudget:")
    print(bud[["frac", "loc_subj", "loc_n", "loc_c0", "policy", "act_rate", "wrong", "wrong_lo",
               "wrong_hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
