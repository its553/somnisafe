"""Revision experiment: every gate on the SAME model and the SAME held-out-lab test subjects.

Per seed, held-out lab and local budget (share of the lab's subjects used at the site):
  source split: other labs -> train (75% of subjects) / other-lab calibration (25%)
  site split:   held-out lab -> local subjects (budget) / test subjects (rest)
Policies (target level eps for every gate):
  reference:  always act, argmax
  other-lab:  split CP, Mondrian CP, tuned threshold, conformal selection (BH)
  label-free: weighted split CP, weighted conformal selection (density ratio from a
              source-vs-site classifier on UNLABELLED local windows), prior shift (EM, BBSE)
  local:      prior-only, prior shift (local labels), local Platt, tuned threshold,
              split CP, Mondrian CP, conformal selection, retrain (+half the local subjects)
Writes results/rev_<tag>_decisions.parquet (one row per test awakening, a column per
policy x eps) and results/rev_<tag>_auroc.csv.

Usage: python scripts/revision.py [--model logreg|lgbm|cnn] [--labels all|strict] [--stage]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_detection import META, risk_threshold  # noqa: E402
from somnisafe.conformal import SplitConformal, gate_decision  # noqa: E402
from somnisafe.models import fit_predict  # noqa: E402
from somnisafe.records import annotate  # noqa: E402
from somnisafe.selection import (bbse_prior, conformal_selection, density_ratio,  # noqa: E402
                                 em_prior, platt, prior_shift, weighted_split_sets)

EPS = [0.05, 0.10]
EXTRA = ["experience", "file"]


def load(args):
    df = annotate(pd.read_parquet(ROOT / args.features).reset_index(drop=True), ROOT)
    win = None
    if args.model == "cnn":
        z = np.load(ROOT / "data/cache/windows_w30.npz")
        win = z["X"]
    if args.labels == "strict":  # experience vs no experience; drop "without recall"
        keep = (df.experience != "without recall").to_numpy()
        df, win = df[keep].reset_index(drop=True), (win[keep] if win is not None else None)
    feat = [c for c in df.columns if c not in META + EXTRA]
    X = df[feat].to_numpy(float)
    if args.stage:
        X = np.c_[X, pd.get_dummies(df["stage"]).to_numpy(float)]
    return df, X, win


def make_predictor(args, X, y, win):
    if args.model == "cnn":
        from somnisafe.cnn import fit_predict_cnn

        def pred(tr, evals, seed):
            return fit_predict_cnn(win[tr], y[tr], [win[e] for e in evals], seed=seed)
        return pred

    def pred(tr, evals, seed):
        return [p[:, 1] for p in fit_predict(args.model, X[tr], y[tr], [X[e] for e in evals], seed=seed)]
    return pred


def gates(p_srccal, y_srccal, p_loc, y_loc, p_te, w_srccal, w_te, eps):
    """All decisions for one level eps. Returns {policy: bool array over test}."""
    P = lambda p: np.c_[1 - p, p]  # noqa: E731
    out = {}
    for mond in (False, True):
        cp = SplitConformal(eps, mond).fit(P(p_srccal), y_srccal)
        out[f"other|{'MCP' if mond else 'SCP'}"] = gate_decision(cp.predict_sets(P(p_te)), 1)
    out["other|Threshold"] = p_te >= risk_threshold(p_srccal, y_srccal, eps)
    out["other|CS"] = conformal_selection(p_srccal, y_srccal, p_te, eps)
    # label-free site adaptation (unlabelled local windows only)
    out["free|wSCP"] = gate_decision(weighted_split_sets(P(p_srccal), y_srccal, P(p_te), eps,
                                                         w_srccal, w_te), 1)
    out["free|wCS"] = conformal_selection(p_srccal, y_srccal, p_te, eps, w_srccal, w_te)
    out["free|Prior EM"] = prior_shift(p_te, em_prior(p_loc)) >= 1 - eps
    out["free|Prior BBSE"] = prior_shift(p_te, bbse_prior(p_srccal, y_srccal, p_loc)) >= 1 - eps
    # labelled local subjects
    pi_loc = y_loc.mean()
    out["local|Prior-only"] = np.full(len(p_te), pi_loc >= 1 - eps)
    out["local|Prior shift"] = prior_shift(p_te, (y_loc.sum() + 1) / (len(y_loc) + 2)) >= 1 - eps
    out["local|Platt"] = platt(p_loc, y_loc, p_te) >= 1 - eps
    out["local|Threshold"] = p_te >= risk_threshold(p_loc, y_loc, eps)
    for mond in (False, True):
        cp = SplitConformal(eps, mond).fit(P(p_loc), y_loc)
        out[f"local|{'MCP' if mond else 'SCP'}"] = gate_decision(cp.predict_sets(P(p_te)), 1)
    out["local|CS"] = conformal_selection(p_loc, y_loc, p_te, eps)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/cache/features_w30.parquet")
    ap.add_argument("--model", default="logreg")
    ap.add_argument("--labels", default="all")
    ap.add_argument("--stage", action="store_true", help="add one-hot sleep stage to features")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--fracs", default="0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--no-retrain", action="store_true")
    args = ap.parse_args()
    fracs = [float(f) for f in args.fracs.split(",")]
    tag = f"{args.model}_{args.labels}" + ("_stage" if args.stage else "")
    df, X, win = load(args)
    y = df["label"].to_numpy(int)
    subj = (df.dataset + "/" + df.subject).to_numpy()
    labs = df["lab"].astype(str).to_numpy()
    pred = make_predictor(args, X, y, win)
    print(f"{tag}: n={len(df)} prev={y.mean():.3f}", flush=True)

    rows, auc_rows = [], []
    for seed in range(args.seeds):
        for lab in sorted(np.unique(labs)):
            site = np.flatnonzero(labs == lab)
            if len(np.unique(subj[site])) < 4:
                continue
            rest = np.flatnonzero(labs != lab)
            g = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
            a, b = next(g.split(rest, groups=subj[rest]))
            tr, srccal = rest[a], rest[b]
            assert not set(subj[tr]) & set(subj[srccal]) and lab not in set(labs[tr])
            p_srccal, p_site = pred(tr, [srccal, site], seed)
            p_of = dict(zip(site, p_site))
            for frac in fracs:
                g2 = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
                ti, li = next(g2.split(site, groups=subj[site]))
                te, loc = site[ti], site[li]
                assert not set(subj[te]) & set(subj[loc])
                p_te = np.array([p_of[i] for i in te])
                p_loc = np.array([p_of[i] for i in loc])
                w_srccal, w_te = density_ratio(X[srccal], X[loc], [X[srccal], X[te]])
                rec = pd.DataFrame({"seed": seed, "frac": frac, "lab": lab, "idx": te,
                                    "subject": subj[te], "y": y[te], "p": p_te,
                                    "n_loc": len(loc), "n_loc_subj": len(np.unique(subj[loc])),
                                    "n_loc_c0": int((y[loc] == 0).sum())})
                for eps in EPS:
                    for k, v in gates(p_srccal, y[srccal], p_loc, y[loc], p_te,
                                      w_srccal, w_te, eps).items():
                        rec[f"{k}@{eps}"] = v
                rec["ref|Always"] = True
                rec["ref|Argmax"] = p_te >= 0.5
                auc = {"seed": seed, "frac": frac, "lab": lab, "n_te": len(te),
                       "auroc": roc_auc_score(y[te], p_te) if len(np.unique(y[te])) == 2 else np.nan}
                # retrain with half of the local subjects, calibrate on the other half
                if not args.no_retrain and len(np.unique(subj[loc])) >= 2:
                    g3 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
                    la, lb = next(g3.split(loc, groups=subj[loc]))
                    p_lb, p_te2 = pred(np.r_[tr, loc[la]], [loc[lb], te], seed)
                    yb = y[loc[lb]]
                    for eps in EPS:
                        cp = SplitConformal(eps).fit(np.c_[1 - p_lb, p_lb], yb)
                        rec[f"local|Retrain+SCP@{eps}"] = gate_decision(
                            cp.predict_sets(np.c_[1 - p_te2, p_te2]), 1)
                        rec[f"local|Retrain+CS@{eps}"] = conformal_selection(p_lb, yb, p_te2, eps)
                    auc["auroc_retrain"] = (roc_auc_score(y[te], p_te2)
                                            if len(np.unique(y[te])) == 2 else np.nan)
                rows.append(rec)
                auc_rows.append(auc)
            print(f"seed {seed} {lab} done", flush=True)
    d = pd.concat(rows, ignore_index=True)
    d.to_parquet(ROOT / f"results/rev_{tag}_decisions.parquet")
    pd.DataFrame(auc_rows).to_csv(ROOT / f"results/rev_{tag}_auroc.csv", index=False)
    print("saved", d.shape)


if __name__ == "__main__":
    main()
