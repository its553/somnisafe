"""Run random (leaky) and leave-one-lab-out (strict) detection plus the conformal gate.

Usage:
  python scripts/run_detection.py --features data/cache/features_w30.parquet
  python scripts/run_detection.py --synthetic        # dry run, no data needed

Outputs (results/):
  preds_<tag>.parquet   per-awakening test probabilities for every split/model/seed
  detection_<tag>.csv   balanced acc, macro-F1, AUROC, ECE per fold
  gate_<tag>.csv        coverage, set size, act rate, act error per fold x alpha x mondrian
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from somnisafe.conformal import SplitConformal, gate_decision  # noqa: E402
from somnisafe.metrics import detection_metrics, gate_metrics  # noqa: E402
from somnisafe.models import fit_predict  # noqa: E402
from somnisafe.splits import (assert_disjoint, leave_one_lab_out, random_splits,
                              subject_splits, leave_one_lab_out_sitecal)  # noqa: E402

META = ["dataset", "lab", "subject", "case", "label", "stage"]
ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
RISKS = [0.05, 0.10, 0.15, 0.20]  # target wrong-trigger rate for the threshold baseline


def risk_threshold(p_cal1: np.ndarray, y_cal: np.ndarray, eps: float) -> float:
    """Smallest threshold t whose calibration wrong-trigger rate (among p >= t) is <= eps.
    Returns inf (never act) when no threshold meets the target."""
    order = np.argsort(-p_cal1)
    wrong = np.cumsum(y_cal[order] == 0) / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(wrong <= eps)
    return float(p_cal1[order][ok.max()]) if ok.size else np.inf


def synthetic(n_labs=6, seed=0) -> pd.DataFrame:
    """Labs differ in feature offsets (domain shift) and label prevalence."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_labs):
        shift = rng.normal(0, 0.8, 22)
        prev = rng.uniform(0.5, 0.85)
        for s in range(rng.integers(10, 30)):
            subj = rng.normal(0, 0.6, 22)
            for _ in range(rng.integers(3, 12)):
                y = int(rng.random() < prev)
                x = shift + subj + rng.normal(0, 1, 22) + 0.5 * y * np.r_[np.ones(4), np.zeros(18)]
                rows.append({"dataset": f"L{d}", "subject": f"s{s}", "case": "", "label": y,
                             "stage": "REM", **{f"f{i}": v for i, v in enumerate(x)}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--stage", default=None, help="e.g. REM to restrict to REM awakenings")
    ap.add_argument("--models", default="logreg,lgbm")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    df = synthetic() if args.synthetic else pd.read_parquet(args.features)
    if args.stage:
        df = df[df["stage"].astype(str).str.upper() == args.stage.upper()]
    df = df.reset_index(drop=True)
    tag = args.tag or ("synthetic" if args.synthetic else Path(args.features).stem) + (
        f"_{args.stage}" if args.stage else "")
    feat_cols = [c for c in df.columns if c not in META]
    X, y = df[feat_cols].to_numpy(float), df["label"].to_numpy(int)
    n_labs = df["lab"].nunique() if "lab" in df else df.dataset.nunique()
    print(f"{tag}: n={len(df)} labs={n_labs} subjects="
          f"{(df.dataset + '/' + df.subject).nunique()} features={len(feat_cols)} prev={y.mean():.2f}")

    preds, det_rows, gate_rows = [], [], []
    for seed in range(args.seeds):
        splits = [("random", s) for s in random_splits(df, seed=seed)] + \
                 [("subject", s) for s in subject_splits(df, seed=seed)] + \
                 [("lolo", s) for s in leave_one_lab_out(df, seed=seed)] + \
                 [("lolo_site", s) for s in leave_one_lab_out_sitecal(df, seed=seed)]
        for scheme, sp in splits:
            if scheme in ("lolo", "lolo_site"):
                tr_labs = set(df["lab"].astype(str).to_numpy()[sp["train"]])
                assert sp["test_lab"] not in tr_labs, f"lab leak in {sp['fold']}"
            if scheme == "lolo":
                assert_disjoint(df, sp, "dataset")
            if scheme in ("lolo", "subject", "lolo_site"):
                assert_disjoint(df, sp, "subject")
            if len(np.unique(y[sp["train"]])) < 2:
                continue
            for model in args.models.split(","):
                p_cal, p_te = fit_predict(model, X[sp["train"]], y[sp["train"]],
                                          [X[sp["cal"]], X[sp["test"]]], seed=seed)
                base = {"scheme": scheme, "fold": sp["fold"], "model": model, "seed": seed}
                det_rows.append({**base, **detection_metrics(y[sp["test"]], p_te[:, 1])})
                preds.append(pd.DataFrame({**base, "idx": sp["test"], "y": y[sp["test"]],
                                           "p1": p_te[:, 1]}))
                for mondrian in (False, True):
                    for a in ALPHAS:
                        cp = SplitConformal(a, mondrian).fit(p_cal, y[sp["cal"]])
                        sets = cp.predict_sets(p_te)
                        act = gate_decision(sets, target_class=1)
                        gate_rows.append({**base, "alpha": a, "mondrian": mondrian,
                                          "policy": "conformal",
                                          "n_cal_c0": int(cp.n_per_class_[0]),
                                          "n_cal_c1": int(cp.n_per_class_[1]),
                                          **gate_metrics(y[sp["test"]], sets, act)})
                # selective baseline: probability threshold tuned on calibration data
                for eps in RISKS:
                    t = risk_threshold(p_cal[:, 1], y[sp["cal"]], eps)
                    act = p_te[:, 1] >= t
                    gate_rows.append({**base, "alpha": eps, "mondrian": None, "policy": "threshold",
                                      **gate_metrics(y[sp["test"]], np.c_[~act, act], act)})
                # argmax policy for comparison (no abstention)
                act = p_te[:, 1] >= 0.5
                gate_rows.append({**base, "alpha": np.nan, "mondrian": None, "policy": "argmax",
                                  **gate_metrics(y[sp["test"]], np.c_[~act, act], act)})

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    pd.concat(preds).to_parquet(out / f"preds_{tag}.parquet")
    det = pd.DataFrame(det_rows)
    det.to_csv(out / f"detection_{tag}.csv", index=False)
    gate = pd.DataFrame(gate_rows)
    gate.to_csv(out / f"gate_{tag}.csv", index=False)

    print("\nDetection (mean over folds and seeds):")
    print(det.groupby(["scheme", "model"])[["bal_acc", "auroc", "macro_f1", "ece"]].mean().round(3))
    g = gate[gate.policy == "conformal"]
    print("\nGate, alpha=0.1:")
    print(g[g.alpha.round(2) == 0.10].groupby(["scheme", "model", "mondrian"])[
        ["coverage", "coverage_c0", "coverage_c1", "singleton_rate", "act_rate", "act_error"]
    ].mean().round(3))
    print("\nThreshold baseline, target risk 0.1:")
    th = gate[(gate.policy == "threshold") & (gate.alpha.round(2) == 0.10)]
    print(th.groupby(["scheme", "model"])[["act_rate", "act_error", "target_recall"]].mean().round(3))
    print("\nArgmax (no gate):")
    print(gate[gate.policy == "argmax"].groupby(["scheme", "model"])[
        ["act_rate", "act_error"]].mean().round(3))


if __name__ == "__main__":
    main()
