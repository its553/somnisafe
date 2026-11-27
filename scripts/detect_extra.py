"""Detection AUROC by evaluation scheme for extra predictors, on the same splits as the paper:
stage only, EEG features, stage + EEG (logistic regression), EEG with the strict label
definition, and the 1D CNN on raw windows.

Usage: python scripts/detect_extra.py [--cnn]
Writes results/detect_extra.csv (one row per predictor x scheme x fold x seed).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_detection import META  # noqa: E402
from somnisafe.models import fit_predict  # noqa: E402
from somnisafe.records import annotate  # noqa: E402
from somnisafe.splits import leave_one_lab_out, random_splits, subject_splits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--max-folds", type=int, default=99, help="random/subject folds per seed")
    args = ap.parse_args()
    df = annotate(pd.read_parquet(ROOT / "data/cache/features_w30.parquet").reset_index(drop=True), ROOT)
    feat = [c for c in df.columns if c not in META + ["experience", "file"]]
    y = df.label.to_numpy(int)
    S = pd.get_dummies(df.stage).to_numpy(float)
    preds = {"Stage only": S, "EEG": df[feat].to_numpy(float),
             "Stage + EEG": np.c_[df[feat].to_numpy(float), S]}
    strict = (df.experience != "without recall").to_numpy()
    if args.cnn:
        from somnisafe.cnn import fit_predict_cnn
        W = np.load(ROOT / "data/cache/windows_w30.npz")["X"]
        preds = {"CNN": W}
    rows = []
    for seed in range(args.seeds):
        splits = [("random", s) for s in random_splits(df, seed=seed)][:args.max_folds] + \
                 [("subject", s) for s in subject_splits(df, seed=seed)][:args.max_folds] + \
                 [("lolo", s) for s in leave_one_lab_out(df, seed=seed)]
        for scheme, sp in splits:
            te = sp["test"]
            for name, Z in preds.items():
                if name == "CNN":
                    p = fit_predict_cnn(Z[sp["train"]], y[sp["train"]], [Z[te]], seed=seed)[0]
                else:
                    p = fit_predict("logreg", Z[sp["train"]], y[sp["train"]], [Z[te]], seed=seed)[0][:, 1]
                yt = y[te]
                ok = (yt == 0).sum() >= 10 and (yt == 1).sum() >= 10
                rows.append({"pred": name, "scheme": scheme, "fold": sp["fold"], "seed": seed,
                             "eligible": ok, "auroc": roc_auc_score(yt, p) if ok else np.nan})
                if name == "EEG":  # strict label definition: train and test without "without recall"
                    tr = sp["train"][strict[sp["train"]]]
                    te2 = te[strict[te]]
                    p2 = fit_predict("logreg", Z[tr], y[tr], [Z[te2]], seed=seed)[0][:, 1]
                    y2 = y[te2]
                    ok2 = (y2 == 0).sum() >= 10 and (y2 == 1).sum() >= 10
                    rows.append({"pred": "EEG, strict labels", "scheme": scheme, "fold": sp["fold"],
                                 "seed": seed, "eligible": ok2,
                                 "auroc": roc_auc_score(y2, p2) if ok2 else np.nan})
        print("seed", seed, "done", flush=True)
    r = pd.DataFrame(rows)
    out = ROOT / ("results/detect_cnn.csv" if args.cnn else "results/detect_extra.csv")
    r.to_csv(out, index=False)
    s = r[r.eligible].groupby(["pred", "scheme", "seed"]).auroc.mean().groupby(["pred", "scheme"]).agg(["mean", "std"])
    print(s.round(3).unstack("scheme").to_string())


if __name__ == "__main__":
    main()
