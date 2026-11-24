"""How strongly do the features encode the laboratory, compared with dream presence?

1. Lab identification: multinomial logistic regression predicting the lab from the 22 features,
   evaluated with subject-grouped 5-fold CV (balanced accuracy vs chance = 1/7).
2. Feature shift: for each feature, the share of variance explained by lab (eta^2, one-way
   ANOVA) next to the standardised dream/no-dream difference within labs (Cohen's d, pooled).

Usage: python scripts/lab_shift.py [--features data/cache/features_w30.parquet]
Writes results/lab_shift_<tag>.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_detection import META  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/cache/features_w30.parquet")
    args = ap.parse_args()
    df = pd.read_parquet(ROOT / args.features).reset_index(drop=True)
    tag = Path(args.features).stem
    feat = [c for c in df.columns if c not in META]
    X = df[feat].to_numpy(float)
    lab = df["lab"].astype(str).to_numpy()
    subj = (df.dataset + "/" + df.subject).to_numpy()

    # 1. lab identification with subject-grouped CV
    accs = []
    for seed in range(5):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.empty(len(lab), dtype=object)
        for tr, te in cv.split(X, lab, groups=subj):
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=3000, class_weight="balanced"))
            pred[te] = m.fit(X[tr], lab[tr]).predict(X[te])
        accs.append(balanced_accuracy_score(lab, pred))
    n_labs = len(np.unique(lab))
    print(f"Lab identification: balanced accuracy {np.mean(accs):.3f} +- {np.std(accs):.3f} "
          f"(chance {1 / n_labs:.3f}, {n_labs} labs)")

    # 2. per-feature lab effect vs within-lab dream effect
    rows = []
    for f in feat:
        x = df[f].to_numpy(float)
        ok = ~np.isnan(x)
        xs, ls, ys = x[ok], lab[ok], df["label"].to_numpy()[ok]
        grand = xs.mean()
        ss_tot = ((xs - grand) ** 2).sum()
        ss_lab = sum(((xs[ls == g].mean() - grand) ** 2) * (ls == g).sum() for g in np.unique(ls))
        # within-lab standardised dream effect, pooled over labs with both classes
        ds, ws = [], []
        for g in np.unique(ls):
            a, b = xs[(ls == g) & (ys == 1)], xs[(ls == g) & (ys == 0)]
            if len(a) >= 5 and len(b) >= 5:
                sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                             / (len(a) + len(b) - 2))
                if sp > 0:
                    ds.append((a.mean() - b.mean()) / sp)
                    ws.append(len(a) + len(b))
        rows.append({"feature": f, "eta2_lab": ss_lab / ss_tot,
                     "d_dream_within_lab": float(np.average(ds, weights=ws)) if ds else np.nan})
    r = pd.DataFrame(rows).sort_values("eta2_lab", ascending=False)
    r.to_csv(ROOT / f"results/lab_shift_{tag}.csv", index=False)
    pd.set_option("display.width", 160)
    print(r.round(3).to_string(index=False))
    print(f"\nMedian eta2(lab) {r.eta2_lab.median():.3f}; median |d| dream {r.d_dream_within_lab.abs().median():.3f}; "
          f"max |d| {r.d_dream_within_lab.abs().max():.3f} ({r.loc[r.d_dream_within_lab.abs().idxmax(), 'feature']})")


if __name__ == "__main__":
    main()
