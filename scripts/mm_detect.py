"""Which modalities transfer across labs?

For each modality set (stage, central/frontal EEG, posterior EEG, EOG, EMG, and fusions)
reports, on the same splits as the paper:
  - AUROC under random awakenings, held-out subjects and held-out labs (logistic regression)
  - within-stage held-out-lab AUROC (mean over stages with >= 10 per class in the test lab)
  - lab identification balanced accuracy (subject-grouped 5-fold CV, chance 1/7)
Modality-specific AUROCs use only test awakenings where the modality was recorded.
Late fusion: one model per modality, logits averaged over the modalities available for each
awakening (no imputation of missing modalities).

Usage: python scripts/mm_detect.py [--seeds 5]
Writes results/mm_detect.csv (per fold) and results/mm_transfer.csv (summary table).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from somnisafe.models import fit_predict  # noqa: E402
from somnisafe.splits import leave_one_lab_out, random_splits, subject_splits  # noqa: E402

META = ["dataset", "lab", "subject", "case", "label", "stage"]


def modality_columns(df: pd.DataFrame) -> dict:
    c = df.columns
    cf = [x for x in c if x.startswith(("central__", "frontal__"))]
    post = [x for x in c if x.startswith("posterior__")] + ["mm__post_front_delta", "mm__post_front_beta"]
    eog = [x for x in c if x.startswith("eog__")]
    emg = [x for x in c if x.startswith("emg__")]
    return {"EEG central/frontal": cf, "EEG posterior": post, "EOG": eog, "EMG": emg}


def design(df):
    mods = modality_columns(df)
    S = pd.get_dummies(df.stage).to_numpy(float)
    F = lambda cols: df[cols].to_numpy(float)  # noqa: E731
    avail = {m: df[cols].notna().any(axis=1).to_numpy() for m, cols in mods.items()}
    allphys = sum(mods.values(), [])
    sets = {"Stage": (S, None), **{m: (F(cols), m) for m, cols in mods.items()},
            "EEG all": (F(mods["EEG central/frontal"] + mods["EEG posterior"]), None),
            "PSG early fusion": (F(allphys), None),
            "PSG + stage": (np.c_[F(allphys), S], None)}
    return sets, mods, avail, S


def late_fusion(df, mods, avail, tr, te, y, seed, with_stage=False):
    S = pd.get_dummies(df.stage).to_numpy(float)
    z, k = np.zeros(len(te)), np.zeros(len(te))
    blocks = [(df[c].to_numpy(float), avail[m]) for m, c in mods.items()]
    if with_stage:
        blocks.append((S, np.ones(len(df), bool)))
    for X, av in blocks:
        trm = tr[av[tr]]
        if len(np.unique(y[trm])) < 2:
            continue
        p = fit_predict("logreg", X[trm], y[trm], [X[te]], seed=seed)[0][:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        m = av[te]
        z[m] += np.log(p[m] / (1 - p[m]))
        k[m] += 1
    return 1 / (1 + np.exp(-z / np.maximum(k, 1)))


def within_stage_auc(y, p, stage):
    out = []
    for s in np.unique(stage):
        m = stage == s
        if (y[m] == 0).sum() >= 10 and (y[m] == 1).sum() >= 10:
            out.append(roc_auc_score(y[m], p[m]))
    return np.mean(out) if out else np.nan


def lab_id(X, lab, subj):
    accs = []
    for seed in range(3):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.empty(len(lab), dtype=object)
        for tr, te in cv.split(X, lab, groups=subj):
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=3000, class_weight="balanced"))
            pred[te] = m.fit(X[tr], lab[tr]).predict(X[te])
        accs.append(balanced_accuracy_score(lab, pred))
    return float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--max-folds", type=int, default=3)
    args = ap.parse_args()
    df = pd.read_parquet(ROOT / "data/cache/features_mm_w30.parquet").reset_index(drop=True)
    y = df.label.to_numpy(int)
    stage = df.stage.astype(str).to_numpy()
    sets, mods, avail, S = design(df)
    rows = []
    for seed in range(args.seeds):
        splits = [("random", s) for s in random_splits(df, seed=seed)][:args.max_folds] + \
                 [("subject", s) for s in subject_splits(df, seed=seed)][:args.max_folds] + \
                 [("lolo", s) for s in leave_one_lab_out(df, seed=seed)]
        for scheme, sp in splits:
            tr, te = np.r_[sp["train"], sp["cal"]], sp["test"]
            preds = {}
            for name, (X, mod) in sets.items():
                trm = tr if mod is None else tr[avail[mod][tr]]
                preds[name] = (fit_predict("logreg", X[trm], y[trm], [X[te]], seed=seed)[0][:, 1], mod)
            preds["PSG late fusion"] = (late_fusion(df, mods, avail, tr, te, y, seed), None)
            preds["PSG + stage, late"] = (late_fusion(df, mods, avail, tr, te, y, seed, True), None)
            for name, (p, mod) in preds.items():
                m = np.ones(len(te), bool) if mod is None else avail[mod][te]
                yt, pt = y[te][m], p[m]
                ok = (yt == 0).sum() >= 10 and (yt == 1).sum() >= 10
                rows.append({"set": name, "scheme": scheme, "fold": sp["fold"], "seed": seed,
                             "eligible": ok, "n": int(m.sum()),
                             "auroc": roc_auc_score(yt, pt) if ok else np.nan,
                             "auroc_within_stage": within_stage_auc(yt, pt, stage[te][m]) if scheme == "lolo" else np.nan})
        print("seed", seed, "done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "results/mm_detect.csv", index=False)

    e = r[r.eligible]
    auc = e.groupby(["set", "scheme", "seed"]).auroc.mean().groupby(["set", "scheme"]).agg(["mean", "std"]).unstack("scheme")
    ws = e[e.scheme == "lolo"].groupby(["set", "seed"]).auroc_within_stage.mean().groupby("set").agg(["mean", "std"])
    lab = df.lab.astype(str).to_numpy()
    subj = (df.dataset + "/" + df.subject).to_numpy()
    lid = {}
    for name, (X, mod) in sets.items():
        m = np.ones(len(df), bool) if mod is None else avail[mod]
        lid[name] = lab_id(X[m], lab[m], subj[m])
    out = pd.DataFrame({
        "random": auc[("mean", "random")], "subject": auc[("mean", "subject")],
        "lab": auc[("mean", "lolo")], "lab_sd": auc[("std", "lolo")],
        "lab_within_stage": ws["mean"], "lab_id_bacc": pd.Series(lid)})
    out["drop_random_to_lab"] = out.random - out.lab
    out.to_csv(ROOT / "results/mm_transfer.csv")
    pd.set_option("display.width", 200)
    print(out.round(3).to_string())
    per_lab = e[e.scheme == "lolo"].groupby(["set", "fold"]).auroc.mean().unstack("fold")
    per_lab.to_csv(ROOT / "results/mm_perlab_auroc.csv")
    print(per_lab.round(2).to_string())


if __name__ == "__main__":
    main()
