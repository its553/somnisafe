"""Feature-group ablations and per-lab results.

Feature groups (logistic regression, same splits as mm_detect): EEG band powers, EEG aperiodic,
EEG complexity (sample entropy, Hjorth), posterior-minus-frontal contrasts, EOG, EMG, stage.
For each: AUROC on random awakenings and held-out labs, within-stage held-out-lab AUROC and lab
identification. Per-lab table for the main detector and gates (local share 30%).

Usage: python scripts/feature_ablation.py -> results/ablation_groups.csv, results/perlab_main.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mm_detect import lab_id, within_stage_auc  # noqa: E402
from somnisafe.models import fit_predict  # noqa: E402
from somnisafe.splits import leave_one_lab_out, random_splits  # noqa: E402


def groups(df):
    c = df.columns
    eeg = [x for x in c if x.startswith(("central__", "frontal__", "posterior__"))]
    return {"EEG band powers": [x for x in eeg if "__rel_" in x],
            "EEG aperiodic": [x for x in eeg if "__ap_" in x],
            "EEG complexity": [x for x in eeg if "sampen" in x or "hjorth" in x],
            "Post.-front. contrasts": [x for x in c if x.startswith("mm__post_front")],
            "EOG": [x for x in c if x.startswith("eog__")],
            "EMG": [x for x in c if x.startswith("emg__")]}


def main():
    df = pd.read_parquet(ROOT / "data/cache/features_mm_w30.parquet").reset_index(drop=True)
    y = df.label.to_numpy(int)
    stage = df.stage.astype(str).to_numpy()
    labs = df.lab.astype(str).to_numpy()
    subj = (df.dataset + "/" + df.subject).to_numpy()
    S = pd.get_dummies(df.stage).to_numpy(float)
    sets = {k: df[v].to_numpy(float) for k, v in groups(df).items()}
    sets["Stage"] = S
    rows = []
    for name, X in sets.items():
        avail = ~np.all(np.isnan(X), axis=1) if name != "Stage" else np.ones(len(df), bool)
        res = {"random": [], "lab": [], "within": []}
        for seed in range(3):
            for sp in list(random_splits(df, seed=seed))[:3]:
                tr, te = np.r_[sp["train"], sp["cal"]], sp["test"]
                tr, te = tr[avail[tr]], te[avail[te]]
                p = fit_predict("logreg", X[tr], y[tr], [X[te]], seed=seed)[0][:, 1]
                res["random"].append(roc_auc_score(y[te], p))
        for sp in leave_one_lab_out(df, seed=0):
            tr, te = np.r_[sp["train"], sp["cal"]], sp["test"]
            tr, te = tr[avail[tr]], te[avail[te]]
            if (y[te] == 0).sum() < 10 or (y[te] == 1).sum() < 10:
                continue
            p = fit_predict("logreg", X[tr], y[tr], [X[te]], seed=0)[0][:, 1]
            res["lab"].append(roc_auc_score(y[te], p))
            res["within"].append(within_stage_auc(y[te], p, stage[te]))
        rows.append({"group": name, "n_features": X.shape[1], "random": np.mean(res["random"]),
                     "held_out_lab": np.mean(res["lab"]), "within_stage": np.nanmean(res["within"]),
                     "lab_id": lab_id(X[avail], labs[avail], subj[avail])})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results/ablation_groups.csv", index=False)

    d = pd.read_parquet(ROOT / "results/rev_mm_late_all_stage_decisions.parquet")
    d = d[np.isclose(d.frac, 0.3)]
    pl = []
    for lab, g in d.groupby("lab"):
        row = {"lab": lab, "test_awakenings_per_seed": len(g) / 5, "test_subjects": g.subject.nunique(),
               "no_dream": (g.y == 0).mean(),
               "auroc": np.mean([roc_auc_score(x.y, x.p) for _, x in g.groupby("seed") if x.y.nunique() == 2])
               if (g.y == 0).sum() / 5 >= 10 else np.nan}
        for gate in ("other|SCP@0.1", "local|SCP@0.1", "local|Prior-only@0.1", "online|Feedback@0.1", "online|Feedback+local@0.1"):
            a = g[gate].astype(bool)
            row[f"{gate}|act"] = a.mean()
            row[f"{gate}|wrong"] = (a & (g.y == 0)).sum() / a.sum() if a.sum() else np.nan
            row[f"{gate}|recall"] = (a & (g.y == 1)).sum() / (g.y == 1).sum()
        pl.append(row)
    pl = pd.DataFrame(pl)
    pl.to_csv(ROOT / "results/perlab_main.csv", index=False)
    pd.set_option("display.width", 250)
    print(pl.round(3).T.to_string())


if __name__ == "__main__":
    main()
