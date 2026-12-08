"""Can the lab fingerprint be removed? Site-harmonisation variants under leave-one-lab-out.

  none       : late fusion (per-modality logistic + stage), raw features
  lab-z      : every feature z-scored within its lab, using that lab's windows without labels
               (for the held-out lab: its own unlabelled windows, i.e. test-time adaptation)
  subject-z  : z-scored within subject (unlabelled; subjects with one awakening fall back to lab-z)
  DANN       : early-fusion MLP with a lab-adversarial head (gradient reversal, Ganin et al.
               2016), trained on labelled source labs and unlabelled windows of the held-out lab;
               compared with the same MLP without the adversary.
Reports held-out-lab AUROC, within-stage held-out-lab AUROC, and lab identification balanced
accuracy of the features (or of the DANN representation).

Usage: python scripts/harmonise.py  -> results/harmonise.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mm_detect import lab_id, late_fusion, modality_columns, within_stage_auc  # noqa: E402

FEATS = None


def zscore_within(df, cols, key):
    out = df.copy()
    g = df.groupby(key)[cols]
    mu, sd = g.transform("mean"), g.transform("std")
    out[cols] = (df[cols] - mu) / sd.replace(0, np.nan)
    return out


def subject_z(df, cols):
    lab = zscore_within(df, cols, "lab")
    key = df.dataset + "/" + df.subject
    n = key.map(key.value_counts())
    sub = zscore_within(df.assign(_k=key), cols, "_k")
    sub.loc[n < 3, cols] = lab.loc[n < 3, cols]
    return sub.drop(columns="_k")


def dann_predict(Xtr, ytr, dtr, Xte, dte, n_dom, seed, lam_max=0.3, epochs=300):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    imp = SimpleImputer(strategy="median").fit(Xtr)
    sc = StandardScaler().fit(imp.transform(Xtr))
    f = lambda X: torch.tensor(np.nan_to_num(sc.transform(imp.transform(X))), dtype=torch.float32)  # noqa: E731
    xs, xt = f(Xtr), f(Xte)
    ys = torch.tensor(ytr, dtype=torch.float32)
    dom = torch.tensor(np.r_[dtr, dte], dtype=torch.long)

    class GRL(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lam):
            ctx.lam = lam
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return -ctx.lam * g, None

    enc = nn.Sequential(nn.Linear(xs.shape[1], 32), nn.ReLU(), nn.Dropout(0.3))
    clf = nn.Linear(32, 1)
    dis = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, n_dom))
    opt = torch.optim.Adam([*enc.parameters(), *clf.parameters(), *dis.parameters()], lr=1e-3, weight_decay=1e-3)
    pos_w = torch.tensor((ys == 0).sum() / max((ys == 1).sum(), 1))
    for ep in range(epochs):
        p = ep / epochs
        lam = lam_max * (2 / (1 + np.exp(-10 * p)) - 1)
        enc.train()
        zs, zt = enc(xs), enc(xt)
        l_y = nn.functional.binary_cross_entropy_with_logits(clf(zs).squeeze(1), ys, pos_weight=pos_w)
        l_d = nn.functional.cross_entropy(dis(GRL.apply(torch.cat([zs, zt]), lam)), dom)
        opt.zero_grad()
        (l_y + (l_d if lam_max > 0 else 0)).backward()
        opt.step()
    enc.eval()
    with torch.no_grad():
        pt = torch.sigmoid(clf(enc(xt))).squeeze(1).numpy()
        rep = enc(torch.cat([xs, xt])).numpy()
    return pt, rep


def main():
    df = pd.read_parquet(ROOT / "data/cache/features_mm_w30.parquet").reset_index(drop=True)
    mods = modality_columns(df)
    cols = sum(mods.values(), [])
    y = df.label.to_numpy(int)
    labs = df.lab.astype(str).to_numpy()
    stage = df.stage.astype(str).to_numpy()
    subj = (df.dataset + "/" + df.subject).to_numpy()
    S = pd.get_dummies(df.stage).to_numpy(float)
    variants = {"none": df, "lab-z": zscore_within(df, cols, "lab"), "subject-z": subject_z(df, cols)}
    avail = {m: df[c].notna().any(axis=1).to_numpy() for m, c in mods.items()}
    lab_ids = sorted(np.unique(labs))
    rows = []
    for name, d in variants.items():
        lid = lab_id(d[cols].to_numpy(float), labs, subj)
        for lab in lab_ids:
            te = np.flatnonzero(labs == lab)
            tr = np.flatnonzero(labs != lab)
            p = late_fusion(d, mods, avail, tr, te, y, 0, with_stage=True)
            ok = (y[te] == 0).sum() >= 10 and (y[te] == 1).sum() >= 10
            rows.append({"variant": name, "lab": lab, "seed": 0, "lab_id": lid,
                         "auroc": roc_auc_score(y[te], p) if ok else np.nan,
                         "within": within_stage_auc(y[te], p, stage[te]) if ok else np.nan})
        print(name, "done", flush=True)
    X = np.c_[df[cols].to_numpy(float), S]
    dmap = {l: i for i, l in enumerate(lab_ids)}
    dom = np.array([dmap[l] for l in labs])
    for lam, name in ((0.0, "MLP"), (0.3, "DANN")):
        for seed in range(3):
            for lab in lab_ids:
                te = np.flatnonzero(labs == lab)
                tr = np.flatnonzero(labs != lab)
                p, rep = dann_predict(X[tr], y[tr], dom[tr], X[te], dom[te], len(lab_ids), seed, lam)
                ok = (y[te] == 0).sum() >= 10 and (y[te] == 1).sum() >= 10
                lid = np.nan
                if seed == 0 and lab == "Wamsley":  # lab ID of the learned representation
                    order = np.r_[tr, te]
                    lid = lab_id(rep, labs[order], subj[order])
                rows.append({"variant": name, "lab": lab, "seed": seed, "lab_id": lid,
                             "auroc": roc_auc_score(y[te], p) if ok else np.nan,
                             "within": within_stage_auc(y[te], p, stage[te]) if ok else np.nan})
            print(name, "seed", seed, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "results/harmonise_folds.csv", index=False)
    s = r.groupby("variant").agg(auroc=("auroc", "mean"), within=("within", "mean"), lab_id=("lab_id", "mean"))
    s.to_csv(ROOT / "results/harmonise.csv")
    print(s.round(3))
    print(r.groupby(["variant", "lab"]).auroc.mean().unstack().round(2))


if __name__ == "__main__":
    main()
