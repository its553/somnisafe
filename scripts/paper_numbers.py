"""Headline numbers for the paper: gate metrics pooled over held-out folds (sum of acted-on
awakenings across labs, not a mean of per-lab rates), mean +- sd over seeds, plus the data table.

Usage: python scripts/paper_numbers.py --tag features_w30
Writes results/paper_gate_<tag>.csv, results/paper_detection_<tag>.csv, results/table_data.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIN_CLASS = 10


def pooled_gate(det: pd.DataFrame, gate: pd.DataFrame) -> pd.DataFrame:
    keys = ["scheme", "fold", "model", "seed"]
    g = gate.merge(det[keys + ["n", "n_c0", "n_c1"]], on=keys)
    g["mondrian"] = g["mondrian"].astype(str)
    g["alpha"] = g["alpha"].round(2).fillna(-1)
    g["wrong"] = g["act_error"].fillna(0) * g["n_act"]
    g["acted_dream"] = g["n_act"] - g["wrong"]
    g["cov0_n"] = g["coverage_c0"].fillna(0) * g["n_c0"]
    g["cov1_n"] = g["coverage_c1"].fillna(0) * g["n_c1"]
    by = ["scheme", "model", "policy", "mondrian", "alpha", "seed"]
    s = g.groupby(by)[["n", "n_c0", "n_c1", "n_act", "wrong", "acted_dream", "cov0_n", "cov1_n"]].sum()
    s["act_rate"] = s.n_act / s.n
    s["act_error"] = s.wrong / s.n_act.replace(0, np.nan)
    s["dream_recall"] = s.acted_dream / s.n_c1
    s["coverage_c0"] = s.cov0_n / s.n_c0
    s["coverage_c1"] = s.cov1_n / s.n_c1
    cols = ["act_rate", "act_error", "dream_recall", "coverage_c0", "coverage_c1"]
    out = s[cols].groupby(level=by[:-1]).agg(["mean", "std"]).round(3)
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    always = s.groupby(level="scheme").apply(lambda d: 1 - d.n_c1.iloc[0] / d.n.iloc[0])
    return out.reset_index(), always


def detection_summary(det: pd.DataFrame) -> pd.DataFrame:
    ok = (det[["n_c0", "n_c1"]].min(axis=1) >= MIN_CLASS) | (det.scheme.isin(["random", "subject"]))
    d = det[ok]
    per_seed = d.groupby(["scheme", "model", "seed"])[["bal_acc", "auroc", "ece"]].mean()
    out = per_seed.groupby(level=["scheme", "model"]).agg(["mean", "std"]).round(3)
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


def data_table() -> pd.DataFrame:
    m = pd.read_parquet(ROOT / "data/cache/features_w30.parquet")
    excl = pd.read_csv(ROOT / "results/exclusions_w30.csv")
    rows = []
    for ds, d in m.groupby("dataset"):
        regions = [r for r in ("central", "frontal") if d[f"{r}__rel_delta"].notna().any()]
        rows.append({"lab": d.lab.iloc[0], "dataset": ds, "n": len(d),
                     "subjects": d.subject.nunique(), "dream": round(d.label.mean(), 2),
                     "rem_share": round((d.stage == "REM").mean(), 2),
                     "regions": "+".join(r[0].upper() for r in regions),
                     "excluded": int((excl.dataset == ds).sum())})
    return pd.DataFrame(rows).sort_values(["lab", "dataset"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="features_w30")
    tag = ap.parse_args().tag
    res = ROOT / "results"
    det = pd.read_csv(res / f"detection_{tag}.csv")
    gate = pd.read_csv(res / f"gate_{tag}.csv")
    ds = detection_summary(det)
    ds.to_csv(res / f"paper_detection_{tag}.csv", index=False)
    pg, always = pooled_gate(det, gate)
    pg.to_csv(res / f"paper_gate_{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(ds.to_string(index=False))
    print("\nAlways-act wrong-trigger rate (= share of no-dream awakenings):")
    print(always.round(3).to_string())
    sel = pg[(pg.alpha.isin([0.1, -1]))]
    print("\nGate at alpha / risk target 0.1 (pooled over labs):")
    print(sel.to_string(index=False))
    if tag == "features_w30":
        dt = data_table()
        dt.to_csv(res / "table_data.csv", index=False)
        print("\n", dt.to_string(index=False), "\nTotal", dt.n.sum(), "awakenings,",
              dt.lab.nunique(), "labs,", dt.subjects.sum(), "subjects")


if __name__ == "__main__":
    main()
