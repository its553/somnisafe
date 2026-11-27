"""Cache the preprocessed EEG windows (central, frontal) of the awakenings kept in the
feature cache, for the 1D CNN. Same files, same preprocessing, same exclusions.

Usage: python scripts/build_windows.py [--features data/cache/features_w30.parquet]
Writes data/cache/windows_w30.npz: X (n, 2, T) float32, mask (n, 2) bool, row order = features.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from somnisafe.preprocess import load_window  # noqa: E402
from somnisafe.records import annotate  # noqa: E402

REG = ["central", "frontal"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/cache/features_w30.parquet")
    ap.add_argument("--win", type=float, default=30)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml"))
    df = annotate(pd.read_parquet(ROOT / args.features).reset_index(drop=True), ROOT)
    bad_of = {}
    for rc in (ROOT / cfg["raw_dir"]).glob("*/Records.csv"):
        d = pd.read_csv(rc)
        if "Remarks" in d:
            for fn, rem in zip(d.Filename, d.Remarks.fillna("")):
                if "Bad channels" in rem:
                    bad_of[Path(fn).name.lower()] = [int(t) for t in rem.split(":")[1].split()]
    paths = {}
    for ds in df.dataset.unique():
        for p in (ROOT / cfg["raw_dir"] / ds).rglob("*.edf"):
            paths[(ds, p.name.lower())] = p
    T = int(args.win * cfg["sfreq"])
    X = np.zeros((len(df), 2, T), np.float32)
    mask = np.zeros((len(df), 2), bool)
    for i, r in df.iterrows():
        p = paths[(r.dataset, r.file.lower())]
        bad = ()
        if p.name.lower() in bad_of:
            import mne
            names = mne.io.read_raw_edf(p, preload=False, verbose="ERROR").ch_names
            bad = tuple(names[k - 1] for k in bad_of[p.name.lower()] if k <= len(names))
        w = load_window(str(p), args.win, cfg["sfreq"], cfg["l_freq"], cfg["h_freq"], 50.0,
                        bad_channels=bad)
        for j, reg in enumerate(w.regions):
            X[i, REG.index(reg)] = w.data[j, -T:]
            mask[i, REG.index(reg)] = True
        if i % 200 == 0:
            print(i, flush=True)
    np.savez_compressed(ROOT / f"data/cache/windows_w{int(args.win)}.npz", X=X, mask=mask)
    print("saved", X.shape, mask.mean(0))


if __name__ == "__main__":
    main()
