"""Add posterior EEG, EOG and EMG features to the 30 s cache (same awakenings, same window).

Reads the same EDF for every row of data/cache/features_w30.parquet and writes
data/cache/features_mm_w30.parquet (original columns + posterior__*, eog__*, emg__*,
derived hot-zone contrasts) and results/mm_channels.csv (channels used per dataset).

Usage: python scripts/build_mm_cache.py [--jobs 6]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from somnisafe.features import window_features  # noqa: E402
from somnisafe.multimodal import POSTERIOR, emg_features, eog_features, extra_modalities  # noqa: E402
from somnisafe.preprocess import load_window  # noqa: E402
from somnisafe.records import annotate  # noqa: E402


def bad_channel_map():
    bad_of = {}
    for rc in (ROOT / "data/raw").glob("*/Records.csv"):
        d = pd.read_csv(rc)
        if "Remarks" in d:
            for fn, rem in zip(d.Filename, d.Remarks.fillna("")):
                if "Bad channels" in rem:
                    bad_of[Path(fn).name.lower()] = [int(t) for t in rem.split(":")[1].split()]
    return bad_of


def one(path: str, bad_idx, cfg) -> dict:
    import mne
    mne.set_log_level("ERROR")
    bad = ()
    if bad_idx:
        names = mne.io.read_raw_edf(path, preload=False, verbose="ERROR").ch_names
        bad = tuple(names[i - 1] for i in bad_idx if i <= len(names))
    out = {}
    w = load_window(path, 30, cfg["sfreq"], cfg["l_freq"], cfg["h_freq"], 50.0,
                    regions={"posterior": POSTERIOR}, bad_channels=bad)
    if w is not None and np.ptp(w.data, axis=1).max() <= cfg["artifact_uv"]:
        out.update(window_features(w.data, w.regions, w.sfreq))
    m = extra_modalities(path, 30, bad)
    if m.get("eog") is not None:
        out.update(eog_features(m["eog"]))
    if m.get("emg") is not None:
        out.update(emg_features(m["emg"]))
    out["mm__eog_proxy"] = float(m.get("eog_proxy", False))
    out["_eog_chs"] = "+".join(m.get("eog_chs") or [])
    out["_emg_chs"] = "+".join(m.get("emg_chs") or [])
    out["_post_n"] = len(m.get("posterior_chs") or [])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml"))
    df = annotate(pd.read_parquet(ROOT / "data/cache/features_w30.parquet").reset_index(drop=True), ROOT)
    index = {}
    for ds in (ROOT / "data/raw").iterdir():
        for e in ds.rglob("*.edf"):
            index[(ds.name, e.name.lower())] = str(e)
    paths = [index[(d, f.lower())] for d, f in zip(df.dataset, df.file)]
    bad_of = bad_channel_map()
    res = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(one)(p, bad_of.get(Path(p).name.lower()), cfg) for p in paths)
    ex = pd.DataFrame(res)
    ch = pd.concat([df[["dataset", "lab"]], ex[["_eog_chs", "_emg_chs", "_post_n", "mm__eog_proxy"]]], axis=1)
    ch.groupby(["dataset", "lab"]).agg(lambda s: s.value_counts().index[0] if len(s) else "").to_csv(
        ROOT / "results/mm_channels.csv")
    ex = ex.drop(columns=["_eog_chs", "_emg_chs", "_post_n"])
    out = pd.concat([df.drop(columns=["experience", "file"]), ex], axis=1)
    # posterior hot zone contrasts (Siclari et al., 2017): posterior minus frontal
    for b in ("delta", "beta"):
        out[f"mm__post_front_{b}"] = out[f"posterior__rel_{b}"] - out[f"frontal__rel_{b}"]
    out.to_parquet(ROOT / "data/cache/features_mm_w30.parquet")
    cov = out.groupby("lab")[["posterior__rel_delta", "eog__log_power", "emg__log_rms"]].apply(
        lambda g: g.notna().mean())
    print(cov.round(2))
    print("saved", out.shape)


if __name__ == "__main__":
    main()
