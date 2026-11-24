"""Build the feature cache from DREAM EDF files.

Layout expected:
  data/raw/<dataset_id>/**/*.edf      (one EDF per awakening, as distributed by DREAM)
  data/meta/Data records.csv          (label + sleep stage per awakening)

Usage:
  python scripts/build_cache.py --inspect          # print metadata columns and EDF headers
  python scripts/build_cache.py --win 30
Every excluded file is logged with its reason in results/exclusions_w<win>.csv.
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

from somnisafe.features import window_features  # noqa: E402
from somnisafe.preprocess import load_window, read_ids  # noqa: E402

# Column names in "Data records.csv". Confirm with --inspect and edit if they differ.
COLS = {"dataset": "Dataset ID", "subject": "Subject ID", "case": "Case ID",
        "label": "Experience", "stage": "Last sleep stage"}


def norm_stage(s) -> str:
    """'N3/NREM3/NREM4' -> 'N3', 'Wake' -> 'W', 'R' -> 'REM'."""
    s = str(s).upper()
    for key, out in (("REM", "REM"), ("N3", "N3"), ("NREM3", "N3"), ("N2", "N2"),
                     ("N1", "N1"), ("W", "W")):
        if s.startswith(key) or s == "R" and out == "REM":
            return out
    return s


def inspect(cfg):
    meta = ROOT / cfg["meta_dir"]
    for f in sorted(meta.glob("*.csv")):
        d = pd.read_csv(f, low_memory=False)
        print(f"\n== {f.name}: {d.shape}\n{list(d.columns)}\n{d.head(3).T}")
    import mne
    for ds in sorted((ROOT / cfg["raw_dir"]).iterdir()):
        edfs = sorted(ds.rglob("*.edf"))
        print(f"\n== {ds.name}: {len(edfs)} EDF files")
        if edfs:
            raw = mne.io.read_raw_edf(edfs[0], preload=False, verbose="ERROR")
            print(f"  sfreq={raw.info['sfreq']} dur={raw.n_times / raw.info['sfreq']:.1f}s ids={read_ids(raw)}")
            print(f"  channels={raw.ch_names}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--win", type=float, default=30)
    ap.add_argument("--artifact-uv", type=float, default=None,
                    help="override configs/data.yaml artifact_uv; adds _a<uv> to output names")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml"))
    suffix = ""
    if args.artifact_uv is not None:
        cfg["artifact_uv"] = args.artifact_uv
        suffix = f"_a{int(args.artifact_uv)}"
    if args.inspect:
        return inspect(cfg)

    rec = pd.read_csv(ROOT / cfg["meta_dir"] / "Data records.csv", low_memory=False)
    # keep only the latest amendment of each dataset (older amendments duplicate rows)
    rec = rec[rec["Amendment"] == rec.groupby("Set ID")["Amendment"].transform("max")]
    summ = pd.read_csv(ROOT / cfg["meta_dir"] / "datasets_summary.csv")
    folder_to_set = {str(n).replace(" ", "_").replace("&", "and"): int(s)
                     for n, s in zip(summ.common_name, summ.set_id)}
    lab_of_set = dict(zip(summ.set_id.astype(int), summ.lab))
    rec_idx = {(int(r["Set ID"]), Path(str(r["Filename"])).name.lower()): r for _, r in rec.iterrows()}
    lab_map = {k.lower(): v for k, v in cfg["labels"].items()}

    rows, excl = [], []
    # dataset-level Records.csv may list bad channels per file ("Bad channels: 4 6 7",
    # 1-based EEG channel indices); used for LODE
    bad_of = {}
    for rc in (ROOT / cfg["raw_dir"]).glob("*/Records.csv"):
        d = pd.read_csv(rc)
        if "Remarks" in d:
            for fn, rem in zip(d.Filename, d.Remarks.fillna("")):
                if "Bad channels" in rem:
                    bad_of[Path(fn).name.lower()] = [int(t) for t in rem.split(":")[1].split()]
    for ds in sorted((ROOT / cfg["raw_dir"]).iterdir()):
        if ds.name not in folder_to_set:
            print(f"skip unknown folder {ds.name}")
            continue
        set_id = folder_to_set[ds.name]
        mains = 50.0  # notch only matters when orig sfreq > 100; 40 Hz low-pass handles the rest
        for edf in sorted(ds.rglob("*.edf")):
            r = rec_idx.get((set_id, edf.name.lower()))
            lab = lab_map.get(str(r["Experience"]).strip().lower()) if r is not None else None
            if lab is None:
                excl.append({"dataset": ds.name, "file": edf.name,
                             "reason": "no record" if r is None else f"label {r['Experience']}"})
                continue
            try:
                bad = ()
                if edf.name.lower() in bad_of:
                    import mne
                    names = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR").ch_names
                    bad = tuple(names[i - 1] for i in bad_of[edf.name.lower()] if i <= len(names))
                w = load_window(str(edf), args.win, cfg["sfreq"], cfg["l_freq"], cfg["h_freq"],
                                mains, bad_channels=bad)
            except Exception as e:  # unreadable file
                excl.append({"dataset": ds.name, "file": edf.name, "reason": f"read error: {e}"})
                continue
            if w is None:
                excl.append({"dataset": ds.name, "file": edf.name, "reason": "too short or no channels"})
                continue
            if np.ptp(w.data, axis=1).max() > cfg["artifact_uv"]:
                excl.append({"dataset": ds.name, "file": edf.name, "reason": "artifact"})
                continue
            rows.append({"dataset": ds.name, "lab": lab_of_set[set_id],
                         "subject": str(r["Subject ID"]), "case": str(r["Case ID"]),
                         "label": int(lab), "stage": norm_stage(r["Last sleep stage"]),
                         **window_features(w.data, w.regions, w.sfreq)})
        print(f"{ds.name}: kept {sum(r['dataset'] == ds.name for r in rows)}, "
              f"excluded {sum(e['dataset'] == ds.name for e in excl)}")

    m = pd.DataFrame(rows)
    out = ROOT / cfg["cache"].format(win=int(args.win)).replace(".parquet", f"{suffix}.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    m.to_parquet(out)
    pd.DataFrame(excl).to_csv(ROOT / f"results/exclusions_w{int(args.win)}{suffix}.csv", index=False)
    print(f"\nSaved {len(m)} awakenings to {out}; excluded {len(excl)}")
    print(m.groupby("dataset").agg(n=("label", "size"), prev=("label", "mean")))


if __name__ == "__main__":
    main()
