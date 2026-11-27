"""Lookup of DREAM record metadata (raw experience label, file name) for cached awakenings."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def record_table(root: Path, meta_dir: str = "data/meta") -> pd.DataFrame:
    """One row per awakening of the latest amendment: dataset folder, subject, case,
    raw Experience category and EDF file name."""
    rec = pd.read_csv(root / meta_dir / "Data records.csv", low_memory=False)
    rec = rec[rec["Amendment"] == rec.groupby("Set ID")["Amendment"].transform("max")]
    summ = pd.read_csv(root / meta_dir / "datasets_summary.csv")
    set_to_folder = {int(s): str(n).replace(" ", "_").replace("&", "and")
                     for n, s in zip(summ.common_name, summ.set_id)}
    return pd.DataFrame({
        "dataset": rec["Set ID"].astype(int).map(set_to_folder),
        "subject": rec["Subject ID"].astype(str),
        "case": rec["Case ID"].astype(str),
        "experience": rec["Experience"].astype(str).str.strip().str.lower(),
        "file": rec["Filename"].astype(str).map(lambda f: Path(f).name),
    })


def annotate(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Add 'experience' and 'file' columns to a feature/meta frame (left join)."""
    rt = record_table(root)
    out = df.merge(rt, on=["dataset", "subject", "case"], how="left", validate="m:1")
    assert len(out) == len(df) and out["experience"].notna().all(), "unmatched awakenings"
    return out
