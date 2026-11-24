"""Leaky and strict splits. Every split yields (train, cal, test) index arrays.

- random (leaky reference): stratified random awakenings, subjects shared across sets
- loso-lab (strict): leave one dataset (lab) out for test; calibration = held-out
  subjects from the remaining labs, disjoint from training subjects
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit, train_test_split


def random_splits(meta: pd.DataFrame, n_splits: int = 5, test_size: float = 0.2,
                  cal_size: float = 0.2, seed: int = 0) -> Iterator[dict]:
    y = meta["label"].to_numpy()
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    for k, (trcal, te) in enumerate(sss.split(np.zeros(len(y)), y)):
        tr, cal = train_test_split(trcal, test_size=cal_size, stratify=y[trcal],
                                   random_state=seed + k)
        yield {"fold": f"random{k}", "train": tr, "cal": cal, "test": te}


def subject_splits(meta: pd.DataFrame, n_splits: int = 5, test_size: float = 0.2,
                   cal_size: float = 0.2, seed: int = 0) -> Iterator[dict]:
    """Held-out subjects, all labs on both sides: separates subject shift from lab shift."""
    subj = (meta["dataset"].astype(str) + "/" + meta["subject"].astype(str)).to_numpy()
    gss = GroupShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    for k, (trcal, te) in enumerate(gss.split(subj, groups=subj)):
        g2 = GroupShuffleSplit(n_splits=1, test_size=cal_size, random_state=seed + k)
        tr_i, cal_i = next(g2.split(trcal, groups=subj[trcal]))
        yield {"fold": f"subject{k}", "train": trcal[tr_i], "cal": trcal[cal_i], "test": te}


def _lab_col(meta: pd.DataFrame) -> str:
    """Hold out by lab when available (several DREAM datasets share one lab)."""
    return "lab" if "lab" in meta.columns else "dataset"


def leave_one_lab_out(meta: pd.DataFrame, cal_size: float = 0.25,
                      seed: int = 0) -> Iterator[dict]:
    """Test = one lab. Cal = 25% of subjects (grouped) from the other labs."""
    subj_key = meta["dataset"].astype(str) + "/" + meta["subject"].astype(str)
    labs = meta[_lab_col(meta)].astype(str).to_numpy()
    for lab in sorted(np.unique(labs)):
        te = np.flatnonzero(labs == lab)
        rest = np.flatnonzero(labs != lab)
        gss = GroupShuffleSplit(n_splits=1, test_size=cal_size, random_state=seed)
        tr_i, cal_i = next(gss.split(rest, groups=subj_key.to_numpy()[rest]))
        yield {"fold": f"lolo_{lab}", "test_lab": lab,
               "train": rest[tr_i], "cal": rest[cal_i], "test": te}


def leave_one_lab_out_sitecal(meta: pd.DataFrame, site_cal: float = 0.3,
                              seed: int = 0) -> Iterator[dict]:
    """Train on the other labs (no retraining at the new site); calibrate on a share of
    the held-out lab's *subjects* and test on its remaining subjects."""
    subj_key = (meta["dataset"].astype(str) + "/" + meta["subject"].astype(str)).to_numpy()
    labs = meta[_lab_col(meta)].astype(str).to_numpy()
    for lab in sorted(np.unique(labs)):
        site = np.flatnonzero(labs == lab)
        if len(np.unique(subj_key[site])) < 4:
            continue
        gss = GroupShuffleSplit(n_splits=1, test_size=site_cal, random_state=seed)
        te_i, cal_i = next(gss.split(site, groups=subj_key[site]))
        yield {"fold": f"site_{lab}", "test_lab": lab, "train": np.flatnonzero(labs != lab),
               "cal": site[cal_i], "test": site[te_i]}


def assert_disjoint(meta: pd.DataFrame, split: dict, level: str) -> None:
    """level='subject' or 'dataset'. Raises if any group leaks across train/cal/test."""
    if level == "dataset":
        key = meta[_lab_col(meta)].astype(str)
    else:
        key = meta["dataset"].astype(str) + "/" + meta["subject"].astype(str)
    key = key.to_numpy()
    tr, cal, te = (set(key[split[s]]) for s in ("train", "cal", "test"))
    if level == "dataset":
        assert not (tr | cal) & te, f"lab leak in {split['fold']}"
    else:
        assert not tr & te, f"subject leak train/test in {split['fold']}"
        assert not tr & cal, f"subject leak train/cal in {split['fold']}"
        assert not cal & te, f"subject leak cal/test in {split['fold']}"
