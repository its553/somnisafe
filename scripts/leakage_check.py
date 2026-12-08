"""Re-derive every held-out-lab split of the main experiment and assert, for each seed and lab:
no subject or awakening shared between training, other-lab calibration, local calibration and
test; the test lab absent from training and calibration; and the saved test rows equal to the
re-derived test set. Usage: python scripts/leakage_check.py"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(ROOT / "data/cache/features_mm_w30.parquet").reset_index(drop=True)
subj = (df.dataset + "/" + df.subject).to_numpy()
labs = df.lab.astype(str).to_numpy()
dec = pd.read_parquet(ROOT / "results/rev_mm_late_all_stage_decisions.parquet", columns=["seed", "frac", "lab", "idx"])
n = 0
for seed in range(5):
    for lab in sorted(np.unique(labs)):
        site, rest = np.flatnonzero(labs == lab), np.flatnonzero(labs != lab)
        a, b = next(GroupShuffleSplit(1, test_size=0.25, random_state=seed).split(rest, groups=subj[rest]))
        tr, cal = rest[a], rest[b]
        for frac in (0.1, 0.2, 0.3, 0.4, 0.5):
            ti, li = next(GroupShuffleSplit(1, test_size=frac, random_state=seed).split(site, groups=subj[site]))
            te, loc = site[ti], site[li]
            parts = {"train": tr, "cal": cal, "local": loc, "test": te}
            for x in parts:
                for z in parts:
                    if x < z:
                        assert not set(subj[parts[x]]) & set(subj[parts[z]]), (seed, lab, x, z)
                        assert not set(parts[x]) & set(parts[z]), (seed, lab, x, z)
            assert lab not in set(labs[tr]) | set(labs[cal])
            saved = dec[(dec.seed == seed) & np.isclose(dec.frac, frac) & (dec.lab == lab)].idx.to_numpy()
            assert set(saved) == set(te), (seed, lab, frac)
            n += 1
print(f"OK: {n} split instances checked (5 seeds x 7 labs x 5 local shares); no leakage")
