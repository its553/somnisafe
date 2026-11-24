import numpy as np
import pandas as pd
import pytest

from somnisafe.conformal import SplitConformal, conformal_quantile, gate_decision
from somnisafe.splits import assert_disjoint, leave_one_lab_out, random_splits


def _synthetic(n, rng, prior=0.3):
    """Probabilities from a mildly informative but calibrated binary model."""
    y = (rng.random(n) < prior).astype(int)
    logit = 1.2 * (2 * y - 1) + rng.normal(0, 1.5, n) + np.log(prior / (1 - prior))
    p1 = 1 / (1 + np.exp(-logit))
    return np.c_[1 - p1, p1], y


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2, 0.3])
@pytest.mark.parametrize("mondrian", [False, True])
def test_coverage_within_2pp(alpha, mondrian):
    rng = np.random.default_rng(0)
    covs, covs_c = [], []
    for _ in range(200):
        pc, yc = _synthetic(500, rng)
        pt, yt = _synthetic(2000, rng)
        cp = SplitConformal(alpha, mondrian).fit(pc, yc)
        s = cp.predict_sets(pt)
        cov = s[np.arange(len(yt)), yt]
        covs.append(cov.mean())
        covs_c.append([cov[yt == c].mean() for c in (0, 1)])
    assert abs(np.mean(covs) - (1 - alpha)) <= 0.02
    if mondrian:
        assert np.all(np.abs(np.mean(covs_c, axis=0) - (1 - alpha)) <= 0.02)


def test_quantile_inf_when_too_few():
    assert conformal_quantile(np.array([0.1, 0.2]), 0.05) == np.inf


def test_gate_only_singleton_target():
    sets = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=bool)
    assert gate_decision(sets, 1).tolist() == [True, False, False, False]


def _meta():
    rng = np.random.default_rng(1)
    rows = []
    for d in range(5):
        for s in range(8):
            for a in range(6):
                rows.append({"dataset": f"D{d}", "subject": f"s{s}", "label": int(rng.random() < .6)})
    return pd.DataFrame(rows)


def test_lolo_no_leak():
    m = _meta()
    for sp in leave_one_lab_out(m):
        assert_disjoint(m, sp, "dataset")
        assert_disjoint(m, sp, "subject")


def test_random_split_is_leaky_by_design():
    m = _meta()
    sp = next(random_splits(m))
    with pytest.raises(AssertionError):
        assert_disjoint(m, sp, "subject")


def test_subject_splits_no_subject_leak():
    from somnisafe.splits import subject_splits
    m = _meta()
    for sp in subject_splits(m):
        assert_disjoint(m, sp, "subject")


def test_sitecal_trains_without_test_lab_and_splits_its_subjects():
    from somnisafe.splits import leave_one_lab_out_sitecal
    m = _meta()
    labs = m["dataset"].to_numpy()
    folds = list(leave_one_lab_out_sitecal(m))
    assert len(folds) == 5
    for sp in folds:
        assert sp["test_lab"] not in set(labs[sp["train"]])
        assert set(labs[sp["cal"]]) == set(labs[sp["test"]]) == {sp["test_lab"]}
        assert_disjoint(m, sp, "subject")


def test_risk_threshold_meets_target_on_calibration():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_detection import risk_threshold
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.7).astype(int)
    p = np.clip(0.5 + 0.25 * (2 * y - 1) + rng.normal(0, 0.2, 2000), 0, 1)
    for eps in (0.05, 0.1, 0.2):
        t = risk_threshold(p, y, eps)
        assert (y[p >= t] == 0).mean() <= eps + 1e-9
    assert risk_threshold(p, np.zeros_like(y), 0.1) == np.inf
