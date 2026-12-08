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


# ---- selection / FDR gates -------------------------------------------------------------
def test_bh_basic():
    from somnisafe.selection import bh
    p = np.array([0.001, 0.2, 0.01, 0.9])
    assert bh(p, 0.05).tolist() == [True, False, True, False]
    assert not bh(np.array([0.5, 0.6]), 0.05).any()


def test_conformal_pvalues_unweighted_matches_formula():
    from somnisafe.selection import conformal_pvalues
    s_cal = np.array([0.1, 0.4, 0.7, 0.9, 0.95])
    y_cal = np.array([0, 0, 0, 1, 1])
    p = conformal_pvalues(s_cal, y_cal, np.array([0.05, 0.5, 0.99]))
    # (#{null s_i >= s_j} + 1) / (n + 1)
    assert np.allclose(p, [4 / 6, 2 / 6, 1 / 6])


def test_conformal_selection_controls_fdr_exchangeable():
    from somnisafe.selection import conformal_selection
    rng = np.random.default_rng(0)
    fdps = []
    for _ in range(300):
        y = rng.random(400) < 0.6
        s = np.clip(0.5 + 0.25 * (y - 0.5) + rng.normal(0, 0.2, 400), 0, 1)
        sel = conformal_selection(s[:200], y[:200].astype(int), s[200:], 0.1)
        fdps.append((~y[200:][sel]).mean() if sel.any() else 0.0)
    assert np.mean(fdps) <= 0.11


def test_weighted_split_equals_unweighted_with_unit_weights():
    from somnisafe.conformal import SplitConformal
    from somnisafe.selection import weighted_split_sets
    rng = np.random.default_rng(1)
    p1 = rng.random(50); y = (rng.random(50) < p1).astype(int)
    P = np.c_[1 - p1, p1]
    pt = rng.random(20); Pt = np.c_[1 - pt, pt]
    a = SplitConformal(0.1).fit(P, y).predict_sets(Pt)
    b = weighted_split_sets(P, y, Pt, 0.1, np.ones(50), np.ones(20))
    assert (a == b).all()


def test_em_prior_recovers_shift():
    from somnisafe.selection import em_prior, prior_shift
    rng = np.random.default_rng(2)
    y = rng.random(5000) < 0.8
    z = rng.normal(np.where(y, 1.0, -1.0), 1.0)
    p_bal = 1 / (1 + np.exp(-2 * z))  # Bayes posterior at prior 0.5
    assert abs(em_prior(p_bal) - 0.8) < 0.03
    assert np.all(np.diff(prior_shift(np.array([0.2, 0.5, 0.8]), 0.8)) > 0)


def test_feedback_gate_deterministic_bound():
    from somnisafe.selection import feedback_gate
    rng = np.random.default_rng(0)
    for eps in (0.05, 0.1):
        s = rng.uniform(size=3000)
        y = (rng.uniform(size=3000) < 0.3).astype(int)  # adversarially poor: mostly no dream
        a = feedback_gate(s, y, eps, theta0=0.5, eta=0.05)
        wrong = (a & (y == 0)).sum()
        assert wrong - eps * a.sum() <= (1 + 0.05 - 0.5) / 0.05 + 1e-9


def test_ltt_threshold_controls_selective_risk():
    from somnisafe.selection import ltt_threshold
    rng = np.random.default_rng(1)
    fails = 0
    for r in range(100):
        n = 400
        y = (rng.uniform(size=n) < 0.6).astype(int)
        s = np.clip(0.5 + 0.25 * (2 * y - 1) + rng.normal(0, 0.25, n), 0, 1)
        t = ltt_threshold(s, y, 0.1, 0.1)
        yt = (rng.uniform(size=20000) < 0.6).astype(int)
        st = np.clip(0.5 + 0.25 * (2 * yt - 1) + rng.normal(0, 0.25, 20000), 0, 1)
        a = st >= t
        if a.sum() and (yt[a] == 0).mean() > 0.1:
            fails += 1
    assert fails / 100 <= 0.1 + 0.06


def test_wcs_unit_weights_close_to_bh_and_controls_fdr():
    from somnisafe.selection import weighted_conformal_selection
    rng = np.random.default_rng(2)
    fdp = []
    for r in range(100):
        yc = (rng.uniform(size=300) < 0.5).astype(int)
        sc = rng.normal(yc * 1.5, 1)
        yt = (rng.uniform(size=100) < 0.5).astype(int)
        st = rng.normal(yt * 1.5, 1)
        sel = weighted_conformal_selection(sc, yc, st, 0.1, np.ones(300), np.ones(100), seed=r)
        fdp.append((sel & (yt == 0)).sum() / max(sel.sum(), 1))
    assert np.mean(fdp) <= 0.1 + 0.03


def test_lord_pp_never_exceeds_alpha_budget_on_nulls():
    from somnisafe.selection import lord_pp
    rng = np.random.default_rng(3)
    rej = [lord_pp(rng.uniform(size=500), 0.1).any() for _ in range(300)]
    assert np.mean(rej) <= 0.1 + 0.04


def test_partial_feedback_bound_in_expectation_and_cap_reports_clipping():
    from somnisafe.selection import feedback_trace
    rng = np.random.default_rng(4)
    gaps = []
    for r in range(200):
        s = rng.uniform(size=400)
        y = (rng.uniform(size=400) < 0.4 + 0.5 * s).astype(int)
        a, qr, ths, clip = feedback_trace(s, y, 0.1, 0.5, 0.05, q=0.25, seed=r)
        gaps.append((a & (y == 0)).sum() - 0.1 * a.sum())
        assert qr.sum() <= a.sum() and clip == 0.0
    assert np.mean(gaps) <= (1 + 0.05 / 0.25 - 0.5) / 0.05
    a, qr, ths, clip = feedback_trace(np.full(50, 0.9), np.zeros(50, int), 0.1, 0.5, 0.05, cap=0.9)
    assert ths.max() <= 0.9 + 1e-12 and clip > 0


def test_retune_gate_uses_only_feedback_from_actions():
    from somnisafe.selection import retune_gate
    s = np.linspace(0, 1, 100)
    y = (s > 0.5).astype(int)
    a = retune_gate(s, y, 0.1, s_cal=np.array([0.9, 0.95]), y_cal=np.array([1, 1]))
    assert a[s >= 0.9].all() and not a[s < 0.5].any()


def test_aci_gate_runs_and_acts_on_confident_dreams():
    from somnisafe.selection import aci_scp_gate
    rng = np.random.default_rng(5)
    y = (rng.uniform(size=300) < 0.7).astype(int)
    s = np.clip(0.5 + 0.35 * (2 * y - 1) + rng.normal(0, 0.15, 300), 0, 1)
    a = aci_scp_gate(s, y, 0.1, s[:100], y[:100])
    assert a.any() and (y[a] == 0).mean() < 0.2


def test_feedback_replay_matches_trace_and_respects_bound():
    from somnisafe.selection import feedback_replay, feedback_trace
    rng = np.random.default_rng(6)
    s = rng.uniform(size=500)
    y = (rng.uniform(size=500) < 0.3 + 0.6 * s).astype(int)
    a1, _, _ = feedback_replay(s, y, 0.1, 0.6, 0.05, q=1.0)
    a2, _, _, _ = feedback_trace(s, y, 0.1, 0.6, 0.05, q=1.0)
    assert (a1 == a2).all()
    a0, q0, _ = feedback_replay(s, y, 0.1, 0.6, policy="none")
    assert (a0 == (s >= 0.6)).all() and not q0.any()
    for d in (0, 5, 20):
        a, _, _ = feedback_replay(s, y, 0.1, 0.6, 0.05, delay=d)
        assert (a & (y == 0)).sum() - 0.1 * a.sum() <= (1 + (d + 1) * 0.05 - 0.6) / 0.05 + 1e-9
    af, qf, _ = feedback_replay(s, y, 0.1, 0.6, 0.05, policy="first", budget=7)
    assert qf.sum() <= 7
