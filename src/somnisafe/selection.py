"""Gates that target the wrong-trigger rate (FDR among acted-on awakenings) directly, plus
site-adaptation helpers.

- conformal selection (Jin & Candes, 2023): conformal p-values for H_j: "no dream" from the
  no-dream calibration scores, then Benjamini-Hochberg at level eps over the test batch.
- weighted variants (Tibshirani et al., 2019; Jin & Candes, 2023b) with density-ratio weights
  from a source-vs-site classifier trained on unlabelled site windows.
- label shift: target prior by EM (Saerens et al., 2002) or BBSE (Lipton et al., 2018);
  posteriors are shifted by the prior log-odds.
"""
from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def bh(pvals: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg: boolean selection at FDR level q."""
    p = np.asarray(pvals, float)
    m = len(p)
    if m == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    ok = np.flatnonzero(p[order] <= q * np.arange(1, m + 1) / m)
    sel = np.zeros(m, bool)
    if ok.size:
        sel[order[: ok.max() + 1]] = True
    return sel


def conformal_pvalues(s_cal: np.ndarray, y_cal: np.ndarray, s_test: np.ndarray,
                      w_cal: np.ndarray | None = None, w_test: np.ndarray | None = None) -> np.ndarray:
    """p_j = (sum_{i: y_i=0, s_i >= s_j} w_i + w_j) / (sum_i w_i + w_j), s = p_hat(dream).
    Unweighted when w is None (all weights 1). Clipped score: dream calibration points
    never count against a test point, as in Jin & Candes (2023)."""
    s_cal, s_test = np.asarray(s_cal, float), np.asarray(s_test, float)
    w_cal = np.ones(len(s_cal)) if w_cal is None else np.asarray(w_cal, float)
    w_test = np.ones(len(s_test)) if w_test is None else np.asarray(w_test, float)
    null = np.asarray(y_cal) == 0
    sn, wn = s_cal[null], w_cal[null]
    order = np.argsort(sn)
    sn, wn = sn[order], wn[order]
    tail = np.r_[np.cumsum(wn[::-1])[::-1], 0.0]          # tail[k] = sum of w for sn[k:]
    k = np.searchsorted(sn, s_test, side="left")           # first null score >= s_test
    return (tail[k] + w_test) / (w_cal.sum() + w_test)


def conformal_selection(s_cal, y_cal, s_test, eps, w_cal=None, w_test=None) -> np.ndarray:
    return bh(conformal_pvalues(s_cal, y_cal, s_test, w_cal, w_test), eps)


def weighted_split_sets(p_cal: np.ndarray, y_cal: np.ndarray, p_test: np.ndarray, alpha: float,
                        w_cal: np.ndarray, w_test: np.ndarray) -> np.ndarray:
    """Weighted split conformal (Tibshirani et al., 2019) with s = 1 - p_hat(y|x).
    Returns boolean sets (n_test, 2)."""
    s = 1.0 - p_cal[np.arange(len(y_cal)), y_cal]
    order = np.argsort(s)
    s, w = s[order], np.asarray(w_cal, float)[order]
    cw = np.cumsum(w)
    need = (1 - alpha) * (cw[-1] + np.asarray(w_test, float))  # mass at +inf carries w_test
    k = np.searchsorted(cw, need, side="left")
    q = np.where(k < len(s), s[np.minimum(k, len(s) - 1)], np.inf)
    return (1.0 - p_test) <= q[:, None]


def density_ratio(X_src: np.ndarray, X_tgt: np.ndarray, X_eval: list[np.ndarray],
                  C: float = 0.1) -> list[np.ndarray]:
    """w(x) = p(site | x) / p(source | x) * n_src / n_site from a regularised logistic
    source-vs-site classifier (same features as the detector; no labels needed)."""
    Xd = np.r_[X_src, X_tgt]
    d = np.r_[np.zeros(len(X_src)), np.ones(len(X_tgt))]
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(C=C, max_iter=2000)).fit(Xd, d)
    out = []
    for X in X_eval:
        p = np.clip(m.predict_proba(X)[:, 1], 1e-4, 1 - 1e-4)
        out.append(p / (1 - p) * len(X_src) / len(X_tgt))
    return out


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def prior_shift(p1: np.ndarray, pi_t: float, pi_s: float = 0.5) -> np.ndarray:
    """Shift posteriors by the prior log-odds (label-shift correction). The detector is
    trained with balanced class weights, so its implicit source prior is 0.5."""
    z = _logit(p1) + _logit(np.array(pi_t)) - _logit(np.array(pi_s))
    return 1 / (1 + np.exp(-z))


def em_prior(p1_unlab: np.ndarray, pi_s: float = 0.5, iters: int = 200) -> float:
    """Saerens et al. (2002) EM estimate of the target dream prior from unlabelled windows."""
    pi = pi_s
    for _ in range(iters):
        pi_new = float(prior_shift(p1_unlab, pi, pi_s).mean())
        if abs(pi_new - pi) < 1e-6:
            break
        pi = pi_new
    return float(np.clip(pi, 0.01, 0.99))


def bbse_prior(p1_cal: np.ndarray, y_cal: np.ndarray, p1_unlab: np.ndarray) -> float:
    """Black-box shift estimation (Lipton et al., 2018) with hard predictions at 0.5."""
    yh = (p1_cal >= 0.5).astype(int)
    C = np.array([[np.mean((yh == a) & (y_cal == b)) for b in (0, 1)] for a in (0, 1)])
    mu = np.array([np.mean(p1_unlab < 0.5), np.mean(p1_unlab >= 0.5)])
    try:
        w = np.linalg.solve(C, mu)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(C, mu, rcond=None)[0]
    w = np.clip(w, 0, None)
    q = np.array([np.mean(y_cal == 0), np.mean(y_cal == 1)]) * w
    return float(np.clip(q[1] / q.sum(), 0.01, 0.99)) if q.sum() > 0 else 0.5


def platt(p1_cal: np.ndarray, y_cal: np.ndarray, p1_test: np.ndarray) -> np.ndarray:
    """Local Platt scaling on the detector's logit; constant Laplace rate if one class."""
    if len(np.unique(y_cal)) < 2:
        return np.full(len(p1_test), (y_cal.sum() + 1) / (len(y_cal) + 2))
    m = LogisticRegression(C=1.0).fit(_logit(p1_cal)[:, None], y_cal)
    return m.predict_proba(_logit(p1_test)[:, None])[:, 1]
