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


# --------------------------------------------------------------------------------------
# Gates with high-probability or deterministic guarantees (multimodal revision)
# --------------------------------------------------------------------------------------
def ltt_threshold(s_cal: np.ndarray, y_cal: np.ndarray, eps: float, delta: float = 0.1,
                  grid: np.ndarray | None = None) -> float:
    """Learn-then-Test (Angelopoulos et al., 2025) with fixed-sequence testing over thresholds
    from strict to lenient, and a binomial-tail p-value for H_t: P(no dream | s >= t) > eps
    (selective risk, as in SGR, Geifman & El-Yaniv, 2017). With prob. >= 1 - delta over the
    calibration draw, the returned threshold has selective risk <= eps. inf = never act."""
    from scipy.stats import binom
    s_cal, y_cal = np.asarray(s_cal, float), np.asarray(y_cal)
    grid = np.quantile(s_cal, np.linspace(0.99, 0.0, 100)) if grid is None else grid
    best = np.inf
    for t in grid:  # decreasing thresholds
        acc = s_cal >= t
        n = int(acc.sum())
        if n == 0:
            continue
        k = int((acc & (y_cal == 0)).sum())
        if binom.cdf(k, n, eps) <= delta:
            best = t
        else:
            break
    return best


def ltt_subject_threshold(s_cal, y_cal, subj_cal, eps, delta=0.1, seed=0) -> float:
    """Subject-level LTT: one random awakening per calibration subject, so calibration points
    are i.i.d. across subjects even when subjects contribute many awakenings."""
    rng = np.random.default_rng(seed)
    subj_cal = np.asarray(subj_cal)
    pick = np.array([rng.choice(np.flatnonzero(subj_cal == s)) for s in np.unique(subj_cal)])
    return ltt_threshold(np.asarray(s_cal)[pick], np.asarray(y_cal)[pick], eps, delta)


def weighted_conformal_selection(s_cal, y_cal, s_test, eps, w_cal, w_test, seed=0) -> np.ndarray:
    """Weighted conformal selection (Jin & Candes, 2025) with heterogeneous pruning. Plain
    BH on weighted conformal p-values is not guaranteed (the p-values are not PRDS); WCS
    computes, for each test point j, auxiliary p-values in which j's weight replaces the
    others', then prunes the first-step selection with independent uniforms."""
    s_cal, s_test = np.asarray(s_cal, float), np.asarray(s_test, float)
    w_cal, w_test = np.asarray(w_cal, float), np.asarray(w_test, float)
    m = len(s_test)
    if m == 0:
        return np.zeros(0, bool)
    null = np.asarray(y_cal) == 0
    sn, wn = s_cal[null], w_cal[null]
    order = np.argsort(sn)
    sn, wn = sn[order], wn[order]
    tail = np.r_[np.cumsum(wn[::-1])[::-1], 0.0]
    base = tail[np.searchsorted(sn, s_test, side="left")]       # sum_{null, s_i >= s_l} w_i
    W = w_cal.sum()
    p = (base + w_test) / (W + w_test)
    # aux[j, l] = (base_l + w_j 1{s_j >= s_l}) / (W + w_j)
    aux = (base[None, :] + w_test[:, None] * (s_test[:, None] >= s_test[None, :])) / (W + w_test[:, None])
    np.fill_diagonal(aux, 0.0)  # p_j^{(j)} is set to 0 in the BH step for j
    r_hat = np.zeros(m, int)
    ks = np.arange(1, m + 1)
    for j in range(m):
        srt = np.sort(aux[j])
        ok = np.flatnonzero(srt <= eps * ks / m)
        r_hat[j] = ok.max() + 1 if ok.size else 1
    first = np.flatnonzero(p <= eps * r_hat / m)
    sel = np.zeros(m, bool)
    if first.size == 0:
        return sel
    xi = np.random.default_rng(seed).uniform(size=first.size)
    v = xi * r_hat[first]
    r_star = 0
    for r in range(first.size, 0, -1):
        if (v <= r).sum() >= r:
            r_star = r
            break
    sel[first[v <= r_star]] = True
    return sel


def lord_pp(pvals: np.ndarray, alpha: float, w0: float | None = None) -> np.ndarray:
    """LORD++ online FDR control (Javanmard & Montanari, 2018; Ramdas et al., 2017): decisions
    are made one awakening at a time, in stream order, without seeing future p-values."""
    p = np.asarray(pvals, float)
    T = len(p)
    w0 = alpha / 2 if w0 is None else w0
    j = np.arange(1, T + 2)
    g = np.log(np.maximum(j, 2)) / (j * np.exp(np.sqrt(np.log(np.maximum(j, 1)))))
    g = g / g.sum() * 0.999  # gamma_1, gamma_2, ...
    rej, taus = np.zeros(T, bool), []
    for t in range(1, T + 1):
        a = g[t - 1] * w0
        if taus:
            a += (alpha - w0) * g[t - taus[0] - 1]
            a += alpha * sum(g[t - tj - 1] for tj in taus[1:])
        if p[t - 1] <= a:
            rej[t - 1] = True
            taus.append(t)
    return rej


def feedback_gate(s_stream: np.ndarray, y_stream: np.ndarray, eps: float, theta0: float,
                  eta: float = 0.05) -> np.ndarray:
    """Closed-loop feedback gate. Act when s >= theta; after each action the dream report
    arrives and theta += eta * (1{no dream} - eps). No label is used when the gate abstains.
    Because actions stop once theta > 1, theta <= 1 + eta, so for ANY sequence (no
    exchangeability, any site shift):  wrong - eps * acts <= (1 + eta - theta0) / eta."""
    s, y = np.asarray(s_stream, float), np.asarray(y_stream)
    th = min(float(theta0), 1.0 + eta)
    act = np.zeros(len(s), bool)
    for t in range(len(s)):
        if s[t] >= th:
            act[t] = True
            th += eta * ((y[t] == 0) - eps)
    return act


def feedback_trace(s_stream, y_stream, eps, theta0, eta=0.05, q=1.0, cap=None, seed=0):
    """Feedback gate with partial feedback and an optional threshold cap.

    After an action the dream report is requested only with probability q (each request
    wakes the sleeper); a requested report updates theta += (eta / q) * (1{no dream} - eps).
    The importance weight makes each update unbiased for the full-feedback update, so
    E[wrong - eps * acts] = E[theta_T - theta_0] / eta <= (1 + eta / q - theta_0) / eta.
    cap (e.g. the largest calibration score) prevents lock-out; clipping removes mass C from
    the telescoping sum, so the bound gains C / eta, which is returned.
    Returns (act, queried, theta_before_each_step, clipped_mass)."""
    s, y = np.asarray(s_stream, float), np.asarray(y_stream)
    rng = np.random.default_rng(seed)
    th = min(float(theta0), 1.0 + eta)
    act, qry, ths = np.zeros(len(s), bool), np.zeros(len(s), bool), np.zeros(len(s))
    clipped = 0.0
    for t in range(len(s)):
        ths[t] = th
        if s[t] >= th:
            act[t] = True
            if q >= 1 or rng.uniform() < q:
                qry[t] = True
                th += (eta / q) * ((y[t] == 0) - eps)
                if cap is not None and th > cap:
                    clipped += th - cap
                    th = cap
    return act, qry, ths, clipped


def lockout_start(s_stream, act, ths, min_left=10):
    """First step from which the gate never acts again because theta exceeds every later
    score, if at least min_left awakenings remain; else None."""
    s = np.asarray(s_stream, float)
    T = len(s)
    suffix_max = np.maximum.accumulate(s[::-1])[::-1]
    last = np.flatnonzero(act)
    start = last.max() + 1 if last.size else 0
    for t in range(start, T - min_left + 1):
        if ths[t] > suffix_max[t]:
            return t
    return None


def _risk_threshold(p, y, eps):
    order = np.argsort(-p)
    wrong = np.cumsum(y[order] == 0) / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(wrong <= eps)
    return float(p[order][ok.max()]) if ok.size else np.inf


def retune_gate(s_stream, y_stream, eps, s_cal, y_cal):
    """Fair baseline with the same feedback as the feedback gate: a batch tuned threshold,
    re-fitted after every action on the calibration labels plus all reports received."""
    s, y = np.asarray(s_stream, float), np.asarray(y_stream)
    sc, yc = list(np.asarray(s_cal, float)), list(np.asarray(y_cal))
    act = np.zeros(len(s), bool)
    th = _risk_threshold(np.array(sc), np.array(yc), eps) if len(sc) else np.inf
    for t in range(len(s)):
        if s[t] >= th:
            act[t] = True
            sc.append(s[t]); yc.append(y[t])
            th = _risk_threshold(np.array(sc), np.array(yc), eps)
    return act


def aci_scp_gate(s_stream, y_stream, eps, s_cal, y_cal, gamma=0.005):
    """Adaptive conformal inference (Gibbs & Candes, 2021) around split conformal prediction:
    a FULL-feedback baseline. The label of every awakening is observed after the decision
    (each one costs a report), alpha_t += gamma * (eps - miscovered_t), and past test scores
    join the calibration pool. Acts when the set is {dream}. Score: 1 - p_hat(true class)."""
    s, y = np.asarray(s_stream, float), np.asarray(y_stream)
    pool = list(1.0 - np.where(np.asarray(y_cal) == 1, s_cal, 1 - np.asarray(s_cal)))
    a = eps
    act = np.zeros(len(s), bool)
    for t in range(len(s)):
        n = len(pool)
        if a <= 0:
            q = np.inf
        elif a >= 1:
            q = -np.inf
        else:
            k = int(np.ceil((n + 1) * (1 - a)))
            q = np.inf if k > n else np.sort(pool)[k - 1]
        in1, in0 = (1 - s[t]) <= q, s[t] <= q
        act[t] = in1 and not in0
        covered = in1 if y[t] == 1 else in0
        a += gamma * (eps - (not covered))
        pool.append(1 - s[t] if y[t] == 1 else s[t])
    return act


def feedback_replay(s_stream, y_stream, eps, theta0, eta=0.05, q=1.0, policy="uniform",
                    delay=0, flip=0.0, budget=None, seed=0):
    """Offline replay of the feedback gate with the stream conditions used in the robustness
    study. Returns (act, queried, theta_before_each_step).

    policy  "uniform": after an action, query with probability q; update weight 1/q.
            "uncertainty": query with probability q_t = clip(2q(1 - (s - theta)/(1 - theta)), q/5, 1),
                           i.e. more often near the threshold; update weight 1/q_t.
            "first": query every action until `budget` reports are used, then freeze theta.
            "none": never query or update (fixed threshold theta0).
    delay   a report reaches the gate `delay` awakenings after the action.
    flip    probability that a report is wrong (label noise in the dream report)."""
    s, y = np.asarray(s_stream, float), np.asarray(y_stream)
    rng = np.random.default_rng(seed)
    th = float(theta0)
    act, qry, ths = np.zeros(len(s), bool), np.zeros(len(s), bool), np.zeros(len(s))
    pending, used = [], 0
    for t in range(len(s)):
        while pending and pending[0][0] <= t:
            th += pending.pop(0)[1]
        ths[t] = th
        if s[t] < th:
            continue
        act[t] = True
        if policy == "none":
            continue
        if policy == "uniform":
            qt = q
        elif policy == "uncertainty":
            qt = float(np.clip(2 * q * (1 - (s[t] - th) / max(1 - th, 1e-9)), q / 5, 1.0))
        elif policy == "first":
            qt = 1.0 if (budget is None or used < budget) else 0.0
        else:
            raise ValueError(policy)
        if qt <= 0 or rng.uniform() >= qt:
            continue
        qry[t] = True
        used += 1
        yt = y[t] if rng.uniform() >= flip else 1 - y[t]
        w = 1.0 if policy == "first" else 1.0 / qt
        pending.append((t + 1 + delay, eta * w * ((yt == 0) - eps)))
    return act, qry, ths
