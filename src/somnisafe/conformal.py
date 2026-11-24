"""Split and Mondrian (class-conditional) conformal prediction for classifiers.

Nonconformity score: s = 1 - p_hat(y | x).
Prediction set: C(x) = {y : 1 - p_hat(y|x) <= q_hat}  (or q_hat_y for Mondrian).
"""
from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected quantile: the ceil((n+1)(1-alpha))-th smallest score.

    Returns +inf when n is too small for the requested alpha (set then contains every
    class, i.e. the gate always abstains), which is the correct conservative behaviour.
    """
    scores = np.sort(np.asarray(scores, dtype=float))
    n = scores.size
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return float(scores[k - 1])


class SplitConformal:
    """Wraps predicted probabilities (n, K) into prediction sets."""

    def __init__(self, alpha: float = 0.1, mondrian: bool = False):
        self.alpha = alpha
        self.mondrian = mondrian
        self.q_: np.ndarray | None = None
        self.n_per_class_: np.ndarray | None = None

    def fit(self, proba_cal: np.ndarray, y_cal: np.ndarray) -> "SplitConformal":
        proba_cal = np.asarray(proba_cal, dtype=float)
        y_cal = np.asarray(y_cal, dtype=int)
        k = proba_cal.shape[1]
        scores = 1.0 - proba_cal[np.arange(len(y_cal)), y_cal]
        self.n_per_class_ = np.bincount(y_cal, minlength=k)
        if self.mondrian:
            self.q_ = np.array(
                [conformal_quantile(scores[y_cal == c], self.alpha) for c in range(k)]
            )
        else:
            self.q_ = np.full(k, conformal_quantile(scores, self.alpha))
        return self

    def predict_sets(self, proba: np.ndarray) -> np.ndarray:
        """Boolean matrix (n, K): True where the class is in the prediction set."""
        if self.q_ is None:
            raise RuntimeError("fit() first")
        return (1.0 - np.asarray(proba, dtype=float)) <= self.q_[None, :]


def gate_decision(sets: np.ndarray, target_class: int = 1) -> np.ndarray:
    """Act only when the set is exactly {target_class}. Anything else means wait."""
    singleton = sets.sum(axis=1) == 1
    return singleton & sets[:, target_class]
