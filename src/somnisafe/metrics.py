"""Detection, gate and safety metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


def expected_calibration_error(y: np.ndarray, p1: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y)
    p1 = np.asarray(p1)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p1, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p1[m].mean())
    return float(ece)


def detection_metrics(y: np.ndarray, p1: np.ndarray) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(p1) >= 0.5).astype(int)
    out = {
        "n": int(len(y)),
        "n_c0": int((y == 0).sum()),
        "n_c1": int((y == 1).sum()),
        "prevalence": float(y.mean()) if len(y) else np.nan,
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "ece": expected_calibration_error(y, p1),
    }
    out["auroc"] = float(roc_auc_score(y, p1)) if len(np.unique(y)) == 2 else np.nan
    return out


def gate_metrics(y: np.ndarray, sets: np.ndarray, act: np.ndarray, target: int = 1) -> dict:
    """Coverage/set-size plus the safety view of the gate.

    act_rate:        share of windows where the gate fires
    act_precision:   share of fired windows whose true label is the target
    act_error:       1 - act_precision (wrong-trigger rate when acting)
    target_recall:   share of true-target windows on which the gate fires
    """
    y = np.asarray(y, dtype=int)
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(axis=1)
    out = {
        "coverage": float(covered.mean()),
        "avg_set_size": float(size.mean()),
        "singleton_rate": float((size == 1).mean()),
        "empty_rate": float((size == 0).mean()),
        "act_rate": float(act.mean()),
        "n_act": int(act.sum()),
    }
    for c in range(sets.shape[1]):
        m = y == c
        out[f"coverage_c{c}"] = float(covered[m].mean()) if m.any() else np.nan
    out["act_precision"] = float((y[act] == target).mean()) if act.any() else np.nan
    out["act_error"] = 1 - out["act_precision"] if act.any() else np.nan
    pos = y == target
    out["target_recall"] = float(act[pos].mean()) if pos.any() else np.nan
    return out
