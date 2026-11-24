"""Classic models. All preprocessing lives inside the pipeline, so it is fit on training
folds only."""
from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_model(name: str, seed: int = 0):
    if name == "logreg":
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000),
        )
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return make_pipeline(
            SimpleImputer(strategy="median"),
            LGBMClassifier(n_estimators=200, num_leaves=8, learning_rate=0.05,
                           min_child_samples=20, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, class_weight="balanced",
                           random_state=seed, verbose=-1),
        )
    raise ValueError(name)


def fit_predict(name: str, X_tr, y_tr, X_list, seed: int = 0) -> list[np.ndarray]:
    m = make_model(name, seed).fit(X_tr, y_tr)
    return [m.predict_proba(X) for X in X_list]
