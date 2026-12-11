"""Calibration methods adapted from Sean's chat-supplied function bodies."""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .settings import INNER_FOLDS, METHODS, RIDGE_ALPHAS, TRAITS, SafeError


def macro_rmse(y, p):
    """Average five separate trait RMSEs, rather than pooling trait errors."""
    return float(np.sqrt(np.mean((p - y) ** 2, axis=0)).mean())


def ridge_predict(x, y, query, alpha):
    # Fit scaling only on these training rows, including during inner tuning.
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    return model.fit(x, y).predict(query)


def choose_ridge_alpha(x, y, seed):
    """Select one alpha across traits using only the outer training portion."""
    folds = list(KFold(INNER_FOLDS, shuffle=True, random_state=seed).split(x))
    losses = []
    for alpha in RIDGE_ALPHAS:
        predicted = np.empty_like(y, dtype=float)
        for fit, check in folds:
            predicted[check] = ridge_predict(x[fit], y[fit], x[check], alpha)
        losses.append(macro_rmse(y, predicted))
    return RIDGE_ALPHAS[int(np.argmin(losses))]


def predict_method(method, x, y, query, alpha):
    if method not in METHODS:
        raise SafeError("Unknown mapping method.")
    if method == "original":
        return query.copy()
    if method in ("train_mean", "train_median"):
        center = y.mean(axis=0) if method == "train_mean" else np.median(y, axis=0)
        return np.tile(center, (len(query), 1))
    if method == "ridge_five_scores":
        return ridge_predict(x, y, query, alpha)
    predicted = np.empty((len(query), len(TRAITS)))
    for j in range(len(TRAITS)):
        a, target, b = x[:, j], y[:, j], query[:, j]
        if np.ptp(a) < 1e-10 or np.ptp(target) < 1e-10:
            predicted[:, j] = target.mean()
        elif method == "affine":
            design = np.column_stack((np.ones(len(a)), a))
            intercept, slope = np.linalg.lstsq(design, target, rcond=None)[0]
            predicted[:, j] = intercept + slope * b
        elif method == "huber":
            model = make_pipeline(StandardScaler(), HuberRegressor(
                epsilon=1.35, alpha=0.0, max_iter=2000))
            predicted[:, j] = model.fit(a[:, None], target).predict(b[:, None])
        elif method == "isotonic":
            model = IsotonicRegression(increasing=True, out_of_bounds="clip")
            predicted[:, j] = model.fit(a, target).predict(b)
    # Preserve the benchmark: no general post-prediction range clipping.
    return predicted
