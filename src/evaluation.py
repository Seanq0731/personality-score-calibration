"""Development-only evaluation; bootstrap uncertainty is conditional on fixed OOF predictions."""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import KFold

from .calibration import choose_ridge_alpha, macro_rmse, predict_method
from .settings import BOOTSTRAPS, ERROR_THRESHOLD, METHODS, OUTER_FOLDS, SEED, TRAITS, SafeError


def finite_mean(values):
    values = np.asarray(values, dtype=float)
    return float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else np.nan


def trait_metrics(y, p):
    error = p - y
    absolute = np.abs(error)
    sy, sp = y.std(), p.std()
    variable = np.ptp(y) > 1e-10 and np.ptp(p) > 1e-10
    slope = intercept = np.nan
    if np.ptp(p) > 1e-10:
        design = np.column_stack((np.ones(len(p)), p))
        intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(absolute.mean()),
        "r2": float(1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2)) if sy > 0 else np.nan,
        "pearson": float(pearsonr(y, p)[0]) if variable else np.nan,
        "spearman": float(spearmanr(y, p)[0]) if variable else np.nan,
        "signed_bias": float(error.mean()),
        "predicted_to_true_sd_ratio": float(sp / sy) if sy > 0 else np.nan,
        "p90_absolute_error": float(np.quantile(absolute, 0.9)),
        "error_gt_30_pct": float(100 * np.mean(absolute > ERROR_THRESHOLD)),
        "outside_0_192_pct": float(100 * np.mean((p < 0) | (p > 192))),
        "diagnostic_intercept": float(intercept),
        "diagnostic_slope": float(slope),
    }


def metric_rows(y, p, method):
    rows = [dict(method=method, trait=t, n=len(y),
                 **trait_metrics(y[:, j], p[:, j])) for j, t in enumerate(TRAITS)]
    names = [k for k in rows[0] if k not in ("method", "trait", "n")]
    macro = dict(method=method, trait="MACRO_AVERAGE", n=len(y),
                 **{k: finite_mean([r[k] for r in rows]) for k in names})
    # Unlike the initial excerpt, explicitly report undefined-metric exclusions.
    macro.update({"n_traits_" + k: int(sum(np.isfinite(r[k]) for r in rows)) for k in names})
    rows.append(macro)
    return rows


def evaluate(x, y):
    oof = {method: np.full_like(y, np.nan, dtype=float) for method in METHODS}
    fold_rows, tuning = [], []
    folds = KFold(OUTER_FOLDS, shuffle=True, random_state=SEED)
    for number, (fit, check) in enumerate(folds.split(x), 1):
        alpha = choose_ridge_alpha(x[fit], y[fit], SEED + number)
        tuning.append(dict(outer_fold=number, ridge_alpha=alpha))
        for method in METHODS:
            predicted = predict_method(method, x[fit], y[fit], x[check], alpha)
            if predicted.shape != y[check].shape or not np.isfinite(predicted).all():
                raise SafeError("A mapping produced invalid predictions.")
            oof[method][check] = predicted
            row = metric_rows(y[check], predicted, method)[-1]
            row.update(outer_fold=number, n_fit=len(fit))
            fold_rows.append(row)
        print(f"Completed evaluation fold {number}/{OUTER_FOLDS}.", flush=True)
    return oof, pd.DataFrame(fold_rows), tuning


def compare_with_affine(y, oof, folds, bootstraps=BOOTSTRAPS):
    if isinstance(bootstraps, bool) or not isinstance(bootstraps, int) or bootstraps < 1:
        raise SafeError("Bootstrap resamples must be a positive integer.")
    reference = oof["affine"]
    ref_rmse = macro_rmse(y, reference)
    ref_trait = np.sqrt(np.mean((reference - y) ** 2, axis=0))
    ref_tail = np.quantile(np.abs(reference - y), 0.9, axis=0)
    fold_table = folds.pivot(index="outer_fold", columns="method", values="rmse")
    rows = []
    for method in METHODS:
        predicted = oof[method]
        # Reusing this seed pairs bootstrap samples across every method.
        rng = np.random.default_rng(SEED + 1000)
        deltas = []
        for _ in range(bootstraps):
            idx = rng.integers(0, len(y), len(y))
            deltas.append(macro_rmse(y[idx], predicted[idx]) - macro_rmse(y[idx], reference[idx]))
        lower, upper = np.quantile(deltas, [0.025, 0.975])
        current = macro_rmse(y, predicted)
        rows.append(dict(
            method=method, n=len(y), macro_rmse=current,
            rmse_difference_vs_affine=current - ref_rmse,
            rmse_improvement_pct=100 * (ref_rmse - current) / ref_rmse if ref_rmse > 0 else np.nan,
            approximate_ci_low=float(lower), approximate_ci_high=float(upper),
            folds_lower_rmse_than_affine=int((fold_table[method] < fold_table["affine"]).sum()),
            worst_trait_rmse_change=float((np.sqrt(np.mean((predicted - y) ** 2, axis=0)) - ref_trait).max()),
            worst_trait_p90_change=float((np.quantile(np.abs(predicted - y), 0.9, axis=0) - ref_tail).max()),
        ))
    return pd.DataFrame(rows)
