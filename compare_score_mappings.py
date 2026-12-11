"""Run the chat-reconstructed calibration benchmark on generated synthetic inputs only."""

import argparse
import hashlib
import json
import os
import platform
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning

from src.data import SYNTHETIC_MARKER, load_development
from src.evaluation import compare_with_affine, evaluate, metric_rows
from src.settings import (
    BOOTSTRAPS, ERROR_THRESHOLD, INNER_FOLDS, METHODS, OUTER_FOLDS,
    OUTPUT_NAMES, RIDGE_ALPHAS, SEED, TRAITS, SafeError,
)

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/synthetic")
    parser.add_argument("--out-dir", "--out_dir", type=Path, default=ROOT / "outputs/demo")
    parser.add_argument("--bootstraps", type=int, default=BOOTSTRAPS)
    args = parser.parse_args(argv)
    if args.bootstraps < 1:
        raise SafeError("Bootstrap resamples must be positive.")
    os.umask(0o077)
    out = args.out_dir.expanduser().resolve()
    if any((out / name).exists() for name in OUTPUT_NAMES):
        raise SafeError("Existing comparison output found; choose a different --out-dir.")
    print("SYNTHETIC DEMONSTRATION — no research findings or human records", flush=True)
    x, y, audit = load_development(args.input_dir)
    print(f"Development cases: {audit['eligible_development_cases']}; reserved test rows excluded.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        oof, folds, tuning = evaluate(x, y)
    metrics = pd.DataFrame([row for method in METHODS for row in metric_rows(y, oof[method], method)])
    comparisons = compare_with_affine(y, oof, folds, args.bootstraps)
    source_files = [Path(__file__)] + sorted((ROOT / "src").glob("*.py"))
    input_dir = args.input_dir.expanduser().resolve()
    config = {
        "experiment": "synthetic_score_mapping_demo_v1", "data_origin": SYNTHETIC_MARKER,
        "audit": audit, "utc_time": datetime.now(timezone.utc).isoformat(),
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in source_files},
        "input_sha256": {name: hashlib.sha256((input_dir / name).read_bytes()).hexdigest()
                         for name in ("predictions.csv", "fusion_split.json", "synthetic_manifest.json")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "traits": TRAITS, "methods": METHODS, "seed": SEED,
        "outer_folds": OUTER_FOLDS, "inner_folds_for_ridge": INNER_FOLDS,
        "ridge_alphas": RIDGE_ALPHAS, "selected_ridge_alphas": tuning,
        "huber_epsilon": 1.35, "huber_alpha": 0.0,
        "isotonic": "increasing; nearest fitted endpoint outside training input range",
        "post_prediction_clipping": False, "bootstrap_resamples": args.bootstraps,
        "primary_metric": "mean of five trait RMSEs from pooled out-of-fold predictions",
        "error_threshold_points": ERROR_THRESHOLD,
        "population": "fictional train plus validation IDs; common complete rows across methods",
        "limitations": [
            "Synthetic results demonstrate software behavior, not personality validity or lab findings.",
            "Distributions and biases were hand-chosen, without lab records or participant-derived parameters.",
            "No real LLM, interview, facial-feature, or video inference is performed.",
            "Ridge tuning is nested; comparing method families is exploratory model selection.",
            "Bootstrap is conditional on fixed OOF predictions and omits refitting and fold dependence.",
            "Reserved synthetic test rows are initially read as CSV columns, then excluded before evaluation.",
            "Undefined trait metrics are omitted from macro means; n_traits_* columns report counts.",
            "Diagnostic calibration coefficients do not change evaluated predictions.",
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, table in zip(OUTPUT_NAMES[:3], (metrics, folds, comparisons)):
        table.to_csv(out / name, index=False, float_format="%.8f")
    (out / OUTPUT_NAMES[3]).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("\nSYNTHETIC aggregate development results")
    columns = ["method", "n", "rmse", "mae", "r2", "p90_absolute_error", "error_gt_30_pct"]
    print(metrics.loc[metrics["trait"].eq("MACRO_AVERAGE"), columns].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nWrote three aggregate CSVs and one config JSON; no row-level predictions saved.")
    return out


if __name__ == "__main__":
    try:
        main()
    except (SafeError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from None
