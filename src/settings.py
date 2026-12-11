"""Settings reproduced from the source excerpts supplied by Sean in chat."""

TRAITS = (
    "Negative Emotionality", "Extraversion", "Open-Mindedness",
    "Agreeableness", "Conscientiousness",
)
METHODS = (
    "original", "train_mean", "train_median", "affine",
    "huber", "isotonic", "ridge_five_scores",
)
SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 3
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
ERROR_THRESHOLD = 30.0
BOOTSTRAPS = 2000
OUTPUT_NAMES = (
    "score_mapping_metrics.csv", "score_mapping_fold_metrics.csv",
    "score_mapping_vs_affine.csv", "score_mapping_config.json",
)


class SafeError(ValueError):
    """An input or configuration issue that can be explained without records."""
