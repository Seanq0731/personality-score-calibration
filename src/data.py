"""Local synthetic input generation and validation; no RIS integration."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .settings import SEED, TRAITS, SafeError

SYNTHETIC_MARKER = "independently_generated_synthetic_demo"


def checked_ids(values):
    if not isinstance(values, list) or not values:
        raise SafeError("A split list is missing or empty.")
    if any(isinstance(v, bool) or not isinstance(v, (str, int)) for v in values):
        raise SafeError("Split IDs must be strings or integers.")
    ids = [str(v).strip() for v in values]
    if any(not v for v in ids) or len(set(ids)) != len(ids):
        raise SafeError("A split list contains empty or duplicate identifiers.")
    return set(ids)


def generate_synthetic(directory, seed=SEED, n_train=200, n_val=50, n_test=50):
    """Generate arbitrary toy distributions, with no empirical lab parameters."""
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 1
           for n in (n_train, n_val, n_test)) or n_train + n_val < 50:
        raise SafeError("Use positive split sizes and at least 50 development rows.")
    directory = Path(directory).expanduser().resolve()
    names = ("predictions.csv", "fusion_split.json", "synthetic_manifest.json")
    if any((directory / name).exists() for name in names):
        raise SafeError("Synthetic inputs already exist; choose a new directory.")
    rng = np.random.default_rng(seed)
    total = n_train + n_val + n_test
    shared = rng.normal(size=(total, 1))
    latent = rng.normal(size=(total, len(TRAITS))) + 0.25 * shared
    reference = np.clip(96 + 22 * latent, 0, 192)
    # Deliberately hand-chosen compression, offsets, cross-trait mixing and noise.
    # These numbers do not estimate or reproduce any research population.
    prediction = 80 + 0.55 * (reference - 96)
    prediction += np.array([10, -15, 5, 0, 20])
    prediction += 0.08 * np.roll(reference - 96, 1, axis=1)
    prediction += rng.normal(0, 8, size=reference.shape)
    prediction[:, 2] += 0.002 * (reference[:, 2] - 96) ** 2
    prediction = np.clip(prediction, 0, 192)
    ids = [f"DEMO_{i:05d}" for i in range(total)]
    frame = pd.DataFrame({"subject_id": ids})
    for j, trait in enumerate(TRAITS):
        frame[f"pred_{trait}"] = prediction[:, j]
        frame[f"true_{trait}"] = reference[:, j]
    shuffled = rng.permutation(total)
    split = {
        "train_ids": [ids[i] for i in shuffled[:n_train]],
        "val_ids": [ids[i] for i in shuffled[n_train:n_train + n_val]],
        "test_ids": [ids[i] for i in shuffled[n_train + n_val:]],
    }
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(directory / names[0], index=False, float_format="%.10f")
    (directory / names[1]).write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "data_origin": SYNTHETIC_MARKER, "generator_seed": seed,
        "split_sizes": {"train": n_train, "validation": n_val, "reserved_test": n_test},
        "description": "Invented IDs and numerical scores. No human records or lab-derived parameters.",
        "files_sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                         for name in names[:2]},
    }
    (directory / names[2]).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return directory


def load_development(directory):
    directory = Path(directory).expanduser().resolve()
    # This marker documents the intended demo input. It is not proof of data provenance.
    with (directory / "synthetic_manifest.json").open(encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("data_origin") != SYNTHETIC_MARKER:
        raise SafeError("Use inputs produced by this project's synthetic generator.")
    with (directory / "fusion_split.json").open(encoding="utf-8") as f:
        split = json.load(f)
    groups = {k: checked_ids(split.get(k)) for k in ("train_ids", "val_ids", "test_ids")}
    train, val, test = (groups[k] for k in groups)
    if train & val or train & test or val & test:
        raise SafeError("Split membership overlaps.")
    development = train | val
    pred_cols = [f"pred_{t}" for t in TRAITS]
    true_cols = [f"true_{t}" for t in TRAITS]
    frame = pd.read_csv(directory / "predictions.csv",
                        usecols=["subject_id"] + pred_cols + true_cols,
                        dtype=str, keep_default_na=False)
    frame["subject_id"] = frame["subject_id"].str.strip()
    if frame["subject_id"].eq("").any() or frame["subject_id"].duplicated().any():
        raise SafeError("Prediction file has empty or duplicate identifiers.")
    audit = {f"nominal_{k}": len(v) for k, v in groups.items()}
    audit["prediction_rows_total"] = len(frame)
    audit["rows_excluded_outside_development"] = int((~frame["subject_id"].isin(development)).sum())
    frame = frame.loc[frame["subject_id"].isin(development)].copy()
    audit["development_ids_missing_predictions"] = len(development) - len(frame)
    numeric = frame[pred_cols + true_cols].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1)
    audit["development_rows_excluded_nonfinite"] = int((~valid).sum())
    numeric = numeric.loc[valid]
    if ((numeric < 0) | (numeric > 192)).to_numpy().any():
        raise SafeError("Development scores outside the demo's 0–192 range.")
    frame = frame.loc[valid, ["subject_id"]].join(numeric)
    frame = frame.sort_values("subject_id", kind="mergesort")
    if len(frame) < 50:
        raise SafeError("Fewer than 50 complete development cases.")
    audit["eligible_development_cases"] = len(frame)
    return (frame[pred_cols].to_numpy(dtype=float), frame[true_cols].to_numpy(dtype=float), audit)
