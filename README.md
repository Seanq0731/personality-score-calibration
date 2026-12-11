# Personality Score Calibration — Synthetic Demonstration

Compare seven approaches to calibrating five numerical personality-score
predictions. This is a local portfolio adaptation of `compare_score_mappings.py`
source excerpts supplied by Sean Qin in a ChatGPT conversation. It is not a
byte-for-byte copy of a RIS repository and does not connect to RIS.

**All demonstration inputs are independently generated fictional numbers and
IDs. All resulting metrics are synthetic demonstration results, not research
findings or evidence that personality can be reliably inferred.** The project
does not call an LLM or process interviews, video, audio, or facial features.

## Quick start

Use Python 3.9 or newer. Open this folder in VS Code. An isolated environment is
recommended if your current Python does not already contain the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

`requirements-tested.txt` records the exact library versions used for the
included local verification, if you want to recreate that environment.

Create the fictional inputs, then run the demonstration:

```bash
python3 scripts/generate_synthetic_data.py
python3 scripts/run_demo.py
```

The compatibility entry point also works:

```bash
python3 compare_score_mappings.py
```

Generated inputs and reports may already exist in the local working copy.
Generation and evaluation deliberately refuse to overwrite their named files.
For another run, choose fresh directories:

```bash
python3 scripts/generate_synthetic_data.py --output-dir data/another_demo --seed 7
python3 scripts/run_demo.py --input-dir data/another_demo --out-dir outputs/another_demo
```

Use `--bootstraps 100` for a faster demonstration. The default is 2,000; the
actual number used is recorded in the configuration file.

## What the benchmark does

The methods are unchanged predictions, training mean, training median,
trait-wise affine regression, trait-wise Huber regression, increasing isotonic
regression, and multivariate Ridge regression using all five input scores.
Affine belongs to the same method family as the predecessor lab calibration;
this project does not claim that basic affine calibration was invented here.

Five outer folds produce out-of-fold predictions. Ridge selects one shared
alpha from 0.1, 1, 10, 100, and 1000 using three inner folds. Scaling is fitted
inside each training split. The primary metric averages five separate trait
RMSEs from pooled out-of-fold predictions. Macro MAE is also reported, but it is
not the Ridge tuning criterion. Calibrated outputs are not generally clipped
to 0–192; isotonic uses its fitted endpoint values for out-of-range queries.

Each input row has a unique fictional `subject_id`, so row-level folds keep
each accepted ID together. This is not a general repeated-measures/grouped-CV
implementation. The loader rejects duplicate identifiers and overlapping
declared splits.

## Fictional data contract

`scripts/generate_synthetic_data.py` creates three files under `data/synthetic`:

| File | Contents |
| --- | --- |
| `predictions.csv` | One fictional ID, five `pred_<trait>` columns, five `true_<trait>` columns |
| `fusion_split.json` | Disjoint lists named `train_ids`, `val_ids`, and `test_ids` |
| `synthetic_manifest.json` | Synthetic origin label, generator seed, split sizes, and file hashes |

The exact traits are Negative Emotionality, Extraversion, Open-Mindedness,
Agreeableness, and Conscientiousness. Preserve spaces and punctuation in column
names. The default generator makes 200 training, 50 validation, and 50 reserved
test cases. Hand-chosen distributions add compression, offsets, cross-trait
mixing, a nonlinear term, and noise. No distributions or parameters were fitted
to lab participants. This construction intentionally illustrates calibration;
performance on it should not be generalized to real data or methods rankings.

The marker documents provenance, but cannot prove arbitrary inputs are
synthetic. Use only the provided generator for this demonstration. The loader
initially reads ID/score columns for all fictional rows and then restricts
evaluation to train plus validation. Reserved test cases receive no evaluation.
Rows with nonfinite development scores are removed for all methods; remaining
development inputs must lie within 0–192 and contain at least 50 complete cases.

## Reports

| File under `outputs/demo` | Contents |
| --- | --- |
| `score_mapping_metrics.csv` | Per-trait and macro accuracy/calibration diagnostics |
| `score_mapping_fold_metrics.csv` | Macro metrics for each method and outer fold |
| `score_mapping_vs_affine.csv` | Differences versus affine, approximate intervals, and tail-error diagnostics |
| `score_mapping_config.json` | Settings, input audit, hashes, dependency versions, limitations |

These reports do not save row-level predictions. Metrics include RMSE, MAE,
R², Pearson/Spearman correlations, signed bias, predicted/reference SD ratio,
90th-percentile absolute error, percentage above 30 error points, percentage
outside 0–192, and diagnostic calibration slope/intercept. Diagnostic fits
never alter evaluated predictions. Undefined metrics are omitted from macro
means; `n_traits_*` columns show how many traits contributed.

Intervals use a paired row bootstrap with all five traits kept together,
conditional on fixed out-of-fold predictions. They omit model refitting and
fold dependence. Exploring multiple method families is model selection, not
independent confirmation or a formally established winning method.

## Contributions and provenance

Sean reports that the original comparison script was created during his
research with ChatGPT assistance to extend an existing basic calibration
implementation. The underlying GPT prediction infrastructure and earlier
calibration implementation were inherited lab work. This public-facing draft
adapts only the excerpts Sean supplied in chat; no cluster files were fetched.
See `CONTRIBUTIONS.md` for the distinction between the research contribution
and the local demonstration changes.

The previously discussed historical reduction in research MAE is not a result
verified by this project and is not reproduced or claimed here. No raw lab
inputs, participant-derived statistics, historical research outputs, or private
credentials are included. The GitHub repository is initially private.
Authorization for public distribution of lab-associated source and a public
license have not been established by preparing this demonstration.

Generated `data/` and `outputs/` folders are excluded by `.gitignore`. The
downloadable working copy includes fictional example inputs and aggregate demo
reports for inspection; they can always be recreated with the commands above.

## Verification

```bash
python3 -m unittest discover -s tests -v
```

Tests generate fresh fictional inputs in temporary directories. They cover
reserved-test exclusion, identifier/split checks, consistent case exclusions,
known calibration behavior, query-independent scaling, outer-fold separation,
macro metrics, aggregate reports, and refusal to overwrite existing results.

## Files

| File | Purpose |
| --- | --- |
| `src/calibration.py` | Calibration methods and nested Ridge tuning |
| `src/evaluation.py` | Metrics, outer evaluation, bootstrap comparisons |
| `src/data.py` | Fictional generator and input validation |
| `src/settings.py` | Trait names and benchmark defaults |
| `compare_score_mappings.py` | Local synthetic CLI and report writing |
| `scripts/generate_synthetic_data.py` | Generate fictional inputs |
| `scripts/run_demo.py` | Convenience runner |
| `tests/test_pipeline.py` | Behavioral and isolation checks |
