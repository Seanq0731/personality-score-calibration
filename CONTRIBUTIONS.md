# Contribution record

## User-confirmed research contribution

Sean Qin confirmed in conversation that `compare_score_mappings.py` was
developed during his research with ChatGPT assistance for Experiment 1. It
systematically compares affine, Huber, isotonic, and multivariate Ridge
score mappings using cross-validation and diagnostic metrics, alongside
original predictions and simple mean/median reference baselines.

The project already had a basic calibration implementation. The original
GPT prediction pipeline, other researchers' models, and the prior calibration
script are not claimed as Sean's independent implementations. The precise
line-level history of the research script has not been independently audited.

## This local demonstration

Prepared using only Python source excerpts and configuration values supplied
in the conversation. No RIS connection, cluster filesystem inspection, lab
dataset transfer, or other lab-script copying was performed for this project.

Changes for the demonstration:

- Separate calibration, evaluation, data, and settings modules.
- Local configurable input/output directories, with no cluster path defaults.
- Independently generated toy inputs and a synthetic provenance manifest.
- Explicit contributing-trait counts for macro metrics with undefined values.
- Reproducibility hashes for source and synthetic inputs, plus behavioral tests.
- Documentation separating simulated outcomes from historical research results.

This is an adaptation, not an independently implemented clean-room work or a
byte-identical archive of the original script. Creating a local demonstration
does not establish authorization or a license for public distribution of
lab-associated code. The repository is initially uploaded privately; permission
for public distribution of lab-associated source has not been recorded.
