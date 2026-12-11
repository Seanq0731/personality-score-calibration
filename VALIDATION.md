# Local synthetic-demo verification — December 11, 2026

The source in this project was adapted only from excerpts supplied in chat.
No RIS connection, lab-data access, or GitHub publication was performed.

Commands completed successfully:

```bash
python3 -m unittest discover -s tests -v
python3 scripts/generate_synthetic_data.py
python3 scripts/run_demo.py
```

- All 13 tests passed.
- Default generator produced 300 fictional cases: 200 train, 50 validation,
  and 50 reserved test cases.
- The benchmark evaluated 250 development cases in five outer folds, with
  three-fold inner Ridge tuning and 2,000 paired bootstrap resamples.
- Output schemas verified: 42 trait/macro rows, 35 outer-fold rows, and seven
  comparison rows, plus one JSON configuration.
- None of the three aggregate CSV reports has a `subject_id` column.
- Reserved test cases were excluded from evaluation.
- Repeat generation and evaluation refuse to overwrite their named files.
- Numerical outcomes in `outputs/demo/` concern only the toy generator. They
  do not verify historical research findings or establish real-world validity.

Exact library versions are recorded in `requirements-tested.txt`; source and
input hashes are recorded in `outputs/demo/score_mapping_config.json`.
