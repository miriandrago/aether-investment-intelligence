# Research experiments

Standalone, reproducible validation scripts. They are not production features or customer-facing services.

Run from the repository root with the experimental dependencies installed:

```bash
pip install -r requirements.txt 'scikit-learn>=1.5,<2'
PYTHONPATH=.:tests:research python research/uk_label_sensitivity.py
```

Some scripts reacquire historical or current source data. Follow the specific source terms and [consolidation notes](../docs/mvp-consolidation.md). Archived aggregate results are in [data/](../data/); CI run IDs are stored in report provenance. A passing retrospective benchmark is not a verified prospective or financial outcome.

The scripts were relocated without changing their original contents. The historical README is pinned in the root README, so historical reproduction remains possible at the original commit.
