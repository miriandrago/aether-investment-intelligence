# Tests

Run the main suite from the repository root:

```bash
pip install -r requirements.txt
PYTHONPATH=.:tests:research python -m unittest discover -s tests -v
```

Install scikit-learn for the optional research tests. Dedicated GitHub Actions workflows exercise selected model and source paths. Do not interpret skipped optional tests as passed tests.
