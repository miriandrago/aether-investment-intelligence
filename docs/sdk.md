# Aether Energy Risk — Python library

A small, offline library for turning uncertain generation forecasts into
interpretable **marginal shortfall risk curves**. Use it with ensemble forecasts,
scenario generators, or independent probability/expected-deficit models.
The package contains Aether's existing finite-support risk reconciliation and
experimental gradient-boosting model, without its Streamlit app or API server.

## Install

Python 3.11 or newer. Install the source directly from GitHub (the distribution
is not yet hosted on PyPI):

```sh
python -m pip install "aether-energy-risk @ git+https://github.com/miriandrago/aether-investment-intelligence.git"
```

For the optional experimental ML model:

```sh
python -m pip install "aether-energy-risk[ml] @ git+https://github.com/miriandrago/aether-investment-intelligence.git"
```

The core needs only NumPy and needs no credentials, network, trained model,
or bundled weather data at runtime.

## 1. Scenario-based shortfall curve

```python
from aether_risk import shortfall_curve

risk = shortfall_curve(
    generation_mw=[20, 50, 80],
    commitments_mw=[25, 50, 75],
    weights=[0.2, 0.5, 0.3],
    duration_hours=0.5,
)
print(risk.probability_shortfall)  # approximately (0.2, 0.2, 0.7)
print(risk.expected_shortfall_mwh)  # approximately (0.5, 3.0, 11.75)
```

For random generation G and commitment C, the probability is P(G < C);
the expected energy shortfall is E[max(C − G, 0)] × interval duration (hours).
This is an expected physical deficit, **not** financial expected shortfall/CVaR.
Weights are relative positive mass, normalized internally; signed generation
is supported. Commitments must be nonnegative and increasing.

## 2. Reconcile independent model estimates

```python
from aether_risk import reconcile_risk, support_from_training

support = support_from_training([0.08, 0.3, 0.65, 0.9], [0.25, 0.5, 0.75])
result = reconcile_risk(
    thresholds=[0.25, 0.5, 0.75],
    probability=[0.55, 0.35, 0.80],
    expected_deficit=[0.10, 0.05, 0.28],
    support=support,
)
print(result.weights)
print(result.probability_shortfall)
print(result.mean_squared_moment_error)
```

Probability and expected-deficit curves from independent fits can contradict
each other. A projected-gradient solver in Aether fits one nonnegative
finite-support probability distribution to those supplied moments. Each
threshold, support value and deficit must be measured as a fraction of the
same capacity. The output yields nondecreasing risk curves and convex
expected deficit. The residual quantifies how far the reconciled moments
move from the inputs. This is an approximate equal-weight optimization, not
proof that the distribution is calibrated; the support can miss rare tails.

## 3. Experimental ML model

With the `ml` extra installed, import
`from aether_risk.contract_model import ContractRiskModel`. Its existing
research interface fits chronological training and calibration DataFrames
(`date, actual, forecast, capacity, period, issue_lead_h`) and predicts from
the four forecast fields without actual generation. It supports half-hour
periods 13 and 37 and commitment levels from 25% to 75% of reported capacity;
only the 25%, 50% and 75% anchors have been evaluated in the original model.
Prediction results retain out-of-training-range flags and limitations.
See [the runnable training example](../examples/fit_contract_model.py).

This is not a pretrained model, a live forecast service, an insurance pricing
system, or a portfolio risk engine. Models require independently validated
data and should not be used for operational or financial decisions on the
basis of this release alone.

## Reproduce and test

```sh
python -m pip install '.[ml]'
python examples/risk_curve.py
python examples/fit_contract_model.py
python -m unittest discover -s tests -p 'test_aether_risk.py' -v
```

Both examples use synthetic input only. Existing retrospective research
remains in the repository; see the main README for the actual experiments and
their limitations. No private or external data is packaged into this library.

## Contributing

Use [GitHub issues](https://github.com/miriandrago/aether-investment-intelligence/issues)
for reproducible defects, documentation suggestions, and feature requests.
Include Python and package versions, minimal synthetic inputs, expected
behavior and actual behavior. Please do not upload private client data or API
credentials.

MIT licensed. Initial 0.1.0 release: the curve utilities are tested against
analytical cases; the trained model remains experimental and API compatibility
may change before 1.0.
