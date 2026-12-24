# Aether | Climate & Energy Risk Intelligence

**Understand how uncertain wind generation affects contractual exposure.**

Independent research project for energy risk analysts and renewable portfolio teams. Relevant to climate-risk modelling in insurance and reinsurance.

**Skills demonstrated:** probabilistic forecasting · settlement modelling · model validation · Python · FastAPI · CI/CD

[![Tests](https://github.com/miriandrago/aether-investment-intelligence/actions/workflows/tests.yml/badge.svg)](https://github.com/miriandrago/aether-investment-intelligence/actions/workflows/tests.yml) · [Interactive demo](https://aether-investment-intelligence.streamlit.app/) · [Technical evidence](docs/mvp-consolidation.md)

## Python SDK

Install the lightweight open-source library independently of the web app:

```bash
python -m pip install "aether-energy-risk @ git+https://github.com/miriandrago/aether-investment-intelligence.git"
```

```python
from aether_risk import shortfall_curve
risk = shortfall_curve([20, 50, 80], [25, 50, 75], weights=[0.2, 0.5, 0.3])
print(risk.probability_shortfall)
print(risk.expected_shortfall_mwh)
```

[SDK documentation](docs/sdk.md) · [Offline examples](examples/) · [Changelog](CHANGELOG.md)

The library computes marginal risk from supplied scenarios and reconciles
inconsistent model estimates; an optional experimental ML model can be trained
on user-provided data. No pretrained model or live data access is included.

## What it does

- Estimates the likelihood and expected size of wind generation shortfalls at contractual thresholds.
- Models energy settlement and hypothetical financial exposure.
- Compares predictions with statistical baselines using chronological evaluation and traceable evidence.

## Why this matters for (re)insurance

A low-generation parametric cover can pay when an agreed generation index falls below a threshold. Estimating trigger probability and expected deficit helps assess exposure. Basis risk requires comparing payouts with an independent loss measure, or an explicitly labelled loss proxy. Aether's current model estimates energy deficits; it does not price real insurance contracts or settle claims. The [Hornsea One worked example](docs/hornsea-parametric-case.md) evaluates six hypothetical triggers, their mismatch to observed generation and historical-price exposure proxies over 88 matched test days.

## Evidence

In a separate retrospective UK multi-unit wind study (110 dates, including 36 test dates; not the Hornsea One case), expected-shortfall estimates had roughly 9–11% lower mean-squared error than a historical conditional-average baseline across five contractual thresholds. This is a modest improvement on a limited test sample, not prospective evidence or financial savings. [Reproducible results](data/uk_sdk_lead_ablation_case.json).

## Explore

The public demo includes earlier research and synthetic energy scenarios, not the latest experimental risk SDK.

```bash
pip install -r requirements.txt
streamlit run app.py
```

- [Risk model](contract_risk_sdk.py) · [Tests](tests/) · [Research experiments](research/)
- [Evidence and limitations](docs/mvp-consolidation.md) · [Data provenance](docs/data-provenance.md)
- [Prospective pilot protocol](docs/private-pilot-runbook.md)

Research prototype. No verified financial savings, insurance pricing, or production authorization.
