# Aether | Climate & Energy Risk Intelligence

**Quantify the risk of renewable generation falling short of contractual commitments.**

Aether is an independent research prototype for renewable-energy risk analysts, direct marketers and portfolio teams. It combines probabilistic machine learning, contract exposure calculations and auditable evidence to support risk assessment under uncertain wind generation.

[![Tests](https://github.com/miriandrago/aether-investment-intelligence/actions/workflows/tests.yml/badge.svg)](https://github.com/miriandrago/aether-investment-intelligence/actions/workflows/tests.yml/badge.svg) · [Interactive demo](https://aether-investment-intelligence.streamlit.app/) · [Technical evidence](docs/mvp-consolidation.md)

## What it does

- **Quantifies exposure:** estimates the probability and expected MWh of a generation shortfall across contract commitment levels.
- **Supports scenario analysis:** evaluates synthetic energy cash flows and contractual exposure; no trading or automatic decisions.
- **Makes results auditable:** chronological train/calibration/test splits, matched statistical baselines, authenticated experimental evidence and explicit limitations.

## Evidence at a glance

| Experiment | Recorded result |
|---|---|
| UK wind retrospective, 110 dates / 22,888 eligible records | 9.27–11.23% lower normalized expected-deficit MSE than the empirical reference across five commitments |
| Joint date-block sensitivity, 36 test dates | All ten deficit-MSE comparisons positive in each of 40,000 resamples |
| Synthetic five-level SDK latency | 4.9× median speedup on a shared CI runner, identical outputs |

[Retrospective benchmark](data/uk_sdk_lead_ablation_case.json) · [Robustness](data/uk_joint_block_sensitivity_case.json) · [Latency](data/uk_risk_curve_latency_case.json)

These are retrospective and synthetic engineering results, not verified financial savings. Probability and portfolio-risk superiority are not established. Prospective validation and customer testing remain pending.

## How to explore

The public demo includes earlier research and energy scenario tools; it is not a deployed version of the latest experimental SDK.

```bash
python -m venv .venv
# Activate your environment, then:
pip install -r requirements.txt
streamlit run app.py
```

**Stack:** Python, NumPy, pandas, scikit-learn (optional research dependency), FastAPI, Streamlit, GitHub Actions.

## Relevance to insurance and reinsurance

The transferable capability is estimating climate-sensitive exposure and validating quantitative models with traceable data. Renewable-energy insurance, parametric trigger design and basis-risk analysis are potential applications, **not implemented insurance products or validated claims workflows**. Aether's current use case remains energy risk.

## Repository layout

- `tests/` — automated unit and integration tests.
- `research/` — standalone validation and performance experiments.
- `data/` — aggregate experiment outputs and provenance.
- `docs/` — technical documentation, protocols and limitations.

The current application entry points and SDK modules remain at the repository root for compatibility.

Run the test suite from the repository root (Linux/macOS):

```bash
PYTHONPATH=.:tests:research python -m unittest discover -s tests -v
```

## Explore the code and evidence

- [Risk SDK](contract_risk_sdk.py) — experimental unit-level risk model.
- [Data and results](data/) — recorded aggregate experiments.
- [Technical documentation](docs/mvp-consolidation.md) — reproducibility, failed experiments and release gates.
- [Private pilot protocol](docs/private-pilot-runbook.md) — planned prospective validation.
- [Research history (previous README)](https://github.com/miriandrago/aether-investment-intelligence/blob/9cea566fb864bccb90bc515b45c59c99a107b04d/README.md).

Research prototype, not investment, underwriting or legal advice. No production authorization.
