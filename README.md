# Aether | Climate & Energy Investment Intelligence Agent

**Evidence-first investigation of unusual German electricity prices, with bounded tool use and transparent financial scenarios.**

Aether is an independent research/portfolio prototype. It is not affiliated with any energy company, investment manager or insurer. It is not an investment recommendation or a validated forecasting or causal attribution model.

## Interactive workspace

The Streamlit application contains two modes: a regulator-sourced historical reference case with interactive revenue sensitivity, and a tool-driven investigation of a chosen date window.

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

No private documents, API keys or paid subscriptions are needed for the reference case. Internet access is required for live historical retrieval. Optional Ollama execution requires a separately running local model.

[Historical case: 12 December 2024](docs/historical-case.md) · [Agent source](aether.py) · [Tests](test_aether.py) · [CI workflow](.github/workflows/tests.yml)

The historical reference is independently reported by the German regulator: EUR 936.28/MWh, 1.4 GWh combined wind and solar generation, and 66.8 GWh consumption. These values are not the output of an Aether run.

## Why Aether?

A sharp electricity-price movement can have several competing explanations. Instead of asking a language model to guess why a price moved, Aether detects a historical price spike, collects market and meteorological context, checks hypotheses and produces a structured evidence report. A reference wind asset illustrates sensitivity of one-hour gross revenue to the observed price difference. All calculations use Python rather than an LLM.

## Quick start

Python 3.10+; no Python dependencies or credentials for the core historical investigation. Internet access is needed to fetch public data.

    python -m unittest -v
    python aether.py --start 2024-12-09 --end 2024-12-16 --output report.json

The end date is exclusive; dates are UTC. No user-supplied documents are required. The historical default covers a period of interest in the German electricity market; no result for this period is claimed until the live run is performed. The current version accepts 1–31 day scan windows ending no later than 2025-10-01.

Optional local LLM tool ordering, after installing Ollama and pulling a supported model:

    ollama pull llama3.2
    python aether.py --model llama3.2 --output report.json

The optional LLM selects the order of allowed tools; it cannot execute arbitrary commands or change numerical results. Invalid decisions and unavailable local models fall back to deterministic ordering. All six checks remain mandatory once an event is found. Without a model, the agent is rule-driven, not generative AI.

## Investigation flow

    SMARD price series
       -> robust event detector (historical same-UTC-hour median and MAD)
       -> bounded planner
       -> wind / solar / demand / forecast / weather / revenue tools
       -> directional hypothesis checks
       -> JSON report with evidence, sources, status and tool trace

The default detector requires at least 14 historical same-hour values, a robust score of at least 3 and an absolute price increase of at least EUR 40/MWh. A 10% directional comparison threshold is illustrative and has not been calibrated. The highest-scoring event in the requested scan window is investigated. Missing values are not treated as zeros. Generation totals use only common timestamps.

### Financial scenario

Gross revenue difference = (event price minus baseline median price) × reference MW × assumed capacity factor × one hour.

The 10 MW reference capacity and 20%, 50%, 80% capacity factors are illustrative, editable assumptions, not real asset data. They do not measure profit, investment returns, realized losses, balancing costs or hedging exposure.

## Data sources and provenance

- Bundesnetzagentur, SMARD: https://www.smard.de/en — German generation, demand and published forecasts; German/Luxembourg day-ahead price. SMARD data terms must be respected (CC BY 4.0 where applicable).
- SMARD chart JSON interface, community-maintained endpoint documentation: https://github.com/bundesAPI/smard-api — unofficial interface; subject to changes.
- Open-Meteo Historical Weather API: https://open-meteo.com/en/docs/historical-weather-api — contextual modeled wind and gusts at three sample locations. Check applicable attribution and service terms.

The report records source URLs for successful retrievals. Weather data are not national or wind-farm-weighted observations. Forecast vintage is not verified; the retrospective comparison must not be interpreted as a real-time trading backtest. Data may be revised.

## Verification status

The original prototype passed five local unit/integration tests on synthetic fixtures, including missing-data handling, timestamp intersection, price detection with past-only baselines, adaptive tool ordering and a complete investigation. Network access was unavailable in the development environment, so live API calls, the historical case study and local LLM execution were not validated. No performance, revenue improvement or scientific novelty is claimed.

## Scope and next steps

- The current implementation investigates wind, solar and load associations, plus forecast differences and weather context; imports, power-plant outages and grid constraints are not modeled.
- No causal inference; a directional check is not proof of the cause.
- The local LLM is an optional bounded planner, not an unrestricted multi-agent architecture.
- No continuous monitoring, database, hosted deployment or trading capability in this release. A Streamlit workspace is included but has not been runtime-tested in this environment.
- Next: validate source schemas and coverage on real data, add import and outage data, evaluate detection thresholds across multiple historical events, record model-selection provenance and compare investigation coverage against a static baseline.

**Skills demonstrated:** Python, public data integration, time-series statistics, bounded tool orchestration, AI governance concepts, transparent scenario analysis and automated testing.

## Continuous integration

The GitHub Actions workflow runs offline tests and Python syntax checks on pushes. A manually triggered historical smoke test retrieves public data and stores the resulting JSON report as a workflow artifact. A successful workflow run must be verified before claiming validation. See [Actions](https://github.com/miriandrago/aether-investment-intelligence/actions).

## License

MIT for the software; third-party data retain their own terms and attribution requirements.
