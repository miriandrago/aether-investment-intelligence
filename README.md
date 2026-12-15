# Aether Investment Intelligence
### Climate, Energy & Regulatory Risk Copilot

[![Aether tests](https://github.com/miriandrago/aether-investment-intelligence/actions/workflows/tests.yml/badge.svg)](https://github.com/miriandrago/aether-investment-intelligence/actions/workflows/tests.yml)

[![Open live demo](https://img.shields.io/badge/Streamlit-Live%20demo-FF4B4B?logo=streamlit&logoColor=white)](https://aether-investment-intelligence.streamlit.app/)

**[Launch the interactive public demo](https://aether-investment-intelligence.streamlit.app/)** · No API key required.

Evidence-first investment research: investigate historical energy-market events, retrieve traceable regulatory evidence, explore synthetic renewable-asset revenue scenarios, and record human review before research export.

**Independent research prototype.** Not affiliated with Allianz or another financial institution. No trading, investment advice, legal advice, or compliance certification.

## Aether 3.0 — Energy Risk Lab

The original AI research copilot remains available. The new Energy Risk Lab adds a deterministic, seller-perspective cash-flow model with 15-minute intervals for fixed-volume physical PPAs, pay-as-produced PPAs (assuming buyer balancing responsibility), and merchant sales.

The model separates signed day-ahead trades, intraday forecast adjustments and residual imbalance settlement. It validates ordered, consecutive UTC quarter hours and supports negative prices. A counterfactual without intraday adjustment measures the scenario-specific financial effect of acting on a revised forecast. The public demo uses synthetic constant MW profiles and assumed prices; it does not fetch observed reBAP data or forecast actual production. This is not a full German TSO billing implementation or a fair-value PPA model.

- [Official German imbalance price information](https://www.netztransparenz.de/en/Balancing-Capacity/Imbalance-price/Uniform-imbalance-price-reBAP)
- [Quarter-hour settlement context (TransnetBW)](https://www.transnetbw.de/en/energy-market/balancing-group-management/balancing-group-billing)
- [PPA structures (Pexapark)](https://pexapark.com/faq/)

Local API: authenticated `POST /energy-risk/settlement` accepts 1–2,976 consecutive quarter-hour intervals, a contract type and an intraday adjustment fraction. Each interval contains UTC timestamp, forecast MWh, updated forecast MWh, actual MWh, contracted MWh and separate PPA/day-ahead/intraday/imbalance prices in EUR/MWh. See FastAPI `/docs`. It returns signed settlement legs, residual shortfall/surplus, interval results and the no-adjustment counterfactual. The API is read-only with respect to reports; it does not place trades or persist data.

The public Energy Risk Lab is separate from the original research report and approval flow. Forecast models, historical reBAP data integration, PPA valuation, curtailment, battery dispatch, commercial validation and private-cloud deployment are future work.

## Aether 3.1 — Predictive intelligence experiment

A lightweight ridge regression calibrates published German national onshore wind forecasts, with empirical residual quantiles and complete historical residual-day blocks. Training uses October 2024, calibration November 2024, and the held-out assessment 1–15 December 2024. Reproduce with `python evaluate_wind.py`; missing data fail rather than silently falling back to synthetic values.

[Actual CI experiment and downloadable report](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49545585192) · [Recorded public case](data/wind_calibration_case.json)

| Held-out metric (360 hours) | Published forecast + residual calibration | Experimental ridge |
|---|---:|---:|
| Median MAE (MWh/hour) | 1,016.85 | 1,095.49 |
| P10–P90 coverage (nominal 80%) | 84.44% | 82.50% |
| Mean pinball loss | 319.28 | 343.38 |

The unadjusted published forecast has MAE 1,015.23 MWh/hour. The ridge model **did not outperform** the baseline; do not deploy it as a more accurate forecaster. The public predictive intelligence tab shows the recorded experiment, not a live prediction. Thirty historical residual-day scenarios propagate experimental forecast errors through the 3.0 financial engine using fixed assumed prices and hypothetical exposure to 0.1% of national generation. These scenario quantiles are not calibrated financial risk probabilities.

The forecast archive's issue vintage is not independently verified, so this is not a trading backtest. Asset-level production, actual settlement prices, weather model inputs with verifiable issuance times, additional seasons and independent model selection remain future work. [Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api) is a candidate for the next weather-input experiment; it is not integrated here.

## Aether 3.2 — Weather-to-financial risk pilot

`weather_risk.py` implements a research benchmark using the Open-Meteo Previous Runs archive (ICON-EU wind at 10 and 100 m, 24-hour offset) at three illustrative German locations and SMARD national onshore generation. The initial requested window is October 2024–September 2025, not a two-year dataset. Training is October–April, validation May–June, test July–September, with 48-hour embargoes before the later partitions. The weather-only model never uses observed weather or actual generation as input.

The quantile model implementations (Histogram Gradient Boosting, LightGBM and XGBoost) estimate P10, P20, P50 and P90. Optional comparison selects the candidate with the lowest validation pinball loss before evaluating the selected candidate on the untouched test partition; the benchmark compares median errors, low-generation recall/precision, interval coverage and pinball loss against raw and validation-residual-calibrated published SMARD forecasts. Quantile outputs are sorted to handle crossing. An illustrative asymmetric deviation penalty uses €120/MWh of shortfall and €30/MWh of surplus, for a hypothetical 0.1% national exposure; P20 follows the corresponding penalty ratio. This is not actual reBAP settlement, a trading backtest, or a forecast of profit. The operator forecast issuance vintage is unverified.

Reproduce locally:

```bash
pip install 'scikit-learn>=1.5,<2' 'numpy>=1.26,<3'
python weather_risk.py --lead 24
# Optional multi-model comparison; select only on validation
pip install 'lightgbm>=4.5,<5' 'xgboost>=2.1,<4'
python weather_risk.py --lead 24 --compare --output weather-risk-24h.json
# Repeat with --lead 48 or --lead 72 and distinct output files
```

[Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) · [Initial CI experiment](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49546590878)

The data join checks UTC timestamps, units, duplicate records and minimum partition coverage; failure is explicit. Archive requests now retry transient HTTP/connection errors, use bounded timeouts, and print each requested location/window. The initial live experiment failed during the TLS handshake, before model training. [Retry](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49547271499). The embargo is at least 48 hours and increases with the requested lead. [Synthetic integration smoke (not forecasting evidence)](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49547477971). The initial 24-hour external-data experiment is verified; see the results below. There is no claim of improved accuracy or economic savings. A two-year archive, real-data validation of additional lead times and model comparison, asset-level validation, observed price integration and production inference remain separate future work. Confirm source licensing and provider access before commercial use.

### Verified one-year German weather benchmark

[Successful real-data run](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49547271499) · [Recorded case](data/weather_risk_case.json)

All three weather locations returned 8,760 hourly records; the matched experiment used 5,040 training hours, 1,416 validation hours and 2,208 test hours. The initial HGB weather-only model was substantially worse than the operator forecast.

| July–September 2025 | Weather-only HGB | Published SMARD | Published + residual calibration |
|---|---:|---:|---:|
| MAE (MWh/hour) | 2,392.18 | 1,022.87 | 1,039.83 |
| Low generation recall | 36.24% | 77.52% | 83.49% |
| P10–P90 coverage | 68.16% | — | 82.65% |
| Illustrative penalty (€) | 265,614.38 (P20) | 166,079.60 (point) | 131,618.78 (P20) |

The calibrated operator commitment incurred about 20.75% less assumed penalty than the raw operator point forecast. This is a scenario-specific comparison of decision rules, not demonstrated AI savings or actual settlement. The simple calibration is the relevant baseline for future models. Coverage below nominal 80% also indicates weather-only undercoverage.

The optional `--hybrid` flag learns conditional residual quantiles using the published operator forecast and archived weather inputs; the operator forecast vintage is unverified. It is restricted to 24 hours. Because the July–September test outcomes have already been inspected, the next comparison on these dates is developmental, not a fresh confirmatory holdout. [Hybrid experiment](https://github.com/miriandrago/aether-investment-intelligence/actions). Fresh data and independently verified issue times are required before claiming deployable superiority.

### Independent asset-level benchmark preparation (Great Britain)

The original German experiment remains separate. The three quantile-model implementations successfully fitted, selected on validation, and evaluated a held-out synthetic dataset in [run 49547477971](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49547477971); all 47 unit/integration tests also passed. This only verifies software execution, not predictive accuracy.

As a second data path, `heft_audit.py` downloads and verifies four pinned files from Browell (2025), *Hybrid Energy Forecasting and Trading Competition Data*, [doi:10.5281/zenodo.13950764](https://doi.org/10.5281/zenodo.13950764). The selected subset includes two archived ICON-EU forecast windows for Hornsea 1 and energy-market CSVs. It records file SHA-256, schema, missing values and forecast reference/valid-time coordinates; a checksum mismatch fails the audit. The first acquisition reached all four verified downloads but failed on an assumed NetCDF coordinate name. The revised schema audit records time-coordinate candidates and flags unresolved timing rather than assuming names. It does not train a model or claim economic performance. Do not combine UK settlement data with German reBAP assumptions. Data and provider licensing must be reviewed before commercial use.

[Independent data audit](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49547975474). Future benchmark requires validating the forecast availability cutoff, units and time alignment before fitting and evaluating on the separate competition period.

### Conditional forecast-error experiment — verified developmental result

[Actual hybrid run](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49550475979) · [Recorded metrics](data/hybrid_weather_case.json)

XGBoost was selected on validation pinball loss for the conditional residual model. On the previously inspected July–September 2025 period it reduced pinball loss from 359.80 to 341.81 (5.00%) and hypothetical P20 penalty from €131,618.78 to €124,147.78 (5.68%), compared to conventional residual calibration. Median MAE worsened from 1,039.83 to 1,057.42 MWh/hour, recall fell from 83.49% to 75.23%, and precision rose from 82.73% to 88.17%. Do not infer operational superiority from this development comparison: forecast vintage is unverified, prices are assumed, and this is not a fresh holdout.

### UK wind-only historical-price experiment

The [HEFTcom source audit](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49550429536) verified all four downloads. The actual forecast schema has `reference_time` (datetime), `valid_time` (integer lead axis 0–120), latitude and longitude. `heft_wind.py` implements a separate Hornsea 1 wind-only experiment using the documented previous-day 00 UTC reference run, same-run interpolation and 30-minute generation, day-ahead and single-system settlement price observations. The competition submission cutoff is 09:20 UTC on the previous day ([official guide](https://github.com/jbrowell/HEFTcom24)); actual source delivery latency is not independently recorded. A fixed UTC day rather than exact market-day calendar is used. Training, validation and February–May 2024 test dates are separated; a bidding quantile is chosen on validation revenue only. The cash flow uses the competition-inspired quadratic imbalance penalty and historical GBP prices, not German reBAP. It is wind-only, retrospective and compared to a simple training climatology; no official competition rank or commercial savings are claimed. 

Reproduce: install `xarray netCDF4 scikit-learn` with the existing dependencies and run `python heft_wind.py`. The external-data execution completed successfully: [run 49552249201](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49552249201) · [recorded result](data/heft_wind_case.json).

### UK historical-price results (wind-only)

The complete-day sample contains 3,504 training, 1,008 validation and 4,224 test half-hours. The test is 20 February–19 May 2024 (88 matched days). Weather ML MAE was 248.30 MW versus 465.63 MW for training climatology; mean pinball loss 91.63 versus 110.59. P10–P90 coverage was only 56.75% (nominal 80%), indicating substantial undercoverage. Validation-selected quantile commitments yielded simulated revenue of £47.697M versus £40.884M for climatology (+16.67%), with mean absolute imbalance 94.12 versus 167.23 MWh. Actual historical prices, a competition-inspired penalty and a weak climatological comparator are used; these are not actual trading revenues or official competition standings. The model needs independent calibration and a stronger baseline before commercial conclusions.

### New German temporal holdout (pre-specified)

`confirmatory_weather.py` reuses the original training and validation windows and model-selection rule; it excludes the inspected July–September 2025 period from evaluation and instead tests October–December 2025. The public archive can be revised; the original operator forecast issue times remain unverified. The paired daily penalty difference is evaluated with a seven-day circular block bootstrap (2,000 resamples), conditional on hypothetical prices and exposure; uncertainty does not make the scenario an actual financial backtest. The experiment completed successfully. Reproduce with `python confirmatory_weather.py` using the optional quantile model dependencies.

### German new temporal holdout — observed results

[Successful run](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49553068686) · [Recorded result](data/confirmatory_weather_case.json)

On 2,208 hours in October–December 2025, conditional XGBoost reduced pinball loss from 433.77 to 407.64 (6.02%), with median MAE 1,272.06 versus 1,282.50 MWh/hour and P10–P90 coverage 79.76% versus 74.18%. Low-generation recall declined from 86.32% to 77.78%. Simulated P20 penalty fell from €152,732.66 to €148,150.96 (3.00%). The 92-day paired block bootstrap estimated a 95% interval for the penalty difference of −€6,329 to +€15,625. It crosses zero; economic advantage is not statistically conclusive. Published forecast issue vintage is unverified, source revisions are possible, and the penalties are hypothetical rather than actual settlement costs.

### UK interval recalibration and stronger comparator

`heft_calibration.py` adds a separate calibration period (30 January–9 February 2024) and policy-selection period (10–19 February 2024), retaining the original training and February–May evaluation windows. A conformal-inspired expansion calibrates the prediction interval separately from the bidding decision. A monotonic isotonic-regression empirical power curve with residual quantiles is a stronger weather-informed comparator than climatology. Serial dependence and distribution shift prevent guaranteed coverage claims. The test period was already inspected, so this is developmental. [Evaluation run](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49554292631) · [Recorded result](data/heft_calibration_case.json). The expanded interval attained 98.37% coverage but widened from 371 to 986 MW, substantially overshooting the 80% target. HGB had lower MAE than the empirical power curve (248.30 vs 285.79 MW), but worse pinball loss (91.63 vs 72.50). The HGB strategy simulated £47.697M vs £43.119M (+10.62%); this is developmental, not an independent or commercial validation.

### Experimental model inference and German settlement data

`POST /energy-risk/predict` requires `X-Aether-Token` and an owner-provisioned directory (`AETHER_WIND_MODEL_DIR`) with the four native XGBoost JSON quantile models and a manifest. Run `pip install 'xgboost>=2.1,<4'` and `python train_wind_model.py` to train/export the fixed conditional residual model using the original training window. No pickle is loaded. The endpoint checks the supplied hourly target, nominal 24-hour reference offset, six wind-speed inputs (north/east/central, 100m then 10m, m/s), national onshore point forecast (MWh/hour), and model file hashes. Example request:

```json
{"target_utc":"2025-05-01T12:00:00Z","reference_utc":"2025-04-30T12:00:00Z","winds_ms":[8,5,7,4,6,3],"operator_mwh":12000}
```

This is an experimental conditional inference API, not an operational forecast service. Client-supplied reference times do not prove forecast availability; the model has no asset-level validation. It is disabled without a provisioned model and does not place trades. The public Streamlit application does not serve this endpoint.

`rebap_audit.py` downloads the official October–December 2025 monthly CSV files from [50Hertz](https://www.50hertz.com/Vertragspartner/Bilanzkreiskunden) and records hashes, structure and sample rows for schema verification. Actual price alignment, DST treatment and historical settlement calculations are not yet implemented. The three monthly CSV downloads were verified in run 49555062489 (8,836 price rows). The original export failed because scikit-learn was absent; the workflow now includes it and checks authenticated API inference with the exported model. Results of the corrected run remain pending.

### German quarter-hour settlement (development)

`german_settlement.py` aligns the official 50Hertz reBAP end-of-quarter timestamps with UTC quarter starts using Europe/Berlin, including October's repeated hour and the source's 24:00 convention. It verifies the exact ordered local labels, monthly counts, signed prices, and reconciles SMARD 15-minute observed onshore energy with hourly observations. Day-ahead data uses the DE-LU quarter-hour series. An hourly commitment is divided equally across four quarters; no within-hour forecast is claimed. The fixed conditional XGBoost P20 is compared with the original point forecast and validation-residual P20 without selecting bids using realized prices.

The modeled 0.1% national share is hypothetical. The quarter has already been inspected, so this is a development backtest, not independent validation. The result excludes incomplete UTC days and fees, intraday trades, PPA obligations and market impact. Historical daily cash-flow P05 and lower-tail mean are descriptive, not forward VaR/ES. Perfect generation is a reference, not necessarily a profit upper bound. The model and settlement workflow must pass before reporting any observed-price result.

Reproduce with the optional model dependencies: `python german_settlement.py`. The original public demo and commercial launch plan remain unchanged.

### Integrated forecast-to-finance stress API

`POST /energy-risk/forecast-stress` (authenticated, experimental) combines conditional XGBoost inference and the existing financial settlement engine for 1–24 consecutive hourly targets. It validates six wind inputs and a nominal 24-hour forecast offset per hour, plus four signed day-ahead and four signed imbalance prices (EUR/MWh). It loads each owner-provisioned model once per batch and verifies hashes before inference. Nonfinite raw predictions fail closed.

Example request (assumed inputs, not a live forecast):

```json
{"hours":[{"target_utc":"2025-05-01T12:00:00Z","reference_utc":"2025-04-30T12:00:00Z","winds_ms":[8,5,7,4,6,3],"operator_mwh":12000,"day_ahead_prices":[80,80,80,80],"imbalance_prices":[200,200,200,200]}],"national_share":0.001,"contract":"baseload","contract_mw":10,"ppa_price":80}
```

The response compares operator, P20 and P50 commitments under P10, P50 and P90 generation stress paths; it reports contract, day-ahead and imbalance cash-flow legs and shortfall/surplus energy. These paths apply marginal quantiles simultaneously, not a joint probabilistic simulation, so do not call them portfolio VaR, expected shortfall, expected revenue or guaranteed savings. Prices are supplied by the caller; no current forecasts, trading, operational approval or asset-specific model is provided. The API is local and disabled until a model package is provisioned. This endpoint does not replace the observed-price development backtest.

The October reBAP source uses explicit A/B repeated-hour labels; the parser now checks these against the UTC-derived fold. A synthetic source-format regression test rejects a wrong fold. The first historical-price job failed on this label, not on a financial model result. [Corrected settlement run](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49557227375) · [Export/API run](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49557092647). The model export and original single-hour authenticated endpoint succeeded (HTTP 200) in run 49557092647, with four hashed native JSON models trained on 5,040 historical hours; [recorded smoke evidence](data/wind_model_export_case.json). The input to the endpoint smoke was synthetic. That run's core suite initially failed on optional XGBoost import; the subsequent lazy-import fix passed 63 tests. The historical-price run succeeded, and the integrated stress endpoint test suite passed 68 tests in run 49557691622 (mocked inference in stress endpoint unit test).

### German observed-price result — no demonstrated hybrid advantage

[Successful settlement run](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49557227375) · [Recorded metrics](data/german_settlement_case.json).

The parser validated all 8,836 local-month reBAP records, including autumn A/B labels. 8,828 quarters matched; the complete-UTC-day filter retained 8,736 quarters (91 days). Simulated cash flow: published point forecast €2,652,480.14; conventional P20 €2,666,585.85; conditional XGBoost P20 €2,660,104.59; perfect generation reference €2,688,102.10. The hybrid underperformed conventional calibration by €6,481.26, despite improving pinball loss in the earlier experiment. Do not market hypothetical penalty savings as observed-price economic superiority. The exposure is synthetic, not an actual asset; no fees, intraday trades or PPA obligations are included. This is a previously inspected quarter and operator issuance vintage remains unverified.

### Empirical temporal scenarios (development)

`temporal_risk.py` builds a library of complete calibration-day residual trajectories from May–June 2025. It compares conditional XGBoost with asymmetric standardized residual scaling, the same model with unscaled residual blocks, and conventional residual calibration. Whole-day blocks preserve within-day historical residual patterns; no independent-hour assumption is required. Daily energy CRPS, hourly CRPS, trajectory energy score, ramp CRPS, daily interval coverage and width are evaluated on October–December 2025. This period has already been inspected, so the evaluation is developmental, not independent validation. No calibrated joint distribution, financial VaR or expected shortfall is claimed. The temporal scenario experiment succeeded: [recorded result](data/temporal_risk_case.json). On 92 test days with 59 calibration-day blocks, conditional scaling improved daily energy CRPS from 17,200.96 to 15,522.72, hourly CRPS from 975.94 to 910.39 and trajectory energy score from 5,607.10 to 5,255.27 relative to conventional unscaled blocks. Daily energy coverage improved from 64.13% to 71.74%, below the nominal 80%; ramp CRPS deteriorated from 363.09 to 370.32. These are developmental results.

### Risk-aware walk-forward financial policy (development)

`financial_policy.py` compares conventional and conditional XGBoost commitment policies using the same 28 prior complete UTC days, a conservative 48-hour availability embargo and paired historical quarter-hour generation errors and price trajectories. The fixed objective weights mean simulated cash flow 75% and the empirical lower-tail mean (worst 10%) 25%. Five pre-specified candidate nominations (operator, P10, P20, P50, P90) are compared; no current-day realized price enters selection. Historical settlement then evaluates the chosen policy against fixed P20 and operator commitments on a common sample. The previously inspected quarter is developmental, and actual archive vintage is unverified. Price paths are historical scenarios, not live price forecasts; the objective is not validated prospective Expected Shortfall. Results pending.

### New Q1 2026 financial-policy holdout (pre-specified)

`confirmatory_policy.py` extends the same frozen model, five nomination candidates, 28-day history and 75/25 objective to January–March 2026. Q4 2025 data provides history, not evaluation observations. A more conservative price-availability rule allows historic days only 45 days after their final local delivery month's end, before the nominal prior-day decision time. The earlier 48-hour proxy is insufficient to establish publication of final monthly reBAP. This stricter rule is an explicit protocol change, not a verified point-in-time archive; actual revisions and operator forecast vintage remain unknown. Official Q1 CSV links were identified on the [50Hertz balancing-group customer page](https://www.50hertz.com/Vertragspartner/Bilanzkreiskunden); the CI job must verify file contents, DST, coverage and results. No parameters are selected on Q1 outcomes, and no new-period results are claimed until the run completes.

### Adaptive policy development result (Q4 2025)

[Verified run](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49559534022) · [Recorded metrics](data/financial_policy_case.json).

On 61 common complete days, the adaptive XGBoost policy improved its own fixed P20 simulation by €4,698.38, but fell €3,138.57 below the adaptive conventional comparator. The conventional adaptive policy produced €1,910,194.93 versus €1,907,056.36 for adaptive XGBoost. Both adaptive policies selected P10 on most days (57 and 58 of 61 respectively). Historical lower-tail cash flow was €9,087.47 for the original point forecast, €8,827.15 for conventional adaptive, and €8,990.73 for hybrid adaptive; neither adaptive policy exceeded the original forecast on that metric. These results are simulated cash flows, not actual earnings or a validated business advantage. The earlier 48-hour price-availability assumption is unverified.

The first Q1 2026 holdout run stopped at the March spring clock change: the source uses 02:00 as the end label of the interval spanning the jump to 03:00. The parser now accepts that alternate endpoint only at the actual offset transition, retaining UTC sequencing and exact month counts. A regression test rejects a nonexistent 02:15 label. No Q1 financial result exists yet.

## Explore the workspace

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
streamlit run app.py
```

Python 3.10+. The reference case, curated evidence retrieval and portfolio scenarios work without external services. Live historical investigation requires internet access. For optional local generative AI, install Ollama, run a model (e.g. `ollama pull llama3.2`), and specify its name in the workspace. No paid model API is required.

## Architecture

```mermaid
flowchart TD
 U[Streamlit workspace] --> P[LangGraph bounded research workflow]
 A[FastAPI local REST API] --> P
 P --> E[BM25 + optional BGE dense retrieval]
 P --> M[SMARD and weather tools]
 P --> S[Portfolio scenario calculator]
 E --> D[Source-linked draft]
 M --> D
 S --> D
 L[Optional local LLM] --> P
 L --> E
 D --> H[Human review + SQLite report fingerprint]
 H --> X[Approved research export]
```

## What is implemented

- **Evidence retrieval:** BM25 over a small curated, source-linked corpus, with article/section locators, short original excerpts and separately labeled summaries. Optional LLM selects evidence IDs and tool order and drafts a cited research synthesis. Invalid citation IDs are rejected; semantic support is not automatically proven. Default lexical BM25; optional hybrid retrieval uses local BAAI/bge-small-en-v1.5 embeddings (FastEmbed/ONNX) and reciprocal rank fusion. Exact cosine ranking is sufficient for the small corpus; no external vector database is necessary. The score threshold is an uncalibrated heuristic.
- **Investigation:** a bounded LangGraph StateGraph executes the permitted evidence, portfolio and market nodes in the planned order; model-generated tool orders are validated. Historical SMARD hourly prices, generation, demand and forecast comparisons; Open-Meteo contextual historical wind. Explicit opt-in for network calls; missing tools are recorded, never substituted with invented observations. Existing price-event detector remains available through the CLI.
- **Synthetic portfolio:** three fictional wind/solar assets with editable duration, baseline/stress prices and generation multipliers. Numerical results are calculated in Python, not by a model.
- **Governance:** local SQLite report storage, SHA-256 fingerprints, tool traces, explicit review decisions and export gate. Reviewer identity is self-reported in the UI; this is not production-grade identity management or tamper-proof logging. EU AI Act/DORA references are informational; classification and current legal applicability require review.
- **Evaluation:** twelve manually authored development questions (eight target-source questions and four unrelated questions), with target-ID hit, citation precision proxy and abstention metrics. No independent benchmark or real LLM accuracy claims.
- **Integration:** REST endpoints with token authentication for local API use, Docker configuration, automated tests and GitHub Actions.

## Source-grounded historical case

The German regulator reports a peak of **EUR 936.28/MWh** on 12 December 2024, 17:00–18:00 CET. It reports 66.8 GWh consumption and 1.4 GWh combined wind/solar output in that hour. These are independently published reference facts, **not Aether-generated observations**. See [case notes](docs/historical-case.md) and [SMARD](https://www.smard.de/page/en/topic-article/213922/215704/evaluation-of-last-year).

## Data and regulatory evidence

See [curated corpus](data/evidence.json) for provenance, exact locators and short excerpts. The AI Act entries refer to the original 2024 publication, not an assertion of the current consolidated text. The ECB source concerns supervised banks; DORA and AI Act obligations depend on entity and system scope.

- [EUR-Lex — AI Act](https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng)
- [EUR-Lex — DORA](https://eur-lex.europa.eu/eli/reg/2022/2554/oj/eng)
- [ECB — climate risk supervisory expectations](https://www.ecb.europa.eu/press/key/date/2023/html/ecb.sp230327~595cc102da.en.html)
- [SMARD](https://www.smard.de/en), [Open-Meteo historical API](https://open-meteo.com/en/docs/historical-weather-api)

SMARD chart endpoints are unofficial and may change. Forecast vintage is not verified; retrospective comparisons are not trading backtests. Weather points are contextual, not fleet-weighted. Respect third-party data terms. No private institutional data are included.

## Optional full-text legal ingestion

Run `python ingest.py` to download the original AI Act and DORA XHTML from the official Publications Office CELLAR content API, extract article-linked text passages and record source-document SHA-256 and retrieval time. Enable the local full-text index in the UI/API. The index is not bundled; live ingestion passed in run [49473691630](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49473691630), extracting 1,218 AI Act passages and 766 DORA passages from the original publications; an unexpected HTML format fails rather than silently substituting data. Review EU reuse terms and current consolidated legislation before institutional use. The ECB and BaFin entries are curated short excerpts with dated locators, including ECB expectations 4, 7, 10 and 11 and BaFin's 2025 supervisory account. These are not a complete or current consolidated regulatory corpus.

## Hybrid retrieval and local generative AI

```bash
pip install -r requirements-semantic.txt
ollama pull qwen2.5:3b
python evaluate_hybrid.py
python advanced_smoke.py
```

Enable hybrid retrieval and specify the Ollama model in the workspace. FastEmbed downloads model weights on first use, then embeds locally. The hybrid evaluation compares lexical and hybrid retrieval on twelve developer-authored paraphrase/out-of-domain questions; this is not an independent accuracy benchmark. The real-model smoke test requires an actual Ollama response, a valid tool order and a citation-linked generated draft; a failed or fallback response cannot pass the smoke test.

## Browser demonstration

Real Chromium screenshots are available as the `browser-screenshots` artifact in [successful Docker/browser job, run 49474502380](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49474502380#artifacts) (GitHub login may be required; artifacts expire). The screenshots are generated from the running container, not design mockups.

## Public demonstration — hosted on Streamlit Community Cloud

`streamlit run demo.py` launches a restricted, session-scoped investment research terminal. It opens with a historical market reference case and a synthetic 85 MW renewable portfolio, provides editable price and output assumptions, asset-level comparisons, price/wind sensitivity, live deterministic LangGraph tool traces, source-linked evidence, and a session-only human review gate with Markdown/JSON export. The default uses predefined questions, no live market APIs or model calls, no database and no credentials. Optional owner-enabled remote synthesis is described below. It also displays an explicitly labeled model response recorded from successful CI. [Open the hosted demonstration](https://aether-investment-intelligence.streamlit.app/). To reproduce locally, use `demo.py`. The full workspace `app.py` is for local use only. The public demo deliberately does not accept private information or expose an unauthenticated research API. Approval in the demo is anonymous and session-scoped; it is not institutional authorization.

## Optional controlled live cloud synthesis

The public terminal is free of external inference by default. To enable the optional Groq integration, configure the following server-side secrets in Streamlit Community Cloud App settings > Secrets (never commit real secrets):

```toml
AETHER_GROQ_KEY = "YOUR_PRIVATE_API_KEY"
AETHER_GROQ_MODEL = "YOUR_SUPPORTED_MODEL_ID"
AETHER_LIVE_CODE = "YOUR_RANDOM_ACCESS_CODE_AT_LEAST_12_CHARACTERS"
```

Select a currently supported Groq chat model that supports JSON Object Mode. See [Groq structured outputs](https://console.groq.com/docs/structured-outputs) and [Streamlit secrets documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management). The AI validation tab allows an authorized visitor to request one synthesis of the current predefined question and retrieved public excerpts. It never sends credentials in the prompt, does not accept free-form research input, rejects invalid citation IDs, and retains a pending human review gate. An in-process limit of ten requests per hour and a 400-token completion cap help control usage; these are not durable security or billing controls. Configure provider-side quotas, monitor usage, and revoke credentials if needed. Provider charges may apply. The remote provider contract is tested with mocked responses; actual hosted inference requires owner configuration and a live test. Local Qwen inference was independently tested in CI.

## Research export

After a reviewer records an explicit approval, the local workspace offers both the machine-readable JSON audit report and a human-readable Markdown investment brief, including citations, portfolio scenario totals, investigation trace and limitations. The brief verifies the report fingerprint and approval record before rendering. Approval is for research export only, not a financial or legal decision.

## API

Set a strong local token as the environment variable `AETHER_TOKEN`. Start:
```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/docs. Supply the `X-Aether-Token` header for report creation, reads, reviews and exports. `GET /health` is public. Use `POST /reports` with a question; optional scenario inputs and live dates. `POST /reports/{id}/review` accepts an explicit decision, reviewer and rationale; `GET /reports/{id}/export` requires approval. This is a single-user local prototype; do not expose it publicly without identity, authorization, network controls, limits and security review.

## Docker and evaluation

```bash
docker build -t aether .
docker run --rm -p 127.0.0.1:8501:8501 aether
python evaluate.py
```

Docker's default command runs Streamlit; local Ollama needs a separate network configuration and is not included. Container data are ephemeral unless a volume is mounted and `AETHER_DB` points to it.

## Verification status & limitations

- [Run 49473691630](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49473691630): 19 tests, historical SMARD investigation and real CELLAR legal ingestion passed.
- [Run 49474320058](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49474320058): 23 tests passed, including LangGraph routing, simulated embedding scores, REST integration and Streamlit AppTest.
- [Run 49474502380](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49474502380): all 23 tests, live market and legal ingestion, Docker build, running container and Chromium screenshot capture succeeded. Real BGE embedding retrieval and the Qwen 1.5B planner/evidence-selection calls ran, but cited synthesis failed the strict smoke check. The JSON Schema-constrained Qwen 3B integration was subsequently validated in run 49526360496. See [Actions](https://github.com/miriandrago/aether-investment-intelligence/actions) for exact outcomes and artifacts.
- [Run 49526360496](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49526360496): **all five jobs passed**, including real-model synthesis and out-of-domain abstention, real embeddings, live sources, Docker and screenshots. Both lexical and hybrid retrieval hit all eight targets and abstained on all four unrelated prompts in the small developer-authored challenge set. These results do not establish an improvement over BM25 or generalizable accuracy. See [recorded model example](data/verified_case.json).
- [Run 49526585527](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49526585527): 25 offline/integration tests passed after the curated corpus and approved Markdown brief were added.
- [Run 49526810453](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49526810453): all five jobs passed, including 25 automated tests, real-model synthesis, live sources and browser/container validation.
- The restricted public demo is hosted on Streamlit Community Cloud. No measured commercial performance is claimed.

The default corpus is deliberately small; keyword matches can be irrelevant. Citation matching proves provenance, not semantic correctness. No PDF ingestion, external vector database, independent benchmark, calibrated asset forecasting, causal inference, individual investment recommendation or enterprise compliance. Gross spot revenue excludes hedges, costs, taxes, contracts and balancing. Human approval permits research export only.

## Energy-risk research and MVP consolidation

The current energy-risk extension includes native XGBoost inference, quarter-hour German settlement, temporal scenarios and an authenticated forecast-to-finance stress endpoint. See [MVP consolidation and evidence gates](docs/mvp-consolidation.md) for verified benchmarks, reproducible integration, limitations and outstanding release criteria.

**Q1 2026 temporal evaluation:** [recorded results](data/q1_policy_case.json) · [successful run](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49562268585). Hybrid adaptive cash flow was €2,893,039.44 versus €2,896,782.34 for conventional adaptive over 89 days. Worst-decile mean was higher for hybrid, but P10 was selected every day. No consistent economic advantage or adaptive benefit has been established. The post-holdout [fixed-policy diagnostic](data/q1_policy_diagnostic.json) confirmed hybrid adaptive exactly equals fixed P10. The [real-model integrated API smoke](data/integrated_stress_case.json) passed with 24 hours and nine combinations. The public demo now reprices those recorded quantities offline, using caller-adjustable constant price and contract assumptions. Public hosting verification remains pending. 80 tests passed in the frozen Q1 run.

## Technical walkthrough

See [interview and implementation notes](docs/technical-walkthrough.md).

MIT license for software; source materials retain their respective rights and terms.
