# Aether — MVP consolidation and evidence gates

## Scope

Experimental wind-generation and financial-risk intelligence, initially for renewable-energy analysts. Not a trading engine, live forecast service, or proven revenue optimizer. Preserve the research demo; no commercial platform launch until the integrated demo and data-rights review are complete.

## Verified evidence

| Experiment | Evidence and decision |
|---|---|
| Model export | [5,040 training hours; single-hour authenticated inference HTTP 200](../data/wind_model_export_case.json). Four hashed XGBoost JSON models. |
| German Q4 probabilistic holdout | [Conditional model improved pinball loss, hypothetical penalty savings inconclusive](../data/confirmatory_weather_case.json). |
| German actual-price settlement | [91 days, 8,736 quarters](../data/german_settlement_case.json). Hybrid €6,481 below conventional P20. |
| German temporal scenarios | [92 test days](../data/temporal_risk_case.json). Daily CRPS improved 9.76%; daily coverage 71.74%, below 80%. Ramp CRPS deteriorated. |
| German adaptive development | [61 days](../data/financial_policy_case.json). Hybrid below conventional adaptive by €3,139. |
| Q1 2026 frozen temporal evaluation | [89 days](../data/q1_policy_case.json). Hybrid €3,743 below conventional adaptive, but worst-decile daily cash-flow mean €10,643.78 vs €10,276.16. P10 selected 89/89 days. No evidence of adaptive value or consistent economic superiority. |
| UK historical price research | [Stronger comparator](../data/heft_calibration_case.json). Hybrid simulated higher revenue but worse pinball loss than isotonic curve; expanded interval too wide. |

All cash flows are simulated, not earnings, net profits, or forward risk estimates. German national share is hypothetical. Forecast and price availability vintages are unverified; Q1 uses an assumed 45-day post-month-end lag. No asset-specific deployment.

## Reproducible local integration

Install requirements and optional scikit-learn/XGBoost. Run `python train_wind_model.py` to export the model and verify API calls. Set `AETHER_WIND_MODEL_DIR` to the resulting directory, set a private `AETHER_TOKEN`, then run `uvicorn api:app --host 127.0.0.1 --port 8000`. Visit local /docs. Do not expose the API to the Internet.

- POST /energy-risk/predict: one hourly conditional forecast.
- POST /energy-risk/forecast-stress: up to 24 consecutive hours, caller-supplied price assumptions, merchant or baseload contract, deterministic P10/P50/P90 stress paths and operator/P20/P50 commitments.
- POST /energy-risk/settlement: supplied quarter-hour observations and contract scenario.

Stress paths are marginal quantiles applied simultaneously, not joint scenarios or calibrated VaR/ES. No trading execution. The full 24-hour real-model smoke test passed (HTTP 200; nine stress/commitment combinations) using synthetic inputs: [evidence](../data/integrated_stress_case.json). The public stress lab reprices recorded quantities offline and is not live inference. The existing public Streamlit demo uses recorded evidence and bounded scenarios, not a live prediction service.

## Exit criteria

1. Full real-model integration passed; verify public demo renders with updated evidence.
2. Fixed-policy diagnostic completed: [results](../data/q1_policy_diagnostic.json). Hybrid adaptive is identical to fixed P10; conventional fixed P10 exceeds conventional adaptive by €117.85. Do not promote the adaptive selector as added value. Keep fixed policies as comparators and freeze adaptive research unless new customer requirements justify it.
3. Freeze scope: comparative risk analysis, not profit maximization. No claims of reliable downside improvement until replicated with asset data and verified forecast/price vintages.
4. Verify commercial rights for weather, market data and derived models before offering production access; establish clear privacy, bounded usage and security controls.
5. Obtain user feedback and prospective pilot evidence before investing in Enterprise, batteries, or curtailment. A technical preview with clear limitations can test demand; no claim of a commercial-grade system.

No new ML model family is required for the current scope. If customers require economic outperformance, the present evidence does not support that claim.

## Data rights review (preliminary, 15 December 2026)

- [SMARD data use](https://www.smard.de/en/datennutzung): market data under CC BY 4.0; credit Bundesnetzagentur | SMARD.de, identify modifications and retain license notice. Other site content may have separate terms.
- [Open-Meteo pricing](https://open-meteo.com/en/pricing) and [terms](https://open-meteo.com/en/terms): free hosted API is for non-commercial use; data are CC BY 4.0, distinct from hosted API access rights. Confirm whether existing model training/derived artifacts are suitable for commercial deployment and choose licensed access or an appropriate alternative before any commercial data collection. Public stress lab makes no weather requests.
- [50Hertz balancing group data](https://www.50hertz.com/Partners/Balancinggroupcustomers): commercial reuse and automated access permissions not established; obtain clarification or use a separately licensed source before production. No redistribution of raw reBAP files is included in the stress lab.
- Review HEFT Zenodo record and third-party terms before commercial asset-specific deployment. No purchase or subscription is required for the current offline research demo. This is a preliminary engineering review, not legal clearance.

## Market intelligence upgrade

The hourly optimizer [development result](../data/hourly_policy_case.json) did not outperform fixed P10. Conditional hourly optimization produced €2,891,401.33 vs €2,893,039.44 for hybrid fixed P10 and €2,896,900.19 for conventional fixed P10. Do not promote it as an economic improvement.

The new `market_risk.py` forecasts quarter-hour day-ahead prices and two signed reBAP-minus-day-ahead spreads with XGBoost and LightGBM quantile objectives, compared against seasonal and lag-adjusted seasonal empirical quantiles. Monthly expanding-origin refits use final settlement labels subject to the assumed 45-day month-end lag. Features use calendar and historical price/wind profiles ending no later than D-2; no target-day observed price or generation is a feature. Q1 is a development comparison, not independent validation. Raw marginal price quantiles cannot be added to obtain valid joint scenarios. No economic improvement is claimed until tested.

Official publication context: [Netztransparenz imbalance price](https://www.netztransparenz.de/en/Balancing-Capacity/Imbalance-price) states that quality-assured observations may be updated through the 20th working day of the following month. Its [IP estimator](https://www.netztransparenz.de/en/Balancing-Capacity/Imbalance-price/IP-estimator) is an operational estimate published within 30 minutes of delivery. Investigate archived estimator availability, licensing and revision history as a separate future feature source, never use same-delivery estimates for pre-delivery decisions.

The market benchmark generates an NPZ artifact containing out-of-fold timestamps, actuals and model predictions for subsequent dependence modeling; results are pending. Reusing these predictions for designing the joint model makes Q1 a development period. Reserve an untouched later period for financial confirmation.

### Joint generation-market scenario experiment

The [market benchmark](../data/market_risk_case.json) completed on 8,632 Q1 quarters. XGBoost day-ahead pinball loss 10.6969 vs lagged seasonal 10.9848 EUR/MWh; signed spread pinball 13.7021 vs seasonal 13.7603. Day-ahead P10–P90 coverage 67.31% (below 80%); spread coverage 79.96%. Both directional spread targets happened to have identical scores in this sample; do not generalize this equality to other periods.

The new `joint_risk.py` couples generation and price marginal quantiles using rank templates from eligible past complete days. The same historical day supplies hourly generation-error ranks, quarter-hour within-hour energy fractions, and price ranks. A deterministic price-day permutation preserves price marginals and intraday price paths while breaking cross-variable dependence. The conventional comparator uses statistical generation and price quantiles. All methods use identical fixed operator nominations, so cash-flow CRPS and interval coverage isolate distribution quality, not trading gains. Tails are flat outside P10/P90, so extreme risk remains unmodeled. The Q1 period is already inspected and historical availability remains assumed, not verified. This is developmental; no prospective VaR/ES or economic advantage claim. Results pending.

### Cash-flow tail and calibration research

The [joint benchmark](../data/joint_risk_case.json) completed on 89 days: hybrid coupled CRPS €7,776.24 versus conventional €8,368.67 (7.08% reduction); coverage 64.04% versus 76.40%. Coupling improvement versus the independent hybrid was 0.52% in CRPS. These are Q1 development results; the hybrid intervals are too narrow. The `joint_tail_risk.py` diagnostic compares fixed continuous exponential tail extension with bounded marginals, including interval score and separate lower/upper miss rates. [Run 49574670920](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49574670920) is pending completion.

The new `financial_calibration.py` pre-specifies a Q2 2026 temporal evaluation, using Q1 out-of-fold daily forecast errors and a rolling 20–60 eligible-score library under the assumed 45-day month-end final-price availability filter. The lower and upper cash-flow scales are calibrated separately using empirical 10th and 90th percentiles of normalized historical errors, with factors bounded between 0.25 and 4. Median preserved. Compare bounded and extended distributions with and without calibration, for both XGBoost and conventional models, with the same fixed operator nomination and Q2 days. This is an empirical recalibration of financial distributions, not calibrated physical paths, guaranteed conformal coverage, or operational VaR/ES. The Q2 results have not been inspected and must not be used to tune the reported pre-specified comparison. The official [50Hertz monthly CSV index](https://www.50hertz.com/Vertragspartner/Bilanzkreiskunden) lists April–June files; downloads and alignment must pass in CI. [Q2 run](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49575317005).

### Q2 results and joint decision upgrade

The [pre-specified Q2 evaluation](../data/q2_calibration_case.json) passed on 90 complete days. Hybrid extended-tail cash-flow CRPS €5,125.14 versus €6,950.71 for conventional extended tails (26.26% lower), interval coverage 81.11% versus 68.89%, interval score €39,873.53 versus €50,779.36. The asymmetric empirical calibration degraded hybrid CRPS and coverage and is not the default. The [Q1 tail diagnostic](../data/joint_tail_case.json) and Q2 comparison support testing the uncalibrated extended-tail model, not operational risk claims. Model selection after observing Q2 makes subsequent Q2 experiments development only.

`joint_decision.py` introduces a discrete hourly optimizer using paired physical/price scenarios and a 75% mean / 25% worst-decile incremental cash-flow objective against common conventional fixed P10. It compares ML and conventional scenario optimizers, fixed baselines and a scenario-based gate retaining the reference if modeled worst-decile incremental cash flow is negative. This is a heuristic gate, not a guarantee. Q2 is reused for development; an untouched later period and verified vintages remain mandatory for economic confirmation. No tuning on a future evaluation period or production deployment. Results pending.

### Q3 frozen evidence and contract-risk integration

The [frozen Q3 run](../data/q3_frozen_case.json) completed on 91 days. Extended-tail hybrid CRPS €5,949.52 versus €8,986.06 for conventional (33.79% lower); paired daily difference €3,036.54, circular 7-day block bootstrap interval [€1,146.87, €4,934.78]. Coverage 71.43%, below nominal 80%. The optimized and gated strategies both retained conventional P10 on every day, with zero incremental cash flow; no optimization advantage. [Q2 decision development](../data/joint_decision_case.json) also produced zero gated incremental cash flow. Do not present the optimizer as a commercial benefit.

The new authenticated local endpoint `POST /energy-risk/joint-contract-risk` accepts 20–120 paired 96-quarter-hour generation, day-ahead, surplus and shortfall price scenarios, fixed nomination, and up to eight fixed baseload contract alternatives. It separates physical contract shortfall, scheduled day-ahead purchases and residual balancing; reports empirical P10/P50/P90, lower-decile means and scenario frequencies. Inputs must be supplied by the caller; this is not yet an end-to-end live joint forecast API. No recommendation or prospective calibrated probability claim. `contract_exposure_benchmark.py` compares the hybrid and conventional joint scenario methods for hypothetical 0/10/20 MW contracts at €80/MWh, same fixed operator nomination, Q3 reused for development. Real-model evaluation and endpoint tests pending. Commercial value remains unvalidated. No user credentials or paid services required.

### End-to-end joint inference (research replay)

The contract-scenario API passed 113 unit/integration tests. The new `POST /energy-risk/joint-forecast-contract` takes 24 hourly archived forecast inputs, D-2 and D-7 quarter-hour price and generation profiles, nomination quantities, and contract alternatives. It loads an owner-provisioned native XGBoost bundle (four wind models, nine market models), verifies hashes and historical template availability, generates paired trajectories with extended tails, and computes the contract-risk distributions without network calls. `train_joint_model.py` provisions a research-only September 2026 model and performs authenticated replay of September 1, without realized September labels. It exports only a report to CI, not the model bundle for commercial redistribution. [Real-model integration job](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49585804825) pending. Set `AETHER_JOINT_MODEL_DIR` only after generating the local bundle; no deployed live forecast service. Common day-ahead vintage remains unverified, templates frozen at package origin, national proxy exposure only. License clearance and customer-specific validation remain necessary.

### Integrated API results and recent DA upgrade

[Joint model replay](../data/joint_export_case.json) passed HTTP 200, unauthorized 401 and tampered-package 422. Four wind plus nine price models, 25,440 market training quarters and 60 paired templates. The latest post-integration suite passed 117 tests. This is local historical replay using supplied archived forecasts and lagged observations; no live service or verified common market issue time.

[Q3 contract exposure benchmark](../data/contract_exposure_case.json) on 91 days: hybrid cash-flow CRPS €4,868.72 vs €5,738.49 at 10 MW, but €8,559.50 vs €7,903.57 at 20 MW. Hybrid scheduled purchase cost CRPS was worse at both nonzero volumes, and high-exposure cash-flow coverage was only 58.24%. No universal contractual advantage. The contract task reused Q3.

`market_recent.py` separates assumed DA label availability from final reBAP settlement availability. Compare rolling 90-day recent DA XGBoost direct and D-2 residual quantiles, and a seasonal residual baseline. Retain the original ML wind and spread forecasts and rank templates; replace only DA quantiles for a controlled ablation. `recent_da_benchmark.py` compares common Q3 days and hypothetical 0/10/20 MW exposures. No new independent holdout claim, no proof of actual DA vintage, no automatic default change pending results. The original price training used the conservative final reBAP lag for all targets; this new design is a hypothesis that more recent DA labels improve purchase-cost predictions.

### October and asset-level follow-up

[October pre-specified evaluation](../data/october_recent_da_case.json) completed on 30 days. Recent direct DA hybrid improved against original hybrid by €1,949.67 mean daily CRPS across equal-weight 0/10/20 MW cases (paired block bootstrap interval €656.98–€3,226.18), but the primary comparison against recent statistical baseline was inconclusive (€1,896.99, interval −€1,721.95 to €5,742.65). At 20 MW, recent direct remained worse than the recent conventional baseline; coverage 43.33%. Do not claim robust contractual superiority. [Q3 recent DA development](../data/recent_da_case.json) remains separate.

[Hornsea 1 asset-level experiment](../data/asset_scenario_case.json), 88 previously inspected test days, 3,504 training half-hours and 21 calibration days: residual ML unscaled daily energy CRPS 2,612.05 MWh vs empirical power curve 3,338.76 MWh (21.77% lower); coverage 60.23% vs 23.86%. Shortfall CRPS at 900 MW 2,700.77 vs 3,380.27 MWh; ramp and 300 MW shortfall metrics worse. Single UK offshore asset, no independent confirmation or German asset-level claim. Latest confirmed suite 126 tests.

`asset_adaptive.py` implements frozen power-curve and ML residual median models with fixed versus rolling empirical daily residual libraries. Both models use an assumed seven-day post-delivery observation embargo; up to 28 eligible prior days, minimum 12. Test daily energy and contract shortfall CRPS, interval coverage and penalized interval scores. Reused Hornsea 1 period, not independent. Four new unit tests and a historical benchmark configured. No live or commercial data redistribution.

### Asset data acquisition reliability

The adaptive asset job in run 49599339984 failed before model evaluation: Zenodo returned HTTP 504 while downloading `Energy_Data_20240119_20240519.csv`. The standard suite passed all 130 tests. No adaptive results were produced. `heft_audit.py` now retries transient HTTP/network errors up to four attempts with exponential delay; verifies the pinned MD5 before publishing an atomic file; removes partial files on failure and rejects wrong checksums or permanent HTTP errors. Three targeted tests cover recovery, corrupted payload and 404. The adaptive experiment is retriggered by commit 43188e9357e110f44c26e6d2e2c9d989221cb98f. No synthetic substitution or commercial redistribution.

### Adaptive asset result and weather-regime experiment

[Adaptive asset benchmark](../data/asset_adaptive_case.json) recovered successfully after the download failure; all 133 tests passed. On 88 previously inspected Hornsea 1 days, hybrid rolling daily energy CRPS 1,862.64 MWh vs hybrid fixed 2,995.16 (37.81% reduction); coverage 82.95% vs 47.73%. However, conventional rolling CRPS 1,868.28 MWh (only 0.30% improvement from ML), coverage 77.27%, lower interval score and better trajectory/ramp/300/600 MW shortfall CRPS than hybrid rolling. Adaptation, not ML alone, explains most of the improvement. Hybrid rolling 900 MW shortfall CRPS 1,678.75 vs conventional rolling 1,702.69. No independent or financial claim.

`asset_regime.py` adds weather-regime weighted whole-day residual trajectories. Feature scale estimated exclusively on training forecasts; descriptors comprise mean wind, temporal variability, ramps, spatial spread and circular direction. Eligible historical blocks use the same 7-day assumed embargo and rolling 28-day limit. Compare uniform and weather-weighted conventional and ML models plus fixed equal-weight pools; preserve 50% uniform floor. Weighted CRPS, energy score, interval score and effective scenario count implemented. Four new tests; benchmark on reused Hornsea period, no claim of improved performance until evaluated. Weighted midpoint quantile convention differs from earlier unweighted intervals.

### Weather-regime results and external multi-asset validation

[Hornsea regime benchmark](../data/asset_regime_case.json) passed; standard suite 137 tests. Equal-weight conventional/ML regime pool daily energy CRPS 1,799.98 MWh vs conventional uniform 1,868.28 (3.66% lower), and vs matched conventional regime 1,828.25 (1.55% lower). Pool coverage 84.09% using midpoint weighted quantiles; conventional regime 81.82%. Conventional regime still better in 300/600 MW shortfall CRPS. Reused 88-day sample, no independent or financial claim.

`gefcom_multiasset.py` pre-specifies an external research benchmark using GEFCom2014 wind competition data for ten anonymized Australian farms, per Hong et al. (2016), https://doi.org/10.1016/j.ijforecast.2016.02.001 and the IEA Wind TCP benchmark index https://iea-wind.org/task51/task51-information-portal/benchmarks/. Use labeled Task 15 historical data, require ten zones, common complete days, normalized power, chronological last 90 common days test, previous 60 calibration and at least 120 earlier days training. Frozen comparison of rolling conventional uniform, conventional regime, residual ML regime and equal-weight pool; seven-day assumed observation embargo, 28-day residual library. Compare across all ten farms, no selective reporting. Archive acquisition/schema not yet confirmed; no new performance result. Data source provides NWP covariates but exact issue-time and observation vintages unverified. No physical capacities or financial outcomes, not official competition ranking. Commercial rights review outstanding. Four new tests.

### External ten-farm benchmark: verified result (2026-12-15)

[Archived full result](../data/gefcom_multiasset_case.json), sourced from [successful benchmark job](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49603219858/job/152751939605). Ten zones, 513 training days, 60 calibration days, 90 common test days (2013-08-16 to 2013-11-30; nonconsecutive complete days). Daily-energy CRPS: conventional uniform 1.41976, conventional regime 1.40046, hybrid regime 1.16072 (17.12% lower than matched conventional; wins 9/10), equal-weight regime pool 1.21217 (13.44% lower; wins 10/10). Pool coverage 74.11% versus nominal **80%** (P10–P90); hybrid 69.89%, matched conventional 69.78%. These are normalized energy equivalent full-power hours, not MWh. No significance test, financial gain, commercial competitor comparison, verified forecast issue timestamps or redistribution rights established. Latest regression suite passed 142 tests. Preserve this result as frozen evidence; next calibration design must be assessed on a new untouched period/dataset, not described as independent if tuned on these 90 days. Do not select a deployment model by CRPS alone; require calibration and contract-specific cost evidence.

### Marginal interval calibration development (2026-12-15)

`gefcom_calibration.py` re-fits conventional and residual ML models exclusively on the first 273 of 663 common days, followed by 60 warm-up, 60 conformity calibration and 120 development days. The final 150 days are excluded. This is retrospective development on earlier data, not a new independent test. The rolling conformal-style correction uses the finite-sample order statistic of up to 60 nonnegative interval miss scores per asset/model/metric, with at least 28 available and an eight-calendar-day embargo. It expands P10–P90 bounds, clips to physical normalized support, and leaves scenario probabilities and CRPS unchanged; marginal intervals are not a calibrated joint distribution. No exchangeability or nominal coverage guarantee is claimed for dependent observations. Report raw and adjusted coverage, width and interval score for daily energy and three shortfall thresholds, with all ten zones retained. Five regression tests added. [Benchmark workflow](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49604051189) triggered; numerical results not yet verified. Do not adopt in the production API or make financial claims before assessing calibration/width tradeoffs and external validation.

Development calibration completed successfully ([report](../data/gefcom_calibration_case.json), 147 tests passed). On 120 earlier development days across ten farms, hybrid energy interval coverage 65.67% -> 79.08%, width 3.67994 -> 4.66030 (+26.64%), interval score 7.23403 -> 6.98724 (-3.41%). Pool coverage 70.25% -> 79.42%, score 7.35521 -> 7.28956. Matched conventional calibrated score 8.38284. Hybrid calibrated coverage varies from 71.67% to 83.33% by zone, with interval score improving in 8/10 zones; average coverage masks heterogeneity. Hybrid shortfall coverage at .25/.5/.75 thresholds becomes 80.00%/78.42%/78.83%. These are marginal intervals only, on retrospective development data; no independent or commercial performance claim.
