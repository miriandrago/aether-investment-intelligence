# Hornsea One | Parametric wind cover

**Can a low-wind trigger protect a renewable asset against generation shortfalls?**

A worked historical example using observed Hornsea One generation and archived DWD wind forecasts. The insurance terms and monetary loss proxy are illustrative, not an actual policy or actual insured losses.

## Risk at a glance

| Quantity | Earlier empirical reference | Retrospective observed outcome |
|---|---:|---:|
| Generation threshold | 480 MW | 480 MW |
| Frequency of generation below threshold | 33.99% | 49.57% |
| Mean generation deficit (all intervals) | 51.47 MWh | 75.10 MWh |
| Probability of wind-index trigger | 18.24% | 25.88% observed frequency |
| Matched half-hour intervals | 3,504 | 4,224 (88 days) |

Deficit is averaged across **all** intervals, including those without shortfall. The earlier empirical reference underestimates the evaluation frequency by 15.58 percentage points and mean deficit by 23.63 MWh (31.46% relative to the evaluation mean). These are constant historical averages, not outputs of a fitted conditional AI model or a prospective probability forecast. This is evidence of a failed transfer of the earlier empirical reference, not a calibration test of Aether's conditional SDK.

**Important operational overlap.** [Ofgem's 5 December 2024 decision, section 4.2](https://www.ofgem.gov.uk/sites/default/files/2024-12/Hornsea_One_EE0124_Final_Direction.pdf) records the central export cable failure from 19 January to 24 February 2024, overlapping the evaluation starting 20 February. [Ofgem's 10 December decision, sections 4.2–4.5 and Annex 2](https://www.ofgem.gov.uk/sites/default/files/2024-12/Hornsea_One_EE0124_%282%29_Final_Direction.pdf) separately documents deratings of circuits 1 and 3 from late January to June, including a full outage of circuit 1 from 9 May to 3 June. The evaluation falls within the envelope of documented restrictions; the severity and exact per-interval availability vary and are unknown. No verified healthy control is established. The previous assertion about negative-price shutdowns is withdrawn pending exact source confirmation. Negative prices in the archive do not establish shutdown causes. Generation deficit is not necessarily weather-caused loss.

## Payout versus approximate loss

- **Trigger:** prior-day forecast mean wind speed at 100 m strictly below 6 m/s.
- **Payment:** £1,000 per triggered half-hour.
- **Loss proxy:** £50/MWh × max(480 MW − observed generation, 0) × 0.5 hours.

![Grouped horizontal bars comparing hypothetical mean payout and shortfall cost proxy](hornsea-payout-vs-proxy.svg)

The £50/MWh coefficient is assumed, not an observed market price. All monetary quantities are simulated. The earlier mean deficit implies £2,573.68 per interval at the assumed price; the evaluation mean implies £3,755.16. The evaluation payout averages £258.76, about 6.89% of the aggregate proxy amount. This ratio is not the fraction of losses covered at matched intervals. The chosen fixed payment is small relative to exposure; no premium or optimal payout is inferred.

## Basis-risk illustration

| Evaluation outcome | Half-hour intervals |
|---|---:|
| Payment and shortfall | 1,059 |
| Payment without shortfall | 34 |
| Shortfall without payment | 1,035 |
| Neither | 2,096 |

**For this hypothetical 6 m/s contract, 49.43% of intervals with a generation shortfall received no simulated payment.** Conversely, 3.11% of triggered payments occurred without a shortfall. The comparison measures mismatch to the defined generation-loss proxy, not actual financial or insured loss. Thresholds and payments were not optimized.

## Trigger sensitivity and historical price valuation

A second reproducible experiment sweeps the six fixed thresholds 4, 5, 6, 7, 8 and 9 m/s without optimizing them. It reports the proportion of non-deficit intervals that trigger a payment and the proportion of deficit intervals that do not, with explicit denominators. Both historical day-ahead reference and single imbalance prices from the same matched archive are used to value missing MWh. The primary nonnegative proxy clips negative prices at zero; the signed valuation is reported separately. These valuations use historical market prices but are not actual revenue or insured loss. Prices are ex-post valuation inputs only.

The index is a **forecast** rather than observed wind because the matched HEFTcom inputs contain archived NWP forecasts, generation and prices; an independently verified observed wind series at the site and height is not established. A forecast-index trigger combines forecast error, non-weather causes and index mismatch. We do not claim to separate them or equate forecast wind to observed wind. An observed-wind comparison requires an independently documented, aligned observation series and a consistent observation height.

![Six wind-index thresholds and conditional mismatch rates](hornsea-trigger-sensitivity.svg)

| Trigger below (m/s) | P(payment given deficit) | P(deficit given payment) | P(payment given no deficit) | P(no payment given deficit) |
|---:|---:|---:|---:|---:|
| 4 | 29.27% | 99.51% | 0.14% | 70.73% |
| 5 | 39.73% | 98.11% | 0.75% | 60.27% |
| 6 | 50.57% | 96.89% | 1.60% | 49.43% |
| 7 | 62.94% | 95.51% | 2.91% | 37.06% |
| 8 | 73.97% | 92.26% | 6.10% | 26.03% |
| 9 | 82.38% | 87.25% | 11.83% | 17.62% |

Increasing the trigger threshold increases the share of deficits receiving payment, but also increases the rate of payments among non-deficit intervals. No threshold is selected as optimal. These are descriptive rates for a hypothetical contract, independent of the payment amount.

| Mean GBP per half-hour | Earlier sample | Evaluation |
|---|---:|---:|
| Day-ahead sales opportunity proxy (nonnegative) | 5,025.95 | 5,174.68 |
| Day-ahead signed valuation | 5,021.10 | 5,160.53 |
| Hypothetical pre-sold short-position imbalance exposure (nonnegative) | 5,191.75 | 5,103.35 |
| Imbalance signed valuation | 5,182.66 | 5,030.86 |

The day-ahead measure approximates foregone market sales on the assumed 480 MW commitment; the imbalance measure only has a settlement interpretation if the corresponding volume was sold ahead and remains short. Neither reconstructs actual trading, CfD adjustments, netting or losses. The [UK government confirmed an early CfD award to Hornsea Project One in April 2014](https://www.gov.uk/government/news/3-offshore-wind-farms-get-the-go-ahead-off-the-coast-of-yorkshire-supporting-up-to-2500-jobs). The [BEIS evaluation, Table 2, p. 22](https://assets.publishing.service.gov.uk/media/627e3b3ee90e0721aabad5ce/CfD_evaluation_phase_1_scoping_phase_-_Investment_trends.pdf) gives an original strike price of £140/MWh in 2012 prices for the three Hornsea Project 1 phases. [DESNZ financial statements](https://www.gov.uk/government/publications/desnz-annual-report-and-accounts-2023-to-2024/financial-statements) explain CfD indexation and adjustments. No verified phase-level indexed 2024 strike price, eligible volume or settlement terms have been applied. A separate order-of-magnitude valuation at the 2012 base price is not comparable to nominal 2024 cash flows. At 6 m/s the £258.76 mean payment is only about 5.00% of the positive day-ahead proxy in aggregate; that ratio is not matched compensation. At thresholds 4–9 m/s, aggregate payout divided by the day-ahead proxy ranges from 2.82% to 9.04%, and divided by the imbalance proxy from 2.86% to 9.17%. These ratios show that the assumed £1,000 payment is small relative to these proxies, not that any payout scale is optimal. Conditional precision P(deficit given payment) also depends on the 49.57% overall deficit prevalence; it cannot alone establish trigger quality.

[Verified aggregate results](../data/hornsea_trigger_sensitivity_case.json) · [Code](../research/hornsea_trigger_sensitivity.py) · [Successful CI](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49720495474).

## Operational strata and independent weather index

The [fixed interpretation protocol](hornsea-interpretation-protocol.md) records the calendar strata and wind bins before their new results are examined. The operational analysis is exploratory. Both the dedicated experiment and standard test suite passed. All 4,224 matched intervals are accounted for; boundary dates are listed separately, and the archive contains 9 complete matched days in the last 10-calendar-day window.

| UTC subperiod | Matched days | Intervals | Deficit frequency | Mean deficit (MWh) | Mean forecast wind (m/s) |
|---|---:|---:|---:|---:|---:|
| 20–23 Feb: central cable fault overlaps | 4 | 192 | 100.00% | 62.25 | 12.33 |
| 24 Feb: boundary | 1 | 48 | 100.00% | 205.51 | 4.99 |
| 25 Feb–8 May: ongoing deratings | 73 | 3,504 | 41.55% | 63.48 | 9.91 |
| 9 May: boundary | 1 | 48 | 81.25% | 160.34 | 4.68 |
| 10–19 May: circuit 1 repair outage | 9 | 432 | 83.10% | 151.15 | 6.22 |
| **All matched evaluation intervals** | **88** | **4,224** | **49.57%** | **75.10** | **9.53** |

The two transition dates together contain 96 intervals, with 90.63% deficit frequency and mean deficit 182.93 MWh (maximum possible 240 MWh at zero output). These are already verified aggregates. The 90-calendar-day test has two excluded days; the follow-up source-stage audit is not yet verified, so precise dates and causes are not asserted.

During 20–23 February, all 154 matched intervals with forecast wind at least 9 m/s were below the generation commitment; the same wind bin had deficits in 9.95% of 1,999 intervals during ongoing deratings, and 17.05% of 88 intervals during the May repair window. In the 6–9 m/s bin, the corresponding rates were 100% (34 intervals), 69.82% (709), and 100% (121). Since every interval on 20–23 February had output below 480 MW, its mean generation is exactly 480 − 2 × 62.248479 = 355.50 MW, alongside mean forecast wind 12.33 m/s. This is consistent with an operational constraint but is not proof of its cause. The central window's 41.55% deficit frequency exceeds the earlier 33.99% empirical reference; seasonality, partial restrictions and reference limitations may contribute. These are associations, not attributable losses. In particular, lower mean forecast wind in May and small early/late strata prevent isolating the transmission effect; none of the windows is a verified unaffected control. No significance or causal claim.

[Complete stratified results](../data/hornsea_operational_case.json) · [Operational analysis code](../research/hornsea_operational_strata.py) · [Successful dedicated CI](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49720992750). The [Copernicus ERA5 single-level time series](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries) supplies hourly 100 m wind vector components under CC BY 4.0; it is modelled reanalysis, not direct observation, with native atmospheric resolution around 31 km ([ECMWF documentation](https://confluence.ecmwf.int/pages/viewpage.action?pageId=212453489)). Future use must visibly acknowledge Copernicus Climate Change Service, identify and cite the product with DOI and include the applicable licence and modification notice (e.g. 'Contains modified Copernicus Climate Change Service information [year]'), following [ECMWF attribution guidance](https://confluence.ecmwf.int/spaces/CKB/pages/76414402/ERA5%2Bdata%2Bdocumentation). A separate aligned index is not yet acquired or validated. Do not claim an observed-vs-forecast comparison.

The follow-up [predefined analysis](hornsea-interpretation-protocol.md) audits missing dates, fits an earlier-only monotonic wind-to-generation reference, and repeats the six-threshold sweep by calendar stratum. New numerical conclusions will be added only after verified CI; the code is not yet evidence of a result.

## Source and reproducibility

Earlier sample: matched archive before 9 January 2024. Evaluation: 20 February–19 May 2024, 88 complete matched UTC days. Source: Jethro Browell, *Hybrid Energy Forecasting and Trading Competition Data*, [Zenodo 13950764](https://zenodo.org/records/13950764). Forecast reference time is archived; actual delivery latency is not independently verified. Intervals are serially dependent and the evaluation period was previously inspected.

[Aggregate results](../data/hornsea_parametric_case.json) · [Source code](../research/hornsea_parametric.py) · [Verified execution](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49718740855) · [Data rights](data-provenance.md)

Research illustration only. No real policy, loss claims, premium estimate, prospective validation or commercial rights clearance. The fixed-price illustration excludes actual prices; the extended proxies use historical price references but exclude actual contract revenue, costs, curtailment and other loss drivers.
