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

**Important regime change:** the [HEFTcom24 competition report](https://eprints.gla.ac.uk/372236/2/372236.pdf), sections 2.2 and 3, documents an export cable fault on 19 January 2024, after the earlier sample and before evaluation, restricting Hornsea One output. It also reports shutdowns associated with negative electricity prices during evaluation. The two periods differ operationally as well as seasonally. We cannot attribute the discrepancy to weather, the cable fault or pricing individually without independent availability and curtailment data. Generation shortfall is not necessarily weather-caused loss.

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

[Extended experiment code](../research/hornsea_trigger_sensitivity.py). Execution submitted; numerical results not yet verified.

## Source and reproducibility

Earlier sample: matched archive before 9 January 2024. Evaluation: 20 February–19 May 2024, 88 complete matched UTC days. Source: Jethro Browell, *Hybrid Energy Forecasting and Trading Competition Data*, [Zenodo 13950764](https://zenodo.org/records/13950764). Forecast reference time is archived; actual delivery latency is not independently verified. Intervals are serially dependent and the evaluation period was previously inspected.

[Aggregate results](../data/hornsea_parametric_case.json) · [Source code](../research/hornsea_parametric.py) · [Verified execution](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49718740855) · [Data rights](data-provenance.md)

Research illustration only. No real policy, loss claims, premium estimate, prospective validation or commercial rights clearance. The financial proxy excludes actual prices, contract revenue, costs, curtailment and other loss drivers.
