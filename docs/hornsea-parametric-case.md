# Hornsea One | Parametric wind cover

**Can a low-wind trigger protect a renewable asset against generation shortfalls?**

A worked historical example using observed Hornsea One generation and archived DWD wind forecasts. The insurance terms and monetary loss proxy are illustrative, not an actual policy or actual insured losses.

## Risk at a glance

| Quantity | Historical estimate | Retrospective evaluation |
|---|---:|---:|
| Generation threshold | 480 MW | 480 MW |
| Probability of generation below threshold | 33.99% | 49.57% observed frequency |
| Expected generation deficit | 51.47 MWh | 75.10 MWh observed mean |
| Probability of wind-index trigger | 18.24% | 25.88% observed frequency |
| Matched half-hour intervals | 3,504 | 4,224 (88 days) |

Deficit is averaged across **all** intervals, including those without shortfall. Historical estimates are empirical averages from the earlier sample, not conditional predictions or prospective results.

## Payout versus approximate loss

- **Trigger:** prior-day forecast mean wind speed at 100 m strictly below 6 m/s.
- **Payment:** £1,000 per triggered half-hour.
- **Loss proxy:** £50/MWh × max(480 MW − observed generation, 0) × 0.5 hours.

![Grouped horizontal bars comparing hypothetical mean payout and shortfall cost proxy](hornsea-payout-vs-proxy.svg)

The £50/MWh coefficient is assumed, not an observed market price. All monetary quantities are simulated. The test averages are £258.76 in payment and £3,755.16 in shortfall cost proxy per half-hour. This illustrates a large mismatch under the chosen terms; it does not establish an appropriate premium or payout.

## Basis-risk illustration

| Evaluation outcome | Half-hour intervals |
|---|---:|
| Payment and shortfall | 1,059 |
| Payment without shortfall | 34 |
| Shortfall without payment | 1,035 |
| Neither | 2,096 |

**49.43% of intervals with a generation shortfall received no simulated payment.** Conversely, 3.11% of triggered payments occurred without a shortfall. The comparison measures mismatch to the defined generation-loss proxy, not actual financial or insured loss. Thresholds and payments were not optimized.

## Source and reproducibility

Earlier sample: matched archive before 9 January 2024. Evaluation: 20 February–19 May 2024, 88 complete matched UTC days. Source: Jethro Browell, *Hybrid Energy Forecasting and Trading Competition Data*, [Zenodo 13950764](https://zenodo.org/records/13950764). Forecast reference time is archived; actual delivery latency is not independently verified. Intervals are serially dependent and the evaluation period was previously inspected.

[Aggregate results](../data/hornsea_parametric_case.json) · [Source code](../research/hornsea_parametric.py) · [Verified execution](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49718740855) · [Data rights](data-provenance.md)

Research illustration only. No real policy, loss claims, premium estimate, prospective validation or commercial rights clearance. The financial proxy excludes actual prices, contract revenue, costs, curtailment and other loss drivers.
