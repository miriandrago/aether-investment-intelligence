# Hornsea One: a parametric wind cover worked example

**Question:** how often would a low-wind index trigger a fixed payment, and how often would that payment fail to correspond to a generation-shortfall proxy?

Source: Jethro Browell, *Hybrid Energy Forecasting and Trading Competition Data*, [Zenodo 13950764](https://zenodo.org/records/13950764). Pinned file checksums in `heft_audit.py`; archive wind forecast and measured Hornsea One output aligned to half-hour targets by `heft_wind.py`. The selected weather index is the spatial mean 100-m wind speed from the prior-day 00 UTC ICON-EU run, not observed wind. The worked cover is hypothetical.

| Contract term | Illustrative value |
|---|---|
| Trigger | Forecast index strictly below 6 m/s |
| Fixed payment | GBP 1,000 per triggered half-hour |
| Loss proxy | Actual generation below 480 MW |
| Proxy cost | GBP 50 per MWh of positive deficit |
| Historical estimation | Matched data before 9 Jan 2024 |
| Evaluation | 20 Feb–19 May 2024, complete matched UTC days |

For a half-hour, deficit = max(480 - actual MW, 0) × 0.5 MWh. The historical mean of the trigger indicator estimates its unconditional frequency, while mean deficit estimates expected energy exposure. A hypothetical expected payment is frequency × GBP 1,000. This is **not a premium**, and the frequency is not a validated forecast. The four trigger/loss combinations quantify the mismatch to the stated proxy, including conditional payout-without-proxy-loss and proxy-loss-without-payout rates. The expected magnitude and probability of a deficit are separate from the probability of the weather-index trigger.

Run from the root:

```bash
pip install numpy pandas xarray netCDF4
PYTHONPATH=.:research:tests python research/hornsea_parametric.py
```

Results: the real-data execution has been submitted; no verified numerical result yet. Raw files are downloaded to a temporary directory, checksummed and removed. Only aggregate results are exported.

Limitations: actual insured losses, actual premium, contract conditions and independent verification of archive publication timing are unavailable. The loss proxy is energy output, not financial loss; thresholds and money amounts are assumed. The previously inspected archive is not an independent prospective validation. Source-specific rights need review before commercial reuse. This is a research illustration, not an insurance pricing or claims product.
