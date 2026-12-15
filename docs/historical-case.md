# Historical reference case | 12 December 2024

## Published facts (not Aether output)

Bundesnetzagentur's SMARD annual review reports the highest wholesale electricity price of 2024 at **EUR 936.28/MWh**, from 17:00 to 18:00 CET on 12 December 2024 (16:00–17:00 UTC). German electricity consumption was 66.8 GWh and combined wind and solar generation was 1.4 GWh during that hour.

The regulator's subsequent investigation also considers the role of generation availability and cross-border electricity trading. Low renewable generation alone cannot establish the full causal explanation.

Sources:
- [SMARD annual review](https://www.smard.de/page/en/topic-article/213922/215704/evaluation-of-last-year)
- [SMARD investigation summary](https://www.smard.de/en/study-of-electricity-price-peaks-completed-218346)

## Proposed reproducibility check

Run the agent over 9–16 December 2024 (UTC, exclusive end date). Record the detected event, the price, evidence coverage and missing tools. Compare these with the published reference without silently adjusting thresholds or selecting an event after observing the result.

The public API and optional local LLM have not been exercised in the development environment. The source facts above are independently published observations, not a successful end-to-end agent evaluation. A match on one historical episode would be a smoke test, not evidence of generalization.

## Illustrative finance calculation

For an assumed 10 MW reference asset operating at 30% capacity during one hour, energy would be 3 MWh; at the reported spot price, hypothetical gross spot revenue would be EUR 2,808.84. This is a counterfactual calculation and does not describe any actual asset, realized profit or return.
