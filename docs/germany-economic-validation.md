# Germany market validation: evidence and economic test design

## First customer hypothesis

German direct marketers (Direktvermarkter) and balancing group managers (Bilanzkreisverantwortliche) with wind portfolios, rather than general investors. Aether's current evidence concerns unit-level expected energy deficit, not market-wide price forecasting, profitable bidding, or validated portfolio risk. Interview hypothesis: teams may value independently calibrated shortfall magnitude and an audit trail for contractual exposure. No willingness to pay established.

## Data and market structure

- Bundesnetzagentur | SMARD.de, [data use](https://www.smard.de/en/datennutzung), market download CC BY 4.0 with attribution. [Official forecast data](https://www.smard.de/page/en/wiki-article/6080/206318) are TSO estimates aggregated at German level; actual data can also be estimated. Quarter-hour energy MWh. The chart-data transport and filter IDs 4067/123 (onshore actual/forecast) and 1225/3791 (offshore actual/forecast) are documented by an [unofficial community client](https://github.com/bundesAPI/smard-api/blob/main/python-client/docs/DefaultApi.md). No API service guarantee; validate permitted access and attribution separately.
- [Netztransparenz imbalance price](https://www.netztransparenz.de/en/Balancing-Capacity/Imbalance-price/Uniform-imbalance-price-reBAP): reBAP is the uniform German cross-control-area imbalance settlement price for balancing group managers. Not the day-ahead price; sign, interval, exact vintage and contractual pass-through matter. Data access and specific reuse rights not yet established.
- [Statkraft explanation of direct marketing costs](https://www.statkraft.de/presse/2023/warum-steigen-direktvermarktungskosten/): balancing costs and forecast deviations are a real customer problem; not evidence that Aether improves their operations.

## Preregistered feasibility

Run four fixed normal weeks in 2025 (Jan 13, Apr 14, Jul 14, Oct 13) onshore/offshore forecast/actual, 672 quarter-hours per series per week. Compare exact time keys, missing values, forecast MAE, signed errors and positive deficits. No multiplication by four: observations are interval MWh. No new model training or UK model transfer, no vintage claim.

## Economic test design: decision-first, not MSE-to-euros

Define x = customer's committed energy, Y = metered energy, D = max(x-Y,0). For a customer's specific nonnegative shortfall fee k known before decision, exposure is k*D; expected exposure k*E[D]. The error in expected exposure is k times the expected-deficit error, NOT money saved. Use fixed hypothetical k and evaluate both candidate and reference only for the same commitment, asset, horizon and price assumption. No claim of PPA or reBAP settlement.

For an actual procurement decision, ask customer for feasible action r (MWh of reserve or permitted pre-delivery adjustment), executable price c, shortfall penalty p, surplus/unused reserve treatment and actual settlement rules. In the simplified no-salvage scenario, L(r,D)=c*r+p*max(D-r,0), 0<c<p. The optimal action is a quantile of D at 1-c/p; expected deficit alone is insufficient. Compare quantile-based candidate against existing customer policy and empirical conditional quantiles, using same information cutoffs, transaction costs and paired dates. Evaluate realized loss, tail outcomes, and stability; freeze policy before test. If the real contract has signed energy deviations, netting, negative prices, or intraday trading, this simplified loss is not valid. For actual balancing cost, use position after eligible trades, relevant prices and signed settlement, not aggregate generation minus day-ahead forecast.

Economic gate: genuine customer position/price/action data or explicitly hypothetical replay, predeclared comparisons, no hindsight in prices/features, no cherry-picked cases, net benefits after incremental costs. Revenue, price and commercial value remain unverified. Do not multiply a 9–11% MSE reduction by customer imbalance costs. No sale, data acquisition spend or market launch authorized.

## Next dependencies

National data cannot validate installation-level transportability. Seek appropriately licensed asset or portfolio forecast/observation data with publication history and contracts. Verify competition and customer workflow before deciding a product or pricing. Real private prospective pilot remains necessary in parallel.
