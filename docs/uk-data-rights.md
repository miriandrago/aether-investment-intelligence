# Aether UK source rights and attribution register

Reviewed 2026-12-15 (Brazil). Preliminary source review, not legal clearance.

| Source | Resource / use | Licence evidence | Outstanding checks |
|---|---|---|---|
| NESO historical day-ahead BMU | 81413643-508e-4358-8414-c87e7c4bcc43; historical model development | [Dataset](https://www.neso.energy/data-portal/day-ahead-wind-forecast), NESO Open Data Licence | Confirm resource-specific rights and metadata snapshot |
| NESO live day-ahead BMU | 90e581e9-2d7f-4eaa-8fe0-6e323ee0f5f7 | Same dataset licence | Confirm publication schedule, resource-level coverage and permitted capture rate |
| NESO 14-day BMU | 342aae25-d3a6-436c-b168-db8b247ccb83 | [Dataset](https://www.neso.energy/data-portal/14-days-ahead-wind-forecasts), NESO Open Data Licence | Confirm horizon/model equivalence; missing issue timestamps |
| Elexon BMRS B1610 | Historical settlement volumes and potential outcome labels | [BMRS Open Data licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/), [endpoint catalogue](https://bmrs.elexon.co.uk/api-documentation/endpoint) | Confirm specific data coverage, third-party exceptions, actual settlement vintages and current API policy |
| Elexon settlement summary | Indicative price scenarios, not invoices | Same BMRS general licence | Confirm endpoint-specific rights and terms before customer distribution |

## Required notices

NESO attribution: Supported by National Energy SO Open Data

Licence: https://www.neso.energy/data-portal/neso-open-licence

Elexon attribution template: Contains BMRS data © Elexon Limited copyright and database right [year].

Licence: https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/

Use actual applicable data copyright year(s), not an assumed current year. Retain attribution in derived customer outputs and sublicences as required. Link the licence where possible. No implied endorsement. No misleading representation. Both general licences allow commercial exploitation royalty-free for covered information, subject to their conditions and exclusions. Personal data, third-party rights not authorised for licensing, and other protected IP are excluded. NESO reserves throttling rights.

## Access and release constraints

Elexon developer portal https://developer.data.elexon.co.uk/ identifies both data licence and API terms as governing API access. Legacy API policy at https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-use-bmrs-api/ describes account/key and usage limits; verify applicability to current Insights API before recurring collection rather than infer permission from unauthenticated access. Do not distribute credentials, bypass limits, or repeatedly poll unchanged data.

No legal clearance, customer data rights, verified metering equivalence, live model portability or production authorisation is established by this register. Review current terms and resource-specific exceptions before release. Research reports and derived outputs should include attribution, and any existing notices must be retained. Keep raw data and training-derived artifacts private until distribution rights are confirmed.
