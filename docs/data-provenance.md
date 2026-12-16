# Data provenance and reuse review

The repository contains derived JSON reports and some time-series excerpts; it does not contain the full downloaded source archives in the current tree. The code licence does not grant rights to third-party data. This inventory is a preliminary review, not legal clearance or a full file-by-file rights audit.

| Report family / source | Attribution and rights status |
|---|---|
| UK `uk_*.json`, `risk_release_screen_case.json` | Supported by National Energy SO Open Data ([licence](https://www.neso.energy/data-portal/neso-open-licence)); contains BMRS data © Elexon Limited copyright and database right 2025/2026 ([licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/)). General open-data terms verified previously; resource-specific exceptions, retention and automated access remain open. See [UK register](uk-data-rights.md). |
| German SMARD wind/settlement and market reports | Bundesnetzagentur \| SMARD.de, [CC BY 4.0](https://www.smard.de/en/datennutzung). Derived calculations and selected time-series examples were modified by Aether. Other German price/forecast inputs must be checked separately. |
| Hornsea/HEFTcom reports | Jethro Browell, *Hybrid Energy Forecasting and Trading Competition Data*, [Zenodo](https://zenodo.org/records/13950764). Dataset-specific licence and underlying DWD/market provider terms not fully verified; no commercial reuse clearance. |
| GEFCom / asset benchmark reports | [GEFCom2014 wind competition](https://ieee-pes-data-sharing.org/datasets/detail/0e87366e-2e91-4024-b658-43f6b22faa69). Aggregate metrics and selected examples; exact source redistribution and commercial rights unresolved. Do not assume an open-access download grants commercial rights. |
| Regulatory evidence | `data/evidence.json`: links, short quotations and summaries of public regulatory materials. Consult original sources and source-specific reuse rules. |
| Synthetic assumptions and mixed-source cases | Aether-created scenarios plus derived metrics from the above sources; verify provenance of each field and source before redistribution. |

**Release gate:** review all JSON fields, including sample timestamps/values, source notices and historical Git blobs. Confirm specific permissions for each third-party source; segregate or remove restricted material only after review (removing a current file does not remove Git history). Do not sell or republish source data merely because the research code is public. No permission to commercially redistribute all data has been established.
