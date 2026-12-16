# Aether private prospective pilot — operator runbook

Status: experimental; not a production risk service. This runner is designed for a trusted, persistent POSIX host with private storage, a synchronized clock and outbound HTTPS. No remote hosting or recurring task has been activated. Do not use public GitHub Actions as the evidence store.

## What is fixed before registration

- 20 units selected solely from the 2025 training/calibration sample: present on every eligible historical date, ranked by median reported capacity, stable ID tie-break.
- 30 calendar delivery days, excluding UK clock-transition days; two half-hour slots per day (periods 13 and 37). 1,200 unit-slots, 18,000 method/level prediction pairs. Thirty dates are an engineering pilot scope, not a powered efficacy trial; shared weather and serial correlation reduce effective sample size.
- NESO fourteen-day forecast product only; first complete cohort snapshot captured and inferred between 10:00 and 12:00 UK local time on D−1. No provider issue timestamp is inferred. This product is not established as equivalent to the historic day-ahead product.
- SF settlement run only, first complete cohort snapshot obtained between 28 and 60 days after each delivery interval. Explicit publication time required; source-specific naive UTC end normalization is experimental and must match independent slot keys.
- Five commitments and three methods. Primary normalized deficit MSE, secondary Brier, equal date weights. Any missing planned unit-slot prevents a complete score. The primary descriptive screen requires positive equal-date gain and a strictly positive leave-one-date-out minimum against both references at all five levels; no statistical significance or commercial authorization follows from a pass. No post-hoc substitutions, no replacing forecasts or outcomes.
- An authenticated model and plan, private record directory, and local clock. HMAC authenticates against possession of the private key, not the source, and does not encrypt data or establish independent timestamps.

## Prepare a host

Review the current dataset-specific licence and API terms in [uk-data-rights.md](uk-data-rights.md). Confirm actual permitted capture frequency and data retention before running. Use an encrypted disk or equivalent protected directory, backup policy, time synchronization, restricted OS account, and private secret manager. The host must stay available throughout capture and the outcome window. No credentials or artifacts go in this repository. The runner uses atomic exclusive hard-link publication and is intended for a local filesystem supporting it.

Clone the trusted repository at an explicitly reviewed commit. Create an isolated Python 3.12 environment and install NumPy, pandas, SciPy and scikit-learn. Freeze exact dependency versions in the host environment and do not change them during the pilot. The artifact checks versions and source fingerprints on restore.

```sh
python -m venv .venv
. .venv/bin/activate
pip install 'numpy>=1.26,<3' 'pandas>=2.2,<3' 'scikit-learn>=1.5,<2'
python -m unittest test_local_receipt_pilot test_receipt_pilot_panel test_private_lead_artifact test_lead_independent_risk -v
```

Generate a random 32-byte key using a trusted secret manager; inject its hex value as AETHER_PILOT_KEY without printing it, committing it, putting it in shell history, or including it in logs. Securely back it up. Set PILOT_ROOT to a new directory outside the checkout with an existing private parent. Choose a future start date sufficiently far away to complete historical retrieval and registration before the first decision window. Example command (replace the date):

```sh
python local_receipt_pilot.py init --root "$PILOT_ROOT" --start YYYY-MM-DD --confirm-private-rights
```

This reacquires the archived historical sample and refuses changed input, fits the model on the designated train/calibration split, writes a private model and seals a fixed plan. Failed initialization can leave a partial directory; inspect it privately and use a new directory rather than overwrite evidence.

## Operate

Use the host scheduler, configured in Europe/London, after verifying allowed access frequency. Run capture once around 10:15 local on decision days, and retry only if no full snapshot exists, with sufficient time before noon. Run observe once daily during the observation window, starting at day 28; the fixed-cohort preflight found complete SF records at ages 35–45 calendar days but none at 50–59. The earlier start is a precaution, not a verified availability SLA. The commands do nothing outside applicable windows and do not replace a saved slot. Do not run concurrent ticks; the runner uses an exclusive lock. Inspect failures and stale locks manually. A source outage can permanently make the strict panel incomplete; do not fill missing slots retroactively.

```sh
python local_receipt_pilot.py capture --root "$PILOT_ROOT"
python local_receipt_pilot.py observe --root "$PILOT_ROOT"
python local_receipt_pilot.py health --root "$PILOT_ROOT"
python local_receipt_pilot.py report --root "$PILOT_ROOT"
```

The read-only health command reports aggregate slot counts (pending, open, closing, missed, invalid, saved), without interim scoring. A blocked status requires operator review; missed slots must not be replaced. Saved means authenticated records with matching cohort and slot, not full semantic validation. The report returns aggregate completeness and, only on a complete panel, equal-date scores. Local timestamps and signed records do not guarantee independent time evidence; a third-party timestamp or independently managed audit log is required before claiming stronger auditability. Capture and settlement APIs are not guaranteed services. Data and predictions must remain private until source-specific distribution rights are established.

## Release gates

1. Host, key management, access terms, private storage and scheduler independently checked.
2. Registered model, immutable plan and complete genuine prospective evidence (not the transient CI smoke).
3. Evaluate the predeclared primary screen and paired day-level sensitivity diagnostics; quantify independent uncertainty, investigate shift, missingness and SF/RF label differences.
4. Independent customer/operational and economic validation, review model limitations, security and legal obligations.

No part of this runbook authorizes commercial deployment, financial claims, or a paid service. A full evaluation cannot complete until the future observation window closes or all predeclared outcomes have been captured.
