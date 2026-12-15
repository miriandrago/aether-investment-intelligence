# Aether Investment Intelligence
### Climate, Energy & Regulatory Risk Copilot

Evidence-first investment research: investigate historical energy-market events, retrieve traceable regulatory evidence, explore synthetic renewable-asset revenue scenarios, and record human review before research export.

**Independent research prototype.** Not affiliated with Allianz or another financial institution. No trading, investment advice, legal advice, or compliance certification.

## Explore the workspace

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
streamlit run app.py
```

Python 3.10+. The reference case, curated evidence retrieval and portfolio scenarios work without external services. Live historical investigation requires internet access. For optional local generative AI, install Ollama, run a model (e.g. `ollama pull llama3.2`), and specify its name in the workspace. No paid model API is required.

## Architecture

```mermaid
flowchart TD
 U[Streamlit workspace] --> P[Bounded research planner]
 A[FastAPI local REST API] --> P
 P --> E[BM25 evidence retrieval]
 P --> M[SMARD and weather tools]
 P --> S[Portfolio scenario calculator]
 E --> D[Source-linked draft]
 M --> D
 S --> D
 L[Optional local LLM] --> P
 L --> E
 D --> H[Human review + SQLite report fingerprint]
 H --> X[Approved research export]
```

## What is implemented

- **Evidence retrieval:** BM25 over a small curated, source-linked corpus, with article/section locators, short original excerpts and separately labeled summaries. Optional LLM selects evidence IDs and tool order and drafts a cited research synthesis. Invalid citation IDs are rejected; semantic support is not automatically proven. The default is constrained lexical RAG, not embedding-based semantic retrieval.
- **Investigation:** historical SMARD hourly prices, generation, demand and forecast comparisons; Open-Meteo contextual historical wind. Explicit opt-in for network calls; missing tools are recorded, never substituted with invented observations. Existing price-event detector remains available through the CLI.
- **Synthetic portfolio:** three fictional wind/solar assets with editable duration, baseline/stress prices and generation multipliers. Numerical results are calculated in Python, not by a model.
- **Governance:** local SQLite report storage, SHA-256 fingerprints, tool traces, explicit review decisions and export gate. Reviewer identity is self-reported in the UI; this is not production-grade identity management or tamper-proof logging. EU AI Act/DORA references are informational; classification and current legal applicability require review.
- **Evaluation:** twelve manually authored development questions (eight target-source questions and four unrelated questions), with target-ID hit, citation precision proxy and abstention metrics. No independent benchmark or real LLM accuracy claims.
- **Integration:** REST endpoints with token authentication for local API use, Docker configuration, automated tests and GitHub Actions.

## Source-grounded historical case

The German regulator reports a peak of **EUR 936.28/MWh** on 12 December 2024, 17:00–18:00 CET. It reports 66.8 GWh consumption and 1.4 GWh combined wind/solar output in that hour. These are independently published reference facts, **not Aether-generated observations**. See [case notes](docs/historical-case.md) and [SMARD](https://www.smard.de/page/en/topic-article/213922/215704/evaluation-of-last-year).

## Data and regulatory evidence

See [curated corpus](data/evidence.json) for provenance, exact locators and short excerpts. The AI Act entries refer to the original 2024 publication, not an assertion of the current consolidated text. The ECB source concerns supervised banks; DORA and AI Act obligations depend on entity and system scope.

- [EUR-Lex — AI Act](https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng)
- [EUR-Lex — DORA](https://eur-lex.europa.eu/eli/reg/2022/2554/oj/eng)
- [ECB — climate risk supervisory expectations](https://www.ecb.europa.eu/press/key/date/2023/html/ecb.sp230327~595cc102da.en.html)
- [SMARD](https://www.smard.de/en), [Open-Meteo historical API](https://open-meteo.com/en/docs/historical-weather-api)

SMARD chart endpoints are unofficial and may change. Forecast vintage is not verified; retrospective comparisons are not trading backtests. Weather points are contextual, not fleet-weighted. Respect third-party data terms. No private institutional data are included.

## Optional full-text legal ingestion

Run `python ingest.py` to download the original AI Act and DORA XHTML from the official Publications Office CELLAR content API, extract article-linked text passages and record source-document SHA-256 and retrieval time. Enable the local full-text index in the UI/API. The index is not bundled and ingestion is not validated against live endpoints yet; an unexpected HTML format fails rather than silently substituting data. Review EU reuse terms and current consolidated legislation before institutional use. The ECB and BaFin entries remain curated short excerpts.

## API

Set a strong local token as the environment variable `AETHER_TOKEN`. Start:
```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/docs. Supply the `X-Aether-Token` header for report creation, reads, reviews and exports. `GET /health` is public. Use `POST /reports` with a question; optional scenario inputs and live dates. `POST /reports/{id}/review` accepts an explicit decision, reviewer and rationale; `GET /reports/{id}/export` requires approval. This is a single-user local prototype; do not expose it publicly without identity, authorization, network controls, limits and security review.

## Docker and evaluation

```bash
docker build -t aether .
docker run --rm -p 127.0.0.1:8501:8501 aether
python evaluate.py
```

Docker's default command runs Streamlit; local Ollama needs a separate network configuration and is not included. Container data are ephemeral unless a volume is mounted and `AETHER_DB` points to it.

## Verification status & limitations

Check [GitHub Actions](https://github.com/miriandrago/aether-investment-intelligence/actions) for actual CI outcomes. The previous core passed five local tests on synthetic fixtures. Version 2 adds unit tests and a development evaluation; do not treat the workflow configuration as proof of a passing run. The 19-test suite passed in run 49473151564, including Streamlit AppTest and REST integration; the historical SMARD investigation smoke job also passed. The legal ingestion job failed on the EUR-Lex HTML endpoint; the CELLAR replacement must pass a fresh live test. A real local LLM, Docker execution and visual browser screenshots require separate validation. No hosted demo or measured commercial performance is claimed.

The default corpus is deliberately small; keyword matches can be irrelevant. Citation matching proves provenance, not semantic correctness. No PDF ingestion, vector database, LangGraph integration, independent benchmark, calibrated asset forecasting, causal inference, individual investment recommendation or enterprise compliance. Gross spot revenue excludes hedges, costs, taxes, contracts and balancing. Human approval permits research export only.

## Technical walkthrough

See [interview and implementation notes](docs/technical-walkthrough.md).

MIT license for software; source materials retain their respective rights and terms.
