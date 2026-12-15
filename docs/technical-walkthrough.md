# Technical walkthrough — Aether 2.0

## What to explain in an interview

Aether is a research prototype for combining regulatory evidence, historical energy-market investigations and illustrative portfolio stress scenarios. Its objective is to produce traceable research material, not investment decisions.

### Retrieval and GenAI

The corpus contains curated passages and summaries with source URLs and article/section identifiers. The BM25 ranking uses term frequency, inverse document frequency and document-length normalization. It is lexical rather than embedding-based. The default path is extractive. A local Ollama model can select retrieved IDs, order permitted tools and produce a short cited synthesis; the application verifies citation identifiers and requires human semantic review. Optional EUR-Lex HTML ingestion extracts article-linked paragraphs into a local BM25 index. This design deliberately limits generation, but a valid citation does not by itself prove relevance or legal correctness.

### Agent and tools

The planner builds a bounded set of tools based on question terms and explicit network opt-in. The optional LLM can order these tools but cannot add arbitrary tools, execute shell commands or bypass review. Historical data retrieval uses the original Aether market module. The baseline detector compares same UTC hour observations from earlier days using the median and median absolute deviation. Directional checks are descriptive; causal attribution is not established.

### Portfolio math

For each hypothetical asset, energy = nameplate MW × assumed capacity factor × hours. Gross spot revenue = energy × price in EUR/MWh. In the stress scenario, a wind/solar generation multiplier modifies energy, and the stress price modifies revenue. The difference is a sensitivity calculation, not an observed loss or a forecast. Negative electricity prices are allowed.

### Human review and audit

Reports are stored in SQLite with a canonical JSON SHA-256 fingerprint. A review records a self-reported reviewer name, explicit decision, rationale, timestamp and report fingerprint. A pending or rejected report cannot be exported through the approved-report endpoint. A report with no source-supported claims cannot be approved. This is a demo workflow, not authenticated enterprise approval or an immutable audit ledger.

### Evaluation

Run python evaluate.py. The small development set tests target citation retrieval and abstention on unrelated questions. Target-ID precision is a narrow proxy: additional relevant passages may count as false positives. Questions were written against the corpus, so results are not independent or generalizable. To evaluate LLM behavior, run evaluate(model="your-local-model") in Python with a working local Ollama instance, compare against the extractive baseline, and build a separately annotated held-out set.

### How to discuss limitations

Be explicit about live API, LLM and deployment verification status. Do not present regulator-published reference facts as agent-generated results, synthetic asset assumptions as real investments, or human review as EU AI Act compliance. The project uses AI-assisted development; review the source, execute tests and be prepared to explain and modify it before representing technical proficiency.

### Suggested interview practice

1. Explain the difference between retrieval, generation and agent orchestration.
2. Change one capacity factor or stress multiplier and verify the financial result by hand.
3. Ask an unrelated question and inspect abstention.
4. Try an invalid review and explain why export is blocked.
5. Compare BM25 with embeddings; discuss what an independent benchmark would require.
6. Explain how enterprise deployment would add SSO, role-based permissions, secrets management, immutable logs, monitoring, and a legal applicability review.
