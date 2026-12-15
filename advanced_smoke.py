"""Run real local LLM and embedding smoke checks; write provenance and results."""
import json
import os
from pathlib import Path
from copilot import run, retrieve, ask_model
from semantic import dense_scores, MODEL

def main():
    model=os.environ.get("AETHER_SMOKE_MODEL","qwen2.5:1.5b")
    probe=ask_model(model,'Return JSON with a single key "status" and value "ok".')
    assert probe.get("status")=="ok",probe
    q="What role does human oversight play in high-risk AI?"
    r=run(q,model=model,retrieval_mode="hybrid")
    print("LLM planner:",r["planner"],"generation:",r["generation"],"draft:",r.get("llm_draft_status"))
    assert r["orchestration"]=="langgraph"
    assert any(e.get("retrieval")=="hybrid_rrf" for e in r["evidence"]),r["trace"]
    assert r["planner"]=="llm_ordered",r["planner"]
    assert r["generation"]=="llm_evidence_selection",r["generation"]
    assert r.get("llm_draft"),"No model-generated cited draft"
    assert all(set(s["citations"])<={c["citation"] for c in r["claims"]} for s in r["llm_draft"])
    Path("advanced-report.json").write_text(json.dumps({"model":model,"embedding_model":MODEL,"probe":probe,"report":r,"limitation":"Real-model single-question smoke test; not a semantic accuracy benchmark."},indent=2),encoding="utf-8")
if __name__=="__main__": main()
