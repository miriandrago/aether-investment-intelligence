"""Real-model smoke test and auditable output for manual semantic review."""
import json
import os
import time
from pathlib import Path
from copilot import run, ask_model, object_schema
from semantic import MODEL

def main():
    model=os.environ.get("AETHER_SMOKE_MODEL","qwen2.5:3b")
    probe=ask_model(model,'Return JSON with key "status" and value "ok".',object_schema("status",{"type":"string","enum":["ok"]}))
    assert probe.get("status")=="ok",probe
    cases=[
        ("What role does human oversight play in high-risk AI?",True),
        ("What is the orbital period of Neptune?",False),
    ]
    rows=[]
    for q,expected in cases:
        t=time.monotonic()
        r=run(q,model=model,retrieval_mode="hybrid")
        allowed={c["citation"] for c in r["claims"]}
        valid=all(bool(x["citations"]) and set(x["citations"])<=allowed for x in r["llm_draft"])
        ok=(r["orchestration"]=="langgraph" and r["planner"]=="llm_ordered" and
            (bool(r["llm_draft"]) and valid and r["generation"]=="llm_evidence_selection" and any(e.get("retrieval")=="hybrid_rrf" for e in r["evidence"]) and "AI-14" in allowed
             if expected else r["answer_status"]=="insufficient_evidence" and not r["llm_draft"] and any(t["tool"]=="evidence" and t["status"]=="insufficient_evidence" for t in r["trace"])))
        rows.append({"question":q,"expected_supported":expected,"passed":ok,"seconds":round(time.monotonic()-t,3),"report":r})
        print(json.dumps({"question":q,"passed":ok,"planner":r["planner"],"generation":r["generation"],"draft_status":r.get("llm_draft_status"),"draft_error":r.get("llm_draft_error"),"draft":r["llm_draft"],"answer_status":r["answer_status"]},ensure_ascii=False))
    result={"model":model,"embedding_model":MODEL,"probe":probe,"cases":rows,"limitation":"Two developer-authored smoke cases; citation-ID validity and abstention, not independent semantic accuracy."}
    Path("advanced-report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    assert all(row["passed"] for row in rows),"Real-model checks failed; inspect saved report"
if __name__=="__main__": main()
