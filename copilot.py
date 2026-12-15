"""Aether 2: bounded evidence retrieval, scenario modelling and review workflow."""
import datetime as dt
import hashlib
import json
import math
import os
import re
import sqlite3
import uuid
from collections import Counter
from pathlib import Path

from aether import SMARD, investigate, timestamp, get_json
from orchestration import execute_graph

ROOT = Path(__file__).resolve().parent
DB = os.environ.get("AETHER_DB", str(ROOT / "aether.sqlite3"))
CORPUS = json.loads((ROOT / "data/evidence.json").read_text(encoding="utf-8"))
STOP = set("a an the of to in on is are does do what which how for and or with about from can should my our me please explain tell provide".split())
TOOLS = ("evidence", "portfolio", "market")
ASSETS = [
    {"name": "North Sea Wind (synthetic)", "type": "wind", "mw": 40, "capacity_factor": .42},
    {"name": "Onshore Wind (synthetic)", "type": "wind", "mw": 25, "capacity_factor": .30},
    {"name": "Bavarian Solar (synthetic)", "type": "solar", "mw": 20, "capacity_factor": .16},
]

def tokens(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]

def evidence_corpus(full_text=False):
    if not full_text:
        return CORPUS
    local=ROOT/"data/fulltext.local.json"
    if not local.exists():
        raise ValueError("Run python ingest.py to create the optional official full-text index")
    extra=json.loads(local.read_text(encoding="utf-8"))
    if not isinstance(extra,list) or not extra:
        raise ValueError("Full-text index is empty or invalid")
    return CORPUS+extra

def retrieve(question, k=3, full_text=False, retrieval_mode='lexical'):
    # Lexical BM25. No embedding claims.
    corpus=evidence_corpus(full_text)
    docs = [Counter(tokens(" ".join(x[t] for t in ("title","summary","tags","locator")))) for x in corpus]
    q = set(tokens(question))
    avg = sum(sum(d.values()) for d in docs)/len(docs)
    counts={w:sum(w in other for other in docs) for w in q}
    scores = []
    for d, item in zip(docs, corpus):
        score = 0.
        for w in q:
            n = counts[w]
            if not d[w]:
                continue
            idf = math.log(1+(len(docs)-n+.5)/(n+.5))
            score += idf*d[w]*2.2/(d[w]+1.2*(.25+.75*sum(d.values())/avg))
        scores.append((score,item))
    lexical=[{**item,"score":round(score,4),"retrieval":"bm25"} for score,item in sorted(scores,key=lambda x:(-x[0],x[1]["id"]))[:max(k*3,10)] if score >= 1.2]
    if retrieval_mode=="hybrid":
        from semantic import hybrid
        return hybrid(question,corpus,lexical,k)
    if retrieval_mode!="lexical":
        raise ValueError("Unknown retrieval mode")
    return lexical[:k]

def portfolio(hours=24, base_price=80., stress_price=120., wind_factor=.5, solar_factor=.8):
    vals=(hours,base_price,stress_price,wind_factor,solar_factor)
    if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in vals):
        raise ValueError("All scenario inputs must be finite numbers")
    if not 0<hours<=8760 or not 0<=wind_factor<=1 or not 0<=solar_factor<=1:
        raise ValueError("Hours must be in (0,8760]; generation multipliers must be 0–1")
    rows=[]
    for a in ASSETS:
        baseline=a["mw"]*a["capacity_factor"]*hours
        stressed=baseline*(wind_factor if a["type"]=="wind" else solar_factor)
        rows.append({**a,"baseline_mwh":round(baseline,4),"stress_mwh":round(stressed,4),
                     "baseline_eur":round(baseline*base_price,2),"stress_eur":round(stressed*stress_price,2),
                     "delta_eur":round(stressed*stress_price-baseline*base_price,2)})
    return {"status":"synthetic_scenario","inputs":dict(zip(("hours","base_price","stress_price","wind_factor","solar_factor"),vals)),
            "assets":rows,"baseline_eur":round(sum(r["baseline_eur"] for r in rows),2),
            "stress_eur":round(sum(r["stress_eur"] for r in rows),2),
            "delta_eur":round(sum(r["delta_eur"] for r in rows),2),
            "limitation":"Illustrative gross spot revenue, not profit, market valuation, expected return or observed asset output. Fixed assumptions; no hedges, costs, contracts or probabilities."}

def ask_model(model, prompt, schema=None):
    body=json.dumps({"model":model,"prompt":prompt,"stream":False,"format":schema or "json","options":{"temperature":0,"num_predict":768,"num_ctx":8192}}).encode()
    import urllib.request
    req=urllib.request.Request("http://127.0.0.1:11434/api/generate",data=body,headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=180) as response:
        result=json.load(response)
        if result.get("done_reason")=="length":
            raise ValueError("Model output was truncated")
        return json.loads(result["response"])

def structured_call(model_fn,model,prompt,schema):
    # Preserve injected two-argument fixtures; the real provider uses constrained decoding.
    if model_fn is ask_model:
        return ask_model(model,prompt+"\nJSON Schema: "+json.dumps(schema),schema)
    return model_fn(model,prompt)

def object_schema(key,value):
    return {"type":"object","properties":{key:value},"required":[key],"additionalProperties":False}

def plan(question, live, model=None, model_fn=ask_model):
    q=set(tokens(question))
    selected=["evidence"]
    if q & {"portfolio","revenue","stress","scenario","asset","investment","wind","solar","generation","price"}:
        selected.append("portfolio")
    if live:
        selected.append("market")
    mode="deterministic"
    if model:
        try:
            # Model can choose order, not bypass mandatory evidence or opt-in boundaries.
            result=structured_call(model_fn,model,"Return JSON {tools:[...]}. Order exactly these tools once: "+json.dumps(selected)+". Research question: "+question,object_schema("tools",{"type":"array","items":{"type":"string","enum":selected},"minItems":len(selected),"maxItems":len(selected)}))
            ordered=result["tools"]
            if isinstance(ordered,list) and len(ordered)==len(selected) and set(ordered)==set(selected):
                selected=ordered
                mode="llm_ordered"
            else:
                mode="llm_invalid_fallback"
        except Exception:
            mode="llm_unavailable_fallback"
    return selected,mode

def run(question, live=False, start="2024-12-09", end="2024-12-16", model=None, scenario=None, model_fn=ask_model, market_fn=None, full_text=False, retrieval_mode='lexical'):
    if not isinstance(question,str) or not question.strip() or len(question)>2000:
        raise ValueError("Research question must have 1–2000 characters")
    if retrieval_mode not in ("lexical","hybrid"):
        raise ValueError("Unknown retrieval mode")
    order,mode=plan(question,live,model,model_fn)
    report={"id":str(uuid.uuid4()),"created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
            "question":question,"planner":mode,"model_requested":model,"trace":[],"evidence":[],"claims":[],
            "portfolio":None,"market":None,"status":"pending_review","generation":"extractive","corpus_mode":"curated_plus_local" if full_text else "curated","llm_draft":[],"retrieval_mode":retrieval_mode,
            "limitations":["Curated, small historical evidence corpus; not comprehensive or current legal advice.",
                           "No automated recommendations, trades or external publication. Human review is a demo control.",
                           "Financial scenarios use synthetic assets and assumptions, not forecasts."]}
    def execute_tool(tool,report):
        try:
            if tool=="evidence":
                report["evidence"]=retrieve(question,full_text=full_text,retrieval_mode=retrieval_mode)
                status="ok" if report["evidence"] else "insufficient_evidence"
            elif tool=="portfolio":
                report["portfolio"]=portfolio(**(scenario or {}))
                status="synthetic_scenario"
            else:
                t0,t1=timestamp(start),timestamp(end)
                if not 0<t1-t0<=31*86400000 or t1>timestamp("2025-10-01"):
                    raise ValueError("Select 1–31 historical days ending by 2025-10-01")
                report["market"]=(market_fn(t0,t1) if market_fn else investigate(SMARD(t0-35*86400000,t1),t0,model=None))
                status=report["market"]["status"]
        except Exception as exc:
            status="unavailable"
            report["trace"].append({"tool":tool,"status":status,"error":str(exc)[:240]})
            return report
        report["trace"].append({"tool":tool,"status":status})
        return report
    report=execute_graph(order,report,execute_tool)
    evidence=report["evidence"]
    if evidence:
        # Optional GenAI selects and orders supported evidence only; generated free text is not trusted.
        selected=[e["id"] for e in evidence]
        if model:
            try:
                res=structured_call(model_fn,model,"Select evidence IDs relevant to the question. Return JSON {ids:[...]}; empty array if insufficient. No new text. Question: "+question+" Evidence: "+json.dumps(evidence),object_schema("ids",{"type":"array","items":{"type":"string","enum":selected},"maxItems":len(selected)}))
                ids=res["ids"]
                if not isinstance(ids,list) or len(ids)!=len(set(ids)) or not set(ids)<=set(selected):
                    raise ValueError("Invalid evidence IDs")
                selected=ids
                report["generation"]="llm_evidence_selection"
            except Exception:
                report["generation"]="llm_fallback_extractive"
        for eid in selected:
            e=next(x for x in evidence if x["id"]==eid)
            report["claims"].append({"text":e["summary"],"citation":eid,"quote":e["quote"],"url":e["url"],"locator":e["locator"]})
    if model and report["claims"]:
        try:
            ids={c["citation"] for c in report["claims"]}
            schema=object_schema("statements",{"type":"array","maxItems":3,"items":{"type":"object","properties":{"text":{"type":"string","minLength":1,"maxLength":500},"citations":{"type":"array","minItems":1,"maxItems":3,"items":{"type":"string","enum":sorted(ids)}}},"required":["text","citations"],"additionalProperties":False}})
            result=structured_call(model_fn,model,"Draft a short research synthesis using ONLY the supplied statements and excerpts, without investment or legal recommendations. Return 1 to 3 concise statements with exact evidence IDs when the source supports an answer. If unsupported, return empty statements. Question: "+question+" Evidence: "+json.dumps(report["claims"]),schema)
            statements=result["statements"]
            if not isinstance(statements,list) or len(statements)>5:
                raise ValueError("Invalid synthesis")
            for item in statements:
                if not isinstance(item["text"],str) or not 0<len(item["text"])<=800 or not isinstance(item["citations"],list) or not item["citations"] or not set(item["citations"])<=ids:
                    raise ValueError("Unsupported citation ID or invalid statement")
            report["llm_draft"]=statements
            report["llm_draft_status"]="citation_ids_checked_semantic_review_required"
        except Exception as exc:
            report["llm_draft_status"]="unavailable_or_invalid"
            report["llm_draft_error"]=type(exc).__name__+": "+str(exc)[:200]
    report["answer_status"]="evidence_found" if report["claims"] else "insufficient_evidence"
    report["answer"]=("Retrieved source-grounded statements; relevance and legal applicability require human review." if report["claims"] else "I don't know from the available evidence. No supported answer is available in this corpus.")
    report["governance"]={
        "intended_use":"Research support only; no individual credit or insurance decisions and no automated trades.",
        "classification":"not_assessed; legal review required",
        "source_trace":"available" if report["claims"] else "no_supported_claims",
        "human_review":"pending", "ai_literacy":"operator training required before institutional use",
        "compliance":"not_certified", "legal_basis":["AI-4","AI-13","AI-14","DORA-5"]}
    return report

def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)

def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()

class Store:
    def __init__(self,path=DB):
        self.path=str(path)
        with self.connect() as c:
            c.execute("CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, payload TEXT NOT NULL, hash TEXT NOT NULL)")
            c.execute("CREATE TABLE IF NOT EXISTS reviews (id TEXT PRIMARY KEY, decision TEXT NOT NULL, reviewer TEXT NOT NULL, note TEXT NOT NULL, time TEXT NOT NULL, report_hash TEXT NOT NULL)")
    def connect(self):
        return sqlite3.connect(self.path,timeout=10)
    def save(self,report):
        h=digest(report)
        with self.connect() as c:
            c.execute("INSERT INTO reports VALUES (?,?,?)",(report["id"],canonical(report),h))
        return h
    def read(self,id):
        with self.connect() as c:
            r=c.execute("SELECT payload,hash FROM reports WHERE id=?",(id,)).fetchone()
            review=c.execute("SELECT decision,reviewer,note,time,report_hash FROM reviews WHERE id=?",(id,)).fetchone()
        if not r:
            raise KeyError(id)
        payload=json.loads(r[0])
        if digest(payload)!=r[1]:
            raise ValueError("Report integrity check failed")
        if review and review[4]!=r[1]:
            raise ValueError("Review hash mismatch")
        return {"report":payload,"report_hash":r[1],"review":dict(zip(("decision","reviewer","note","time","report_hash"),review)) if review else None}
    def review(self,id,decision,reviewer,note):
        if decision not in ("approved_for_research","rejected") or not reviewer.strip() or not note.strip():
            raise ValueError("Explicit decision, reviewer and note required")
        if len(reviewer)>120 or len(note)>2000:
            raise ValueError("Review input too long")
        current=self.read(id)
        if current["review"]:
            raise ValueError("Already reviewed; create a new report for changes")
        if decision=="approved_for_research" and current["report"]["answer_status"]!="evidence_found":
            raise ValueError("Insufficient-evidence report cannot be approved")
        with self.connect() as c:
            c.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?)",(id,decision,reviewer.strip(),note.strip(),dt.datetime.now(dt.timezone.utc).isoformat(),current["report_hash"]))
        return self.read(id)
    def export(self,id):
        result=self.read(id)
        if not result["review"] or result["review"]["decision"]!="approved_for_research":
            raise ValueError("Human approval required for research export")
        return result
