"""Readable research brief. Export only from a verified, approved stored report."""
from copilot import digest

def plain(value):
    # Prevent model/user text from introducing active Markdown/HTML links.
    return str(value).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace("[","\\[").replace("]","\\]").replace("!","\\!").replace("\n"," ")

def approved_brief(saved):
    r=saved["report"]
    review=saved.get("review")
    if not review or review["decision"]!="approved_for_research" or digest(r)!=saved["report_hash"] or review["report_hash"]!=saved["report_hash"]:
        raise ValueError("Verified human approval required for brief export")
    lines=["# Aether | Investment research brief","",
           "Research support only. Not investment advice, legal advice, or a compliance certification.","",
           "**Question:** "+plain(r["question"]),"**Report ID:** "+r["id"],"**Created (UTC):** "+r["created_utc"],
           "**Execution:** "+plain(r.get("orchestration","unknown"))+" / "+plain(r["planner"])+" / "+plain(r["generation"]),
           "","## Evidence-backed findings","",plain(r["answer"])]
    for c in r["claims"]:
        lines.extend(["", "- **"+plain(c["citation"])+"** — "+plain(c["text"]),
                      "  - Source excerpt: "+plain(c["quote"]),
                      "  - "+plain(c["locator"]), "  - Source URL: "+plain(c["url"])])
    if r.get("llm_draft"):
        lines.extend(["","## Model-generated draft (human semantic review required)",""])
        for st in r["llm_draft"]:
            lines.append("- "+plain(st["text"])+" — Evidence IDs: "+", ".join(plain(x) for x in st["citations"]))
    p=r.get("portfolio")
    if p:
        lines.extend(["","## Synthetic portfolio stress scenario","",
                      "| Asset | Baseline MWh | Stress MWh | Baseline EUR | Stress EUR | Difference EUR |",
                      "|---|---:|---:|---:|---:|---:|"])
        for a in p["assets"]:
            lines.append(f"| {plain(a['name'])} | {a['baseline_mwh']:,.2f} | {a['stress_mwh']:,.2f} | {a['baseline_eur']:,.2f} | {a['stress_eur']:,.2f} | {a['delta_eur']:,.2f} |")
        lines.extend(["",f"**Total gross revenue:** EUR {p['baseline_eur']:,.2f} → EUR {p['stress_eur']:,.2f}; difference EUR {p['delta_eur']:,.2f}.",
                      "",plain(p["limitation"])])
    m=r.get("market")
    if m:
        lines.extend(["","## Historical market investigation","",
                      "- Status: "+plain(m.get("status")),"- Event UTC: "+plain(m.get("event_utc")),
                      "- Conclusion: "+plain(m.get("conclusion","No event or no supported conclusion."))])
        for key,assessment in m.get("hypotheses",{}).items():
            lines.append("- "+plain(key)+": "+plain(assessment))
        lines.append("See companion JSON for source URLs, numeric evidence and full tool trace.")
    lines.extend(["","## Review and limitations","",
                  "- Reviewer (self-reported): "+plain(review["reviewer"]),
                  "- Decision: approved for research only",
                  "- Rationale: "+plain(review["note"]),
                  "- Review UTC: "+review["time"],
                  "- SHA-256: "+saved["report_hash"]])
    lines.extend("- "+plain(x) for x in r["limitations"])
    lines.extend(["","## Execution trace",""])
    lines.extend("- "+plain(t["tool"])+": "+plain(t["status"]) for t in r["trace"])
    return "\n".join(lines)+"\n"
