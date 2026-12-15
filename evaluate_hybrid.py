"""Compare lexical and hybrid retrieval on a small paraphrase challenge set.

This is developer-authored, not independent. A hit is a target-ID proxy, not
proof of answer entailment; out-of-domain abstention is measured separately.
"""
import json
from copilot import retrieve

CASES=[
("Who should be able to intervene when a high-risk artificial intelligence system is operating?",{"AI-14"}),
("What information helps operators understand the output of a high-risk system?",{"AI-13"}),
("What skills and understanding should people operating artificial intelligence possess?",{"AI-4"}),
("Who is accountable for oversight of digital operational resilience in financial firms?",{"DORA-5"}),
("What framework protects the technology and information assets of a financial entity?",{"DORA-6"}),
("How should supervised banks incorporate environmental risks in their strategy?",{"ECB-2023"}),
("Where should serious technology incidents in German financial institutions be reported?",{"BAFIN-2025"}),
("What happened to wholesale electricity in Germany in December 2024?",{"SMARD-2024"}),
("How do I bake a banana cake?",set()),
("What is the orbital period of Neptune?",set()),
("Give me a guitar tuning tutorial.",set()),
("What is the molecular structure of caffeine?",set()),
]

def evaluate(mode):
    rows=[]
    for q,expected in CASES:
        results=retrieve(q,retrieval_mode=mode)
        ids=[e["id"] for e in results]
        rows.append({"question":q,"targets":sorted(expected),"retrieved":ids,
                     "hit":bool(expected.intersection(ids)) if expected else not ids})
    positive=[r for r in rows if r["targets"]]
    negative=[r for r in rows if not r["targets"]]
    return {"mode":mode,"hit_at_3":sum(r["hit"] for r in positive)/len(positive),
            "abstention_accuracy":sum(r["hit"] for r in negative)/len(negative),"cases":rows}

if __name__=="__main__":
    print(json.dumps({"scope":"Small developer-authored paraphrase challenge; not independent evaluation",
                      "lexical":evaluate("lexical"),"hybrid":evaluate("hybrid")},indent=2))
