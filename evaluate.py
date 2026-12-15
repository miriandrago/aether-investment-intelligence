"""Small development-set evaluation; not independent or a real LLM benchmark."""
import json
from copilot import run
CASES=[
("What is human oversight for high-risk AI?",{"AI-14"}),
("Transparency for high-risk AI deployers",{"AI-13"}),
("AI literacy staff training",{"AI-4"}),
("DORA ICT governance control framework",{"DORA-5"}),
("ICT risk management assets protection",{"DORA-6"}),
("ECB supervisory expectations for climate risk in banks",{"ECB-2023"}),
("BaFin German ICT incident reporting",{"BAFIN-2025"}),
("December 2024 German electricity price peak",{"SMARD-2024"}),
("Population of Neptune",set()),
("Recipe for banana cake",set()),
("Who won the Wimbledon final in 1901?",set()),
("What is the molecular formula of caffeine?",set()),
]
def evaluate(model=None):
    results=[]
    for q,expected in CASES:
        report=run(q,model=model)
        ids={c["citation"] for c in report["claims"]}
        results.append({"question":q,"expected":sorted(expected),"retrieved":sorted(ids),"hit":bool(ids&expected) if expected else not ids,
                        "citation_precision_proxy":len(ids&expected)/len(ids) if ids else None,"generation":report["generation"]})
    positives=[r for r in results if r["expected"]]
    negatives=[r for r in results if not r["expected"]]
    return {"mode":"small manually authored development set; lexical defaults; not independent semantic evaluation",
            "model":model,"cases":len(results),"hit_at_3":sum(r["hit"] for r in positives)/len(positives),
            "abstention_accuracy":sum(r["hit"] for r in negatives)/len(negatives),
            "target_id_precision":sum(len(set(r["expected"])&set(r["retrieved"])) for r in results)/max(1,sum(len(r["retrieved"]) for r in results)),
            "details":results}
if __name__=="__main__": print(json.dumps(evaluate(),indent=2))
