"""Explicit experimental model acceptance checks, not commercial approval.

Proposed internal development criteria. Evaluate archived reports, never
select models by test outcomes. Missing evidence fails closed.
"""
import json
from pathlib import Path
import math

ANCHORS=("0.25","0.5","0.75")
INTERMEDIATE=("0.375","0.625")
BASELINES=("empirical_direct","linear_direct")

def comparison(candidate,reference,diagnostic):
    c,b=float(candidate),float(reference)
    loo=diagnostic["leave_one_day_out_gain_range"]
    if len(loo)!=2 or not all(math.isfinite(v) for v in (c,b,*loo)) or min(c,b)<0 or loo[0]>loo[1]:
        raise ValueError("Invalid comparative evidence")
    return {"candidate":c,"reference":b,"relative_gain":(b-c)/b if b>0 else None,
            "leave_one_date_out_min_gain":loo[0],
            "passed":c<b and loo[0]>0}

def portfolio_check(report):
    e=report["evaluation"];s=e["scores"]
    checks={}
    for base in ("official_mixture","linear_mixture"):
        checks[base]=comparison(s["hybrid_mixture"]["crps_mw"],s[base]["crps_mw"],e["paired"]["hybrid_mixture_vs_"+base]["crps"])
    return {"status":"pass" if all(x["passed"] for x in checks.values()) else "fail","comparisons":checks,
            "scope":"Retrospective aggregate CRPS only; no inference of commercial superiority."}

def sdk_check(report,expected_hash):
    if report is None:return {"status":"pending","reason":"No archived expanded SDK report"}
    if report.get("evaluation_error") or report.get("input_sha256")!=expected_hash:
        return {"status":"blocked","reason":"Evaluation error or input hash mismatch"}
    if report.get("status")!="expanded_sdk_retrospective_development":
        return {"status":"blocked","reason":"Unexpected report protocol"}
    try:
        e=report["evaluation"]
        if report["eligibility"]["test"]["dates"]!=36 or report["eligibility"]["train"]["dates"]!=34 or report["eligibility"]["cal"]["dates"]!=40:
            raise ValueError("Incomplete chronological split")
        checks={}
        for q in ANCHORS+INTERMEDIATE:
            r=e[q];s=r["scores"]
            checks[q]={}
            for base in BASELINES:
                checks[q][base]={label:comparison(s["sdk"][metric],s[base][metric],r["paired"][base][label])
                    for label,metric in (("brier","brier"),("shortfall_mse","normalized_expected_shortfall_mse"))}
        passed=lambda levels:all(v["passed"] for q in levels for b in checks[q].values() for v in b.values())
        return {"status":"pass" if passed(ANCHORS+INTERMEDIATE) else "fail","anchors_passed":passed(ANCHORS),
                "intermediate_passed":passed(INTERMEDIATE),"comparisons":checks,
                "scope":"Strict internal screening on reused development dates; not statistical significance."}
    except (KeyError,TypeError,ValueError) as exc:return {"status":"blocked","reason":str(exc)}

def evaluate(portfolio,sdk=None):
    p=portfolio_check(portfolio);s=sdk_check(sdk,portfolio["input_sha256"])
    return {"status":"experimental_only","portfolio":p,"sdk":s,"production_authorized":False,
            "criteria":"Proposed conservative screen: strictly lower matched error and positive minimum leave-one-date-out gain against each reference.",
            "remaining_release_requirements":["Independent prespecified evaluation, with decision-time observation vintages.",
                "Commercial data rights and real customer contract requirements.",
                "Evidence of incremental economic value or actionable risk decisions.",
                "Deployment security, model versioning, monitoring, rollback and explicit approval."],
            "limitations":["Passing this screen does not establish statistical significance, production readiness or commercial value.",
                "A failed comparison may justify retaining a simpler model; do not tune against these test outcomes."]}

def main():
    portfolio=json.loads(Path("data/uk_expanded_portfolio_case.json").read_text())
    path=Path("data/uk_expanded_sdk_case.json")
    sdk=json.loads(path.read_text()) if path.exists() else None
    report=evaluate(portfolio,sdk)
    Path("risk-release-screen.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("RISK_RELEASE_SCREEN="+json.dumps(report,separators=(",",":"),allow_nan=False))
if __name__=="__main__":main()
