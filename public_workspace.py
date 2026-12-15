"""Session-scoped public research workflow. No persistent store or private inputs."""
import datetime as dt
from copilot import digest, portfolio, run
from brief import approved_brief

SCENARIOS={
    "Renewable portfolio stress": "December 2024 German electricity price peak and renewable portfolio wind generation stress",
    "AI oversight and transparency": "What is human oversight for high-risk AI?",
    "Digital operational resilience": "DORA ICT risk management governance",
    "Climate risk supervision": "ECB bank market risk investment climate stress testing",
    "Out-of-domain challenge": "What is the orbital period of Neptune?",
}
DEFAULT="Renewable portfolio stress"
def research(choice, assumptions):
    if choice not in SCENARIOS:
        raise ValueError("Choose an approved public scenario")
    r=run(SCENARIOS[choice],scenario=assumptions)
    r["public_demo"]={"scenario":choice,"mode":"live deterministic research; recorded LLM example shown separately","storage":"session only"}
    return {"report":r,"report_hash":digest(r),"review":None}
def review(saved, decision, checks):
    if digest(saved["report"])!=saved["report_hash"]:
        raise ValueError("Report integrity check failed")
    if saved.get("review"):
        raise ValueError("This report has already been reviewed")
    if decision not in ("approved_for_research","rejected"):
        raise ValueError("Invalid decision")
    if decision=="approved_for_research":
        if not all(checks) or len(checks)!=3 or saved["report"]["answer_status"]!="evidence_found":
            raise ValueError("Review all three checks and require supported evidence")
    return {**saved,"review":{"decision":decision,"reviewer":"Anonymous demo reviewer","note":"Session-only demonstration; source relevance, scenario assumptions and limitations reviewed." if decision=="approved_for_research" else "Rejected in demonstration; not approved for export.","time":dt.datetime.now(dt.timezone.utc).isoformat(),"report_hash":saved["report_hash"]}}
def sensitivity(assumptions):
    rows=[]
    current_wind=assumptions["wind_factor"]
    current_price=assumptions["stress_price"]
    winds=sorted({0.,.25,.5,.75,1.,current_wind})
    prices=sorted(set(range(-50,501,5))|{current_price})
    for wind in winds:
        for price in prices:
            p=portfolio(**{**assumptions,"wind_factor":wind,"stress_price":price})
            rows.append({"Wind output retained (%)":round(wind*100,6),"Price (EUR/MWh)":price,"Revenue difference (EUR)":p["delta_eur"],"Wind scenario":f"{wind:.0%} retained","Selected curve":wind==current_wind})
    return rows
def export(saved):
    return approved_brief(saved)
