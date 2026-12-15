"""Reprice recorded real-model stress quantities without live inference or network."""
import math
from financial_risk import finite

def reprice(case,contract_mw,ppa,day_ahead,imbalance):
    finite(contract_mw,"contract MW",0,30)
    for name,v in (("PPA",ppa),("day-ahead",day_ahead),("imbalance",imbalance)):
        finite(v,name,-500,2000)
    if case["integrated_stress_hours"]!=24 or case["integrated_stress_http_status"]!=200:
        raise ValueError("Unverified reference case")
    result=[]
    for path in ("p10","p50","p90"):
        for policy in ("operator","p20","p50"):
            r=case["scenario_cash_flows"][path][policy]
            actual=r["actual_mwh"];short=r["shortfall_mwh"];surplus=r["surplus_mwh"]
            bid=actual+short-surplus
            delivery=contract_mw*24
            contract_eur=delivery*ppa;da_eur=(bid-delivery)*day_ahead
            imbalance_eur=(surplus-short)*imbalance
            result.append({"Generation path":path.upper(),"Commitment":policy.upper(),"Generation (MWh)":actual,
                "Shortfall (MWh)":short,"Surplus (MWh)":surplus,"PPA (EUR)":contract_eur,
                "Day-ahead (EUR)":da_eur,"Imbalance (EUR)":imbalance_eur,
                "Cash flow (EUR)":math.fsum([contract_eur,da_eur,imbalance_eur])})
    return result
