"""Illustrative UK cashflow using audited ex-post imbalance prices.

Fixed contract-price scenarios are assumptions, not historical trades.
No realized price is a model feature or policy selection input.
"""
import numpy as np
import pandas as pd

CONTRACT_PRICES=(60.,90.,120.)

def cashflow(commitment,actual,contract,buy,sell,hours=.5):
    c,a,p,b,s=np.broadcast_arrays(*[np.asarray(x,float) for x in (commitment,actual,contract,buy,sell)])
    if not c.size or not all(np.isfinite(x).all() for x in (c,a,p,b,s)) or np.any(c<0) or not np.isfinite(hours) or hours<=0:
        raise ValueError("Finite values, nonnegative commitment, positive duration required")
    short=np.maximum(c-a,0)*hours
    surplus=np.maximum(a-c,0)*hours
    contracted=c*p*hours
    imbalance=surplus*s-short*b
    return contracted+imbalance,contracted,imbalance,short,surplus

def price_join(test,report):
    rows=report["samples"]
    keys=[(x["date"],int(x["period"])) for x in rows]
    if len(keys)!=len(set(keys)) or any("error" in x for x in rows):
        raise ValueError("Invalid price audit")
    lookup=dict(zip(keys,rows))
    needed=set(zip(test.date,test.period))
    if needed!=set(keys):raise ValueError("Price coverage mismatch")
    return np.array([[lookup[(d,p)][k] for k in ("buy_gbp_mwh","sell_gbp_mwh","market_index_gbp_mwh")] for d,p in zip(test.date,test.period)],float)

def evaluate_cashflow(test,intervals,price_report):
    prices=price_join(test,price_report);buy,sell,index=prices.T
    actual=test.actual.to_numpy();official=test.forecast.to_numpy()
    proposals={"official_point":np.maximum(official,0)}
    for name in ("conditional","ml","conditional_official_center","ml_official_center"):
        proposals[name+"_lower"]=np.maximum(intervals[name][:,0],0)
    scenarios={}
    for contract in CONTRACT_PRICES:
        scores={};flows={}
        for name,c in proposals.items():
            total,contracted,imbalance,short,surplus=cashflow(c,actual,contract,buy,sell)
            flows[name]=total
            slots=pd.DataFrame({"date":test.date.to_numpy(),"period":test.period.to_numpy(),"delta_mwh":(actual-c)*.5}).groupby(["date","period"]).delta_mwh.sum()
            scores[name]={"gross_cashflow_gbp":float(total.sum()),"contracted_cashflow_gbp":float(contracted.sum()),"signed_imbalance_cashflow_gbp":float(imbalance.sum()),"committed_mwh":float(c.sum()*.5),"gross_shortfall_mwh":float(short.sum()),"gross_surplus_mwh":float(surplus.sum()),"net_portfolio_shortfall_mwh":float(np.maximum(-slots,0).sum()),"net_portfolio_surplus_mwh":float(np.maximum(slots,0).sum())}
        pairs={}
        for baseline,candidate in [("conditional_lower","ml_lower"),("conditional_official_center_lower","ml_official_center_lower")]:
            daily=pd.DataFrame({"date":test.date.to_numpy(),"gain":flows[candidate]-flows[baseline]}).groupby("date").gain.sum()
            gains=daily.to_numpy();loo=[float(np.delete(gains,i).mean()) for i in range(len(gains))]
            pairs[candidate+"_vs_"+baseline]={"cashflow_difference_gbp":float(gains.sum()),"days_positive":int(np.sum(gains>0)),"days":len(gains),"daily_difference_gbp":{str(k):float(v) for k,v in daily.items()},"leave_one_date_out_mean_difference_range_gbp":[min(loo),max(loo)]}
        scenarios[str(int(contract))]={"contract_price_gbp_mwh":contract,"methods":scores,"paired":pairs}
    # At a single imbalance price the cashflow is affine in commitment:
    # actual*imbalance + commitment*(contract-imbalance).
    # Thus there is no general quantile-optimal commitment without additional
    # risk preferences or contractual constraints.
    return {"status":"illustrative_fixed_contract_cashflow","scenarios":scenarios,"single_price_all_slots":bool(np.all(buy==sell)),
        "market_index_range_gbp_mwh":[float(index.min()),float(index.max())],
        "limitations":["Contract prices 60/90/120 GBP/MWh are hypothetical fixed scenarios; not actual UK day-ahead trades or PPAs.",
        "Indicative ex-post imbalance prices are not final invoiced amounts, and never enter forecast fitting or commitment selection.",
        "Gross revenue/cashflow before costs, not profit or savings; no fees, curtailment, credit risk, actual positions or participant-specific terms.",
        "Netting is a hypothetical common portfolio across all sampled units; these units do not represent one known participant.",
        "Single-price cashflow is linear in commitments; a quantile policy is not necessarily economically optimal.",
        "Same six inspected dates and sparse slots; RF revised outcomes, no independent or operational financial validation."]}
