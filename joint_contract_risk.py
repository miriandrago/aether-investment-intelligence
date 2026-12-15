"""Scenario-based physical baseload PPA exposure, seller perspective.

Paired scenario arrays have identical shape (scenario, UTC quarter hour).
All generation/commitments are MWh per quarter, prices EUR/MWh.
Contract volume offsets the day-ahead sale; imbalance depends on total
nomination, not on whether it was sold under a contract or at auction.
"""
import numpy as np
from financial_risk import finite
from financial_policy import lower_tail

def contract_distribution(paths,nomination,contract_mw,ppa_price,cash_floor=0.):
    """Equal-weight scenarios; return cash-flow and energy exposure samples."""
    mw=finite(contract_mw,"contract MW",0,1000)
    ppa=finite(ppa_price,"PPA price",-100000,100000)
    floor=finite(cash_floor,"daily cash-flow floor",-1e9,1e9)
    if len(paths)!=4:raise ValueError("Four paired scenario matrices required")
    y,da,over,under=[np.asarray(x,dtype=float) for x in paths]
    if y.ndim!=2 or not 1<=len(y)<=120 or y.shape[1]!=96 or any(v.shape!=y.shape or not np.isfinite(v).all() for v in (y,da,over,under)):
        raise ValueError("Require 1–120 paired scenarios with 96 quarter-hours")
    if np.any((y<0)|(y>1e6)) or any(np.any(abs(v)>100000) for v in (da,over,under)):
        raise ValueError("Generation or price out of bounds")
    bid=np.asarray(nomination,float)
    if bid.shape!=(96,) or not np.isfinite(bid).all() or np.any((bid<0)|(bid>1e6)):
        raise ValueError("Require 96 valid nomination quantities")
    q=mw/4
    d=y-bid
    contract=np.full(len(y),96*q*ppa)
    spot=np.sum((bid-q)*da,axis=1)
    imbalance=np.sum(d*np.where(d>=0,over,under),axis=1)
    total=contract+spot+imbalance
    merchant=np.sum(bid*da,axis=1)+imbalance
    # Physical generation shortfall versus contract, not grid imbalance.
    # Day-ahead net purchases are a separate scheduled quantity.
    return {"cash_flow_eur":total,"merchant_cash_flow_eur":merchant,
        "contract_effect_eur":total-merchant,"contract_revenue_eur":contract,
        "day_ahead_eur":spot,"imbalance_eur":imbalance,
        "physical_contract_shortfall_mwh":np.maximum(q-y,0).sum(axis=1),
        "physical_contract_surplus_mwh":np.maximum(y-q,0).sum(axis=1),
        "imbalance_shortfall_mwh":np.maximum(-d,0).sum(axis=1),
        "scheduled_day_ahead_buy_mwh":float(np.maximum(q-bid,0).sum()),
        "scheduled_day_ahead_buy_cash_eur":np.sum(np.maximum(q-bid,0)*da,axis=1),
        "cash_floor":floor}

def summarize(values):
    def stats(a):
        lo,med,hi=np.quantile(a,[.1,.5,.9])
        return {"mean":float(np.mean(a)),"p10":float(lo),"p50":float(med),"p90":float(hi),
            "lower_decile_mean":lower_tail(a)}
    keys=("cash_flow_eur","merchant_cash_flow_eur","contract_effect_eur","contract_revenue_eur",
        "day_ahead_eur","imbalance_eur","physical_contract_shortfall_mwh",
        "physical_contract_surplus_mwh","imbalance_shortfall_mwh","scheduled_day_ahead_buy_cash_eur")
    return {"scenario_count":len(values["cash_flow_eur"]),"distributions":{k:stats(values[k]) for k in keys},
        "scheduled_day_ahead_buy_mwh":values["scheduled_day_ahead_buy_mwh"],
        "cash_floor_eur":values["cash_floor"],
        "scenario_fraction_below_cash_floor":float(np.mean(values["cash_flow_eur"]<values["cash_floor"])),
        "scenario_fraction_with_physical_contract_shortfall":float(np.mean(values["physical_contract_shortfall_mwh"]>0)),
        "limitations":["Equal-weight supplied scenarios; frequencies are not calibrated probabilities.",
            "Illustrative gross physical baseload PPA settlement, not exchange billing or net profit. No intraday trades, fees, collateral, taxes, operational costs or contractual penalties.",
            "Physical shortfall relative to contract is not imbalance; scheduled spot purchases and residual imbalance are reported separately.",
            "No recommendation to buy, sell or sign any contract."]}

def compare_contracts(paths,nomination,contracts,cash_floor=0.):
    if not 1<=len(contracts)<=8:raise ValueError("Use 1–8 contract alternatives")
    out=[]
    for c in contracts:
        values=contract_distribution(paths,nomination,c["contract_mw"],c["ppa_price"],cash_floor)
        out.append({"contract_mw":c["contract_mw"],"ppa_price":c["ppa_price"],**summarize(values)})
    return {"status":"experimental_joint_contract_scenarios","alternatives":out}
