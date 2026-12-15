"""Illustrative asymmetric energy commitment loss, not actual settlement costs."""
import numpy as np

def commitment_loss(commitment_mw, actual_mw, shortfall_cost=9., surplus_cost=1., hours=.5):
    c=np.asarray(commitment_mw,float); a=np.asarray(actual_mw,float)
    if c.ndim!=1 or c.shape!=a.shape or not len(c) or not np.isfinite(c).all() or not np.isfinite(a).all() or np.any(c<0):
        raise ValueError("Aligned finite vectors and nonnegative commitments required")
    if not np.isfinite([shortfall_cost,surplus_cost,hours]).all() or min(shortfall_cost,surplus_cost,hours)<=0:
        raise ValueError("Positive finite cost coefficients and duration required")
    shortfall=np.maximum(c-a,0)*hours
    surplus=np.maximum(a-c,0)*hours
    return shortfall*shortfall_cost+surplus*surplus_cost,shortfall,surplus

def compare_decisions(intervals, actual, official, days):
    from paired_day_diagnostics import paired_day_diagnostics
    # A 9:1 hypothetical marginal cost ratio motivates the lower 10% quantile.
    # Adjusted interval bounds are only candidate conservative commitments,
    # not guaranteed calibrated quantiles. Preserve signed actual metering.
    proposals={"official_point":np.maximum(official,0)}
    proposals.update({name+"_lower":np.maximum(x[:,0],0) for name,x in intervals.items()})
    losses={}; results={}
    for name,c in proposals.items():
        l,s,u=commitment_loss(c,actual)
        losses[name]=l
        results[name]={"mean_loss_units":float(l.mean()),"mean_commitment_mw":float(c.mean()),
            "mean_shortfall_mwh":float(s.mean()),"mean_surplus_mwh":float(u.mean()),
            "shortfall_frequency":float(np.mean(s>0))}
    pairs={}
    for base,candidate in [("conditional_lower","ml_lower"),("conditional_official_center_lower","ml_official_center_lower")]:
        pairs[candidate+"_vs_"+base]=paired_day_diagnostics(days,losses[base],losses[candidate])
    return {"status":"illustrative_reused_sample_decision_loss","shortfall_cost_units_per_mwh":9,
        "surplus_cost_units_per_mwh":1,"duration_hours":.5,"methods":results,"paired":pairs,
        "limitations":["Hypothetical cost ratio, not market prices, PPA revenues or settlement simulation.",
        "No portfolio aggregation, dispatch, curtailment adjustment or transaction costs.",
        "Retrospective RF labels and reused alternate-date development sample. No independent economic claim."]}
