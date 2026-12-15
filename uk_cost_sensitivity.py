"""Exploratory cost-ratio sensitivity on the existing alternate-date UK sample.

Fit matched quantiles for each hypothetical asymmetric cost ratio.
No price data, actual settlement, prospective validation or policy selection.
"""
import math
import numpy as np
import pandas as pd
from energy_commitment_loss import commitment_loss
from paired_day_diagnostics import paired_day_diagnostics

COST_RATIOS=(1,2,4,9,19)
EDGES=np.array([.1,.3,.5,.7,.9])

def target_quantile(shortfall_cost,surplus_cost=1.):
    if not np.isfinite([shortfall_cost,surplus_cost]).all() or min(shortfall_cost,surplus_cost)<=0:
        raise ValueError("Positive finite cost coefficients required")
    return surplus_cost/(shortfall_cost+surplus_cost)

def conditional_quantile(ratio,residual,target,q,min_count=100):
    ratio=np.asarray(ratio,float);residual=np.asarray(residual,float);target=np.asarray(target,float)
    if ratio.ndim!=1 or ratio.shape!=residual.shape or target.ndim!=1 or len(ratio)<min_count or min_count<1 or not 0<q<1 or not all(np.isfinite(x).all() for x in (ratio,residual,target)):
        raise ValueError("Invalid conditional quantile input")
    bins=np.digitize(ratio,EDGES);target_bins=np.digitize(target,EDGES)
    result=np.empty(len(target))
    for b in np.unique(target_bins):
        radius=0
        while np.sum(abs(bins-b)<=radius)<min_count:radius+=1
        result[target_bins==b]=np.quantile(residual[abs(bins-b)<=radius],q)
    return result

def evaluate_sensitivity(train,cal,test,cols):
    from sklearn.ensemble import HistGradientBoostingRegressor
    y=test.actual.to_numpy();cap=test.capacity.to_numpy();official=test.forecast.to_numpy()
    cc=cal.capacity.to_numpy();cy=cal.actual.to_numpy();cf=cal.forecast.to_numpy()
    results={}
    for ratio in COST_RATIOS:
        q=target_quantile(ratio)
        model=HistGradientBoostingRegressor(loss="quantile",quantile=q,max_iter=100,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
        model.fit(train[cols],train.residual)
        # Both methods receive the same separate, signed marginal residual
        # quantile correction on calibration days. No test-based fitting.
        cq=conditional_quantile(train.ratio,train.residual,cal.ratio,q)
        tq=conditional_quantile(train.ratio,train.residual,test.ratio,q)
        raw={"pooled":(np.full(len(cal),np.quantile(train.residual,q)),np.full(len(test),np.quantile(train.residual,q))),
             "conditional":(cq,tq),"ml":(model.predict(cal[cols]),model.predict(test[cols]))}
        proposals={"official":np.maximum(official,0)}
        shifts={}
        for name,(a,b) in raw.items():
            shift=float(np.quantile((cy-cf)/cc-a,q))
            shifts[name]=shift
            proposals[name+"_raw"]=np.maximum(official+cap*b,0)
            proposals[name+"_adjusted"]=np.maximum(official+cap*(b+shift),0)
        scores={};losses={}
        for name,proposal in proposals.items():
            loss,s,u=commitment_loss(proposal,y,shortfall_cost=ratio)
            losses[name]=loss
            scores[name]={"mean_loss_units":float(loss.mean()),"mean_commitment_mw":float(proposal.mean()),"mean_shortfall_mwh":float(s.mean()),"mean_surplus_mwh":float(u.mean()),"shortfall_frequency":float(np.mean(s>0))}
        paired={suffix:paired_day_diagnostics(test.date.to_numpy(),losses["conditional_"+suffix],losses["ml_"+suffix]) for suffix in ("raw","adjusted")}
        results[str(ratio)]={"target_quantile":q,"calibration_shifts":shifts,"methods":scores,"paired":paired}
    return {"status":"exploratory_reused_sample_cost_sensitivity","scenarios":results,"limitations":["Fixed hypothetical ratios, not actual market prices; cost units cannot be monetized.","Quantiles refit for each ratio; signed calibration correction is empirical, not a coverage guarantee.","Nonnegative commitments, signed RF outcomes, no portfolio netting or contract constraints.","Same six previously inspected test dates; no confirmatory or commercial claim."]}
