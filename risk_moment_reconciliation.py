"""Reconcile direct risk estimates to one finite marginal distribution.

Fixed equal-weight squared moment discrepancy, no outcome input in projection.
Finite support derived from training only. Not a joint portfolio distribution.
"""
import numpy as np
from paired_day_diagnostics import paired_day_diagnostics
from aether_risk._projection import simplex, support_from_training, reconcile

def evaluate_projection(train,test,direct,thresholds):
    t=np.asarray(thresholds,float)
    support=support_from_training(train.actual/train.capacity,t)
    a=test.actual.to_numpy()/test.capacity.to_numpy()
    gap=t[None,:]-a[:,None]
    event=(gap>0).astype(float); observed=np.maximum(gap,0)
    scores={};losses={}
    for name,columns in direct.items():
        p=np.column_stack([v[0] for v in columns]);s=np.column_stack([v[1] for v in columns])
        pp,ss,w=reconcile(p,s,support,t)
        scores[name]={"probability_mean_absolute_adjustment":float(np.mean(abs(pp-p))),
                      "deficit_mean_absolute_adjustment":float(np.mean(abs(ss-s))),
                      "max_weight_sum_error":float(np.max(abs(w.sum(axis=1)-1))),
                      "moment_discrepancy_mse":float(np.mean((pp-p)**2+(ss-s)**2)),
                      "contracts":{}}
        losses[name]=((pp-event)**2,(ss-observed)**2)
        for i,k in enumerate(t):
            scores[name]["contracts"][str(k)]={"brier":float(np.mean(losses[name][0][:,i])),
              "normalized_expected_shortfall_mse":float(np.mean(losses[name][1][:,i])),
              "direct_brier":float(np.mean((p[:,i]-event[:,i])**2)),
              "direct_shortfall_mse":float(np.mean((s[:,i]-observed[:,i])**2))}
    pairs={}
    for base in ("empirical_adjusted","linear_adjusted"):
        pairs[base]={}
        for i,k in enumerate(t):
            pairs[base][str(k)]={metric:paired_day_diagnostics(test.date.to_numpy(),losses[base][j][:,i],losses["ml_adjusted"][j][:,i]) for j,metric in enumerate(("brier","shortfall_mse"))}
    return {"status":"development_reconciliation","support_size":len(support),"scores":scores,"paired":pairs,
      "limitations":["Equal-weight finite-support approximate projection; no claim of optimality or calibrated distribution.","Support derived from training, not a physical bound; rare tails may be underrepresented.","Reuses inspected Friday dates; no independent validation or portfolio joint distribution."]}
