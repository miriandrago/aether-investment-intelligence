"""Reconcile direct risk estimates to one finite marginal distribution.

Fixed equal-weight squared moment discrepancy, no outcome input in projection.
Finite support derived from training only. Not a joint portfolio distribution.
"""
import numpy as np
from paired_day_diagnostics import paired_day_diagnostics

def simplex(x):
    u=np.sort(x,axis=1)[:,::-1]
    css=np.cumsum(u,axis=1)-1
    k=np.arange(1,x.shape[1]+1)
    rho=np.sum(u-css/k>0,axis=1)-1
    theta=css[np.arange(len(x)),rho]/(rho+1)
    return np.maximum(x-theta[:,None],0)

def support_from_training(actual,thresholds):
    a=np.asarray(actual,float);t=np.asarray(thresholds,float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():raise ValueError("Invalid training support")
    return np.unique(np.r_[np.quantile(a,np.linspace(0,1,21)),t,t-1e-6])

def reconcile(prob,deficit,support,thresholds,iterations=200):
    p,s,x,t=[np.asarray(v,float) for v in (prob,deficit,support,thresholds)]
    if p.ndim!=2 or p.shape!=s.shape or not len(p) or x.ndim!=1 or not len(x) or t.ndim!=1 or p.shape[1]!=len(t) or not len(t) or np.any(np.diff(t)<=0) or not all(np.isfinite(v).all() for v in (p,s,x,t)) or np.any((p<0)|(p>1)) or np.any(s<0) or iterations<1:
        raise ValueError("Invalid risk moments")
    gap=t[None,:]-x[:,None]
    A=np.column_stack([(gap>0).astype(float),np.maximum(gap,0)])
    y=np.column_stack([p,s])
    L=float(np.linalg.norm(A,ord=2)**2)
    if L<=0:raise ValueError("Degenerate support")
    w=np.full((len(p),len(x)),1/len(x));z=w.copy();acc=1.
    for _ in range(iterations):
        new=simplex(z-((z@A-y)@A.T)/L)
        next_acc=(1+np.sqrt(1+4*acc**2))/2
        z=new+(acc-1)/next_acc*(new-w)
        w=new;acc=next_acc
    moments=w@A
    return moments[:,:len(t)],moments[:,len(t):],w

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
