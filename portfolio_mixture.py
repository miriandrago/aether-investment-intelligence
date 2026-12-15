"""Calibration-only selection of a mixture of empirical dependence regimes."""
import numpy as np
from uk_portfolio_dependence import scenario_totals,crps

WEIGHTS=(0.,.25,.5,.75,1.)

def mixed_samples(synchronized,independent,weight):
    a,b=np.asarray(synchronized,float),np.asarray(independent,float)
    if a.ndim!=1 or a.shape!=b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all() or weight not in WEIGHTS:
        raise ValueError("Invalid mixture")
    # Whole-distribution replication gives exactly the mixture weights and
    # avoids selecting particular extreme or central scenarios.
    n=int(round(weight*4))
    return np.concatenate([np.tile(a,n),np.tile(b,4-n)])

def calibrate_weight(residuals,locations,capacities,actuals,dates):
    r,m,c,y=np.asarray(residuals,float),np.asarray(locations,float),np.asarray(capacities,float),np.asarray(actuals,float)
    d=np.asarray(dates)
    if r.ndim!=2 or r.shape!=m.shape or r.shape!=c.shape or y.shape!=(len(r),) or d.shape!=y.shape or len(set(d))<3:
        raise ValueError("Invalid leave-date-out calibration inputs")
    scores={w:[] for w in WEIGHTS}
    for i in range(len(r)):
        a,b=scenario_totals(r[d!=d[i]],m[i],c[i],seed=137+i)
        for w in WEIGHTS:scores[w].append(crps(mixed_samples(a,b,w),y[i]))
    mean={w:float(np.mean(v)) for w,v in scores.items()}
    selected=min(WEIGHTS,key=lambda w:(mean[w],w))
    return selected,{str(w):mean[w] for w in WEIGHTS}
