"""Coherent marginal exposure curves from a common predictive distribution.

Development comparison on the Friday sample. Same calibration residual
library, conditional selection and training features for both approaches.
Not a portfolio distribution, operational validation or financial claim.
"""
import numpy as np
from uk_fixed_position_risk import FEATURES, THRESHOLDS, EDGES, targets
from paired_day_diagnostics import paired_day_diagnostics

def exposure_curve(scenarios, thresholds):
    x=np.asarray(scenarios,float); t=np.asarray(thresholds,float)
    if x.ndim!=1 or not len(x) or t.ndim!=1 or not len(t) or not np.isfinite(x).all() or not np.isfinite(t).all() or np.any(t<0) or np.any(np.diff(t)<0):
        raise ValueError("Finite scenarios and ordered nonnegative commitments required")
    gap=t[:,None]-x[None,:]
    return (gap>0).mean(axis=1),np.maximum(gap,0).mean(axis=1)

def predict_curves(cal_ratio,residuals,ratio,location,thresholds,min_count=100):
    r,e,q,m=[np.asarray(x,float) for x in (cal_ratio,residuals,ratio,location)]
    if r.ndim!=1 or r.shape!=e.shape or q.ndim!=1 or q.shape!=m.shape or min_count<1 or len(r)<min_count or not all(np.isfinite(x).all() for x in (r,e,q,m)):
        raise ValueError("Invalid residual library")
    b=np.digitize(r,EDGES); qb=np.digitize(q,EDGES)
    libraries={}
    for k in np.unique(qb):
        radius=0
        while np.sum(abs(b-k)<=radius)<min_count:radius+=1
        libraries[k]=e[abs(b-k)<=radius]
    curves=[exposure_curve(z+libraries[k],thresholds) for z,k in zip(m,qb)]
    return np.stack([x[0] for x in curves]),np.stack([x[1] for x in curves])

def evaluate_coherent(train,cal,test):
    from sklearn.ensemble import HistGradientBoostingRegressor
    model=HistGradientBoostingRegressor(loss="quantile",quantile=.5,max_iter=100,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
    model.fit(train[FEATURES],train.actual/train.capacity-train.ratio)
    cr=cal.ratio.to_numpy();tr=test.ratio.to_numpy()
    cal_location=cr+model.predict(cal[FEATURES])
    test_location=tr+model.predict(test[FEATURES])
    y=cal.actual.to_numpy()/cal.capacity.to_numpy()
    methods={"official_residual":predict_curves(cr,y-cr,tr,tr,THRESHOLDS),
             "hybrid_residual":predict_curves(cr,y-cal_location,tr,test_location,THRESHOLDS)}
    cap=test.capacity.to_numpy();days=test.date.to_numpy()
    out={}
    for i,threshold in enumerate(THRESHOLDS):
        event,short=targets(test.actual,cap,threshold)
        scores={};losses={}
        for name,(p,s) in methods.items():
            pp=p[:,i];ss=s[:,i]
            b=(pp-event)**2; mse=(ss-short)**2
            losses[name]=(b,mse)
            pclip=np.clip(pp,1e-5,1-1e-5)
            scores[name]={"brier":float(b.mean()),"log_loss":float(np.mean(-event*np.log(pclip)-(1-event)*np.log1p(-pclip))),
                          "normalized_expected_shortfall_mse":float(mse.mean()),"mean_probability":float(pp.mean()),"event_rate":float(event.mean()),
                          "mean_predicted_shortfall_mwh":float(np.mean(ss*cap*.5)),"mean_observed_shortfall_mwh":float(np.mean(short*cap*.5))}
        a,b=losses["official_residual"],losses["hybrid_residual"]
        out[str(threshold)]={"scores":scores,"paired":{"brier":paired_day_diagnostics(days,a[0],b[0]),"shortfall_mse":paired_day_diagnostics(days,a[1],b[1])}}
    return {"status":"coherent_marginal_development_comparison","contracts":out,
            "limitations":["One empirical predictive distribution per unit-slot, not a joint portfolio scenario.",
            "Signed normalized metering retained. Probabilities and expected deficits monotone in commitment; no guaranteed calibration.",
            "Same Friday retrospective sample, revised RF labels; no independent or operational claims."]}
