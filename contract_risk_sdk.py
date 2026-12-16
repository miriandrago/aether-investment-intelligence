"""Experimental, in-memory SDK for reconciled unit-level contractual risk.

Training and calibration are separate, chronologically disjoint frames.
No serialized model, API deployment or operational availability claim.
"""
import numpy as np
import pandas as pd
from risk_moment_reconciliation import reconcile,support_from_training
from uk_fixed_position_risk import FEATURES,THRESHOLDS,targets

def features(frame,max_rows=10000):
    required=["forecast","capacity","period","issue_lead_h"]
    if not isinstance(frame,pd.DataFrame) or not set(required)<=set(frame) or not 1<=len(frame)<=max_rows:
        raise ValueError("Require nonempty bounded rows with forecast, capacity, period and issue_lead_h")
    f=frame[required].astype(float).copy()
    if not np.isfinite(f.to_numpy()).all() or (f.capacity<=0).any() or (f.forecast<0).any() or (f.issue_lead_h<=0).any() or not f.period.isin([13,37]).all():
        raise ValueError("Invalid inputs; only evaluated periods 13 and 37 supported")
    f["ratio"]=f.forecast/f.capacity
    f["logcap"]=np.log1p(f.capacity)
    return f[FEATURES]

def logit(p):
    p=np.clip(p,1e-5,1-1e-5)
    return np.log(p/(1-p)).reshape(-1,1)

def commitment_ratios(commitment_mw,capacity):
    cap=np.asarray(capacity,float)
    c=np.asarray(commitment_mw,float)
    if c.ndim==0:c=np.full(len(cap),c)
    if c.shape!=cap.shape or not np.isfinite(c).all() or not np.isfinite(cap).all() or np.any(cap<=0):
        raise ValueError("Invalid commitment or capacity")
    q=c/cap
    if np.any(q<.25-1e-12) or np.any(q>.75+1e-12):
        raise ValueError("Commitment must be 25–75% of capacity per row")
    # Round only numerical noise around the model's exact anchor thresholds.
    # Otherwise equality at a discrete support point can flip an event.
    for t in THRESHOLDS:q=np.where(np.abs(q-t)<=1e-12,t,q)
    return q

def bounded_probability(values):
    """Snap floating-point boundary noise only; reject material invalidity."""
    p=np.asarray(values,float)
    if not np.isfinite(p).all() or np.any(p< -1e-12) or np.any(p>1+1e-12):
        raise ValueError("Invalid reconciled probability")
    return np.clip(p,0.,1.)

class ContractRiskModel:
    """Marginal unit-slot estimates; not portfolio risk or monetary loss."""
    def __init__(self):
        self._models=None
    def fit(self,train,cal):
        from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
        from sklearn.linear_model import LogisticRegression
        for f in (train,cal):
            if not {"date","actual"}<=set(f) or not np.isfinite(f.actual.astype(float)).all():
                raise ValueError("Training and calibration require dated signed observations")
        td=pd.to_datetime(train.date,errors="raise");cd=pd.to_datetime(cal.date,errors="raise")
        if td.isna().any() or cd.isna().any() or td.max()>=cd.min():
            raise ValueError("Training must precede calibration")
        X,C=features(train,100000),features(cal,100000)
        opts=dict(max_iter=100,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
        models=[]
        for q in THRESHOLDS:
            e,s=targets(train.actual,train.capacity,q)
            ce,cs=targets(cal.actual,cal.capacity,q)
            if len(np.unique(e))!=2 or len(np.unique(ce))!=2:
                raise ValueError("Both classes required in both splits")
            clf=HistGradientBoostingClassifier(**opts).fit(X,e)
            reg=HistGradientBoostingRegressor(**opts).fit(X,s)
            adj=LogisticRegression(C=1.,max_iter=1000).fit(logit(clf.predict_proba(C)[:,1]),ce)
            shift=float(np.mean(cs-np.maximum(reg.predict(C),0)))
            models.append((clf,reg,adj,shift))
        self._support=support_from_training(train.actual/train.capacity,THRESHOLDS)
        self._models=models
        self._calibration_end=cd.max().date().isoformat()
        self._bounds={k:(float(X[k].min()),float(X[k].max())) for k in FEATURES}
        return self
    def _distribution(self,frame):
        if self._models is None:raise ValueError("Fit model before prediction")
        X=features(frame,max_rows=1000)
        cap=frame.capacity.to_numpy(dtype=float)
        p=[];s=[]
        for clf,reg,adj,shift in self._models:
            p.append(np.clip(adj.predict_proba(logit(clf.predict_proba(X)[:,1]))[:,1],1e-5,1-1e-5))
            s.append(np.maximum(np.maximum(reg.predict(X),0)+shift,0))
        _,_,w=reconcile(np.column_stack(p),np.column_stack(s),self._support,THRESHOLDS)
        if not np.isfinite(w).all() or np.any(w<0) or np.any(abs(w.sum(axis=1)-1)>1e-12):
            raise ValueError("Invalid reconciled distribution")
        flag=np.zeros(len(X),bool)
        for k,(lo,hi) in self._bounds.items():flag|=(X[k].to_numpy()<lo)|(X[k].to_numpy()>hi)
        return cap,w,flag

    def _moments(self,cap,w,q,flag):
        gap=q[:,None]-self._support[None,:]
        deficit=np.sum(w*np.maximum(gap,0),axis=1)*cap*.5
        if not np.isfinite(deficit).all() or np.any(deficit<0):
            raise ValueError("Invalid reconciled deficit")
        return {"status":"experimental_marginal_risk","calibration_end":self._calibration_end,
                "probability_shortfall":bounded_probability(np.sum(w*(gap>0),axis=1)).tolist(),
                "expected_shortfall_mwh":deficit.tolist(),
                "outside_training_feature_range":flag.tolist(),
                "limitations":["Half-hour marginal unit risk, not joint portfolio or monetary loss.",
                "Only 25/50/75% commitment levels evaluated; intermediate levels interpolated through finite support and not independently validated.",
                "Training label publication vintage and commercial rights not established; no production authorization."]}

    def predict(self,frame,commitment_mw):
        cap,w,flag=self._distribution(frame)
        q=commitment_ratios(commitment_mw,cap)
        return self._moments(cap,w,q,flag)

    def predict_curve(self,frame,levels=(.25,.375,.5,.625,.75)):
        """Evaluate a fixed common commitment grid using a single projection.

        Levels are fractions of each row's capacity. At most 101 distinct,
        strictly increasing levels within the experimental 25–75% domain.
        """
        if not isinstance(levels,(tuple,list)) or not 1<=len(levels)<=101:
            raise ValueError("Require a bounded commitment grid")
        if any(isinstance(q,bool) or not isinstance(q,(int,float)) for q in levels):
            raise ValueError("Invalid grid level")
        q=np.asarray(levels,float)
        if not np.isfinite(q).all() or np.any(q<.25) or np.any(q>.75) or np.any(np.diff(q)<=0):
            raise ValueError("Require strictly increasing levels in [0.25,0.75]")
        cap,w,flag=self._distribution(frame)
        return {"levels":q.tolist(),"results":[self._moments(cap,w,commitment_ratios(cap*level,cap),flag)
                for level in q],"projections":1}
