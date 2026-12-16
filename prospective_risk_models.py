"""Fit matched baseline models for a prospective experimental panel.

All models share input features and chronological training/calibration rows.
No serialization, clock authority or evidence of real data availability.
"""
import numpy as np
import pandas as pd
from contract_risk_sdk import ContractRiskModel,features,logit
from uk_fixed_position_risk import conditional_mean,targets
from prospective_risk_panel import LEVELS,METHODS,case_key,freeze_case,UK
from observation_vintage import utc

class PairedRiskModels:
    def __init__(self):
        self._sdk=None

    def fit(self,train,cal):
        from sklearn.linear_model import LogisticRegression,Ridge
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        sdk=ContractRiskModel().fit(train,cal)
        X,C=features(train,100000),features(cal,100000)
        ratio=X.ratio.to_numpy(copy=True)
        models={}
        for q in LEVELS:
            e,s=targets(train.actual,train.capacity,q)
            ce,cs=targets(cal.actual,cal.capacity,q)
            if len(np.unique(e))!=2 or len(np.unique(ce))!=2:
                raise ValueError("Missing event class")
            lin=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(X,e)
            ridge=make_pipeline(StandardScaler(),Ridge(alpha=10.)).fit(X,s)
            models[q]={}
            for name,cp,cv in (
                ("empirical_direct",conditional_mean(ratio,e,C.ratio),conditional_mean(ratio,s,C.ratio)),
                ("linear_direct",lin.predict_proba(C)[:,1],ridge.predict(C))):
                adj=LogisticRegression(C=1.,max_iter=1000).fit(logit(cp),ce)
                shift=float(np.mean(cs-np.maximum(cv,0)))
                models[q][name]=(adj,shift)
            models[q]["empirical_targets"]=(e.copy(),s.copy())
            models[q]["linear_models"]=(lin,ridge)
        self._ratio=ratio
        self._models=models
        self._sdk=sdk
        return self

    def _paired_outputs(self,T,cap,level,sdk):
        e,s=self._models[level]["empirical_targets"]
        lin,ridge=self._models[level]["linear_models"]
        out={"sdk":{"probability_shortfall":sdk["probability_shortfall"],
                    "expected_shortfall_mwh":sdk["expected_shortfall_mwh"]}}
        for name,p,v in (
            ("empirical_direct",conditional_mean(self._ratio,e,T.ratio),conditional_mean(self._ratio,s,T.ratio)),
            ("linear_direct",lin.predict_proba(T)[:,1],ridge.predict(T))):
            adj,shift=self._models[level][name]
            p=np.clip(adj.predict_proba(logit(p))[:,1],1e-5,1-1e-5)
            v=np.maximum(np.maximum(v,0)+shift,0)*cap*.5
            out[name]={"probability_shortfall":p.tolist(),"expected_shortfall_mwh":v.tolist()}
        return {"methods":out,"outside_training_feature_range":sdk["outside_training_feature_range"]}

    def predict(self,frame,level):
        if self._sdk is None:raise ValueError("Fit models before prediction")
        if level not in LEVELS:raise ValueError("Unsupported commitment")
        T=features(frame,1000)
        cap=frame.capacity.to_numpy(float)
        return self._paired_outputs(T,cap,level,self._sdk.predict(frame,cap*level))

    def predict_curve(self,frame):
        """Five matched contractual levels, sharing the SDK projection."""
        if self._sdk is None:raise ValueError("Fit models before prediction")
        T=features(frame,1000);cap=frame.capacity.to_numpy(float)
        curve=self._sdk.predict_curve(frame,LEVELS)
        return {str(q):self._paired_outputs(T,cap,q,sdk)
                for q,sdk in zip(LEVELS,curve["results"])}

def predict_case(models,plan,*,unit,target_start,level,issued_at,captured_at,forecast_mw,capacity_mw,forecast_source_sha256):
    """Translate one captured forecast into an aligned paired evidence record.

    Model identity still relies on the caller binding the fitted objects to
    genuine frozen model artifacts, not supplied hashes alone.
    """
    key=case_key(unit,target_start,level)
    target=utc(key[1]);issued=utc(issued_at)
    local=target.astimezone(UK)
    frame=pd.DataFrame([{"forecast":forecast_mw,"capacity":capacity_mw,
       "period":13 if local.hour==6 else 37,
       "issue_lead_h":(target-issued).total_seconds()/3600}])
    p=models.predict(frame,level)
    bundle=freeze_case(plan,unit=unit,target_start=key[1],level=level,
        issued_at=issued_at,captured_at=captured_at,forecast_mw=forecast_mw,
        capacity_mw=capacity_mw,forecast_source_sha256=forecast_source_sha256,
        outputs={name:{k:float(v[0]) for k,v in p["methods"][name].items()} for name in METHODS})
    return bundle,p["outside_training_feature_range"][0]
