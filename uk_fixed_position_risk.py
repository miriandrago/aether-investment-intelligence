"""Fixed-position shortfall risk: fresh Friday slots in 2025.

Retrospective RF labels, not a decision-time backtest. No price inputs or
commitment optimization. Compare conditional empirical and linear models
with gradient boosting on identical fixed commitments and observations.
"""
import datetime as dt
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from uk_retrospective_pilot import acquire_pilot
from paired_day_diagnostics import paired_day_diagnostics

THRESHOLDS=(.25,.5,.75)
FEATURES=["ratio","logcap","period","issue_lead_h"]
EDGES=np.array([.1,.3,.5,.7,.9])

def schedule():
    days=[]
    for month in range(1,11):
        for n in range(1,32):
            try:d=dt.date(2025,month,n)
            except ValueError:continue
            if d.weekday()!=4 or d>dt.date(2025,10,24):continue
            if month<=7 and not (n<=7 or 15<=n<=21):continue
            days.append(d.isoformat())
    return [(d,p) for d in days for p in (13,37)]

def targets(actual,capacity,threshold):
    a,c=np.asarray(actual,float),np.asarray(capacity,float)
    if a.shape!=c.shape or a.ndim!=1 or not len(a) or not np.isfinite(a).all() or not np.isfinite(c).all() or np.any(c<=0) or not 0<threshold<=1:
        raise ValueError("Invalid fixed position")
    deficit=np.maximum(threshold-a/c,0)
    return (deficit>0).astype(int),deficit

def conditional_mean(ratio,values,target,min_count=100):
    r,v,t=[np.asarray(x,float) for x in (ratio,values,target)]
    if r.ndim!=1 or r.shape!=v.shape or t.ndim!=1 or len(r)<min_count or min_count<1 or not all(np.isfinite(x).all() for x in (r,v,t)):
        raise ValueError("Invalid conditional sample")
    b=np.digitize(r,EDGES); tb=np.digitize(t,EDGES); out=np.empty(len(t))
    for k in np.unique(tb):
        radius=0
        while np.sum(abs(b-k)<=radius)<min_count:radius+=1
        out[tb==k]=v[abs(b-k)<=radius].mean()
    return out

def evaluate(df, coherent=False, projection=False, portfolio=False, mixture=False):
    from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression,Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    d=df.copy();d["month"]=pd.to_datetime(d.date).dt.month
    d["ratio"]=d.forecast/d.capacity;d["logcap"]=np.log1p(d.capacity)
    train=d[d.month<=4];cal=d[d.month.between(5,7)];test=d[d.month>=8]
    if tuple(x.date.nunique() for x in (train,cal,test))!=(8,6,13):raise ValueError("Require all 27 fresh Friday dates")
    X=train[FEATURES];C=cal[FEATURES];T=test[FEATURES]
    cap=test.capacity.to_numpy(); days=test.date.to_numpy()
    out={};direct={}
    opts=dict(max_iter=100,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
    for threshold in THRESHOLDS:
        e,s=targets(train.actual,train.capacity,threshold)
        ce,cs=targets(cal.actual,cal.capacity,threshold)
        te,ts=targets(test.actual,test.capacity,threshold)
        if len(np.unique(e))<2 or len(np.unique(ce))<2:raise ValueError("Missing event class")
        clf=HistGradientBoostingClassifier(**opts).fit(X,e)
        reg=HistGradientBoostingRegressor(**opts).fit(X,s)
        lin=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(X,e)
        ridge=make_pipeline(StandardScaler(),Ridge(alpha=10.)).fit(X,s)
        def pred(frame,features):
            return {"empirical":(conditional_mean(train.ratio,e,frame.ratio),conditional_mean(train.ratio,s,frame.ratio)),
                    "linear":(lin.predict_proba(features)[:,1],ridge.predict(features)),
                    "ml":(clf.predict_proba(features)[:,1],reg.predict(features))}
        raw=pred(test,T); ca=pred(cal,C)
        scores={}; losses={}
        for name,(p,v) in raw.items():
            cp,cv=ca[name]
            # Identical postprocessing for all candidates: fit a logistic
            # recalibration on calibration probabilities, and additive bias
            # correction for normalized expected shortfall. No test fitting.
            def logit(x):
                x=np.clip(x,1e-5,1-1e-5)
                return np.log(x/(1-x)).reshape(-1,1)
            calibrator=LogisticRegression(C=1.,max_iter=1000).fit(logit(cp),ce)
            adjusted=calibrator.predict_proba(logit(p))[:,1]
            shift=float(np.mean(cs-np.maximum(cv,0)))
            for mode,pp,vv in [("raw",p,np.maximum(v,0)),("adjusted",adjusted,np.maximum(np.maximum(v,0)+shift,0))]:
                pp=np.clip(pp,1e-5,1-1e-5)
                brier=(pp-te)**2; mse=(vv-ts)**2
                key=name+"_"+mode
                if projection and mode=="adjusted":direct.setdefault(key,[]).append((pp.copy(),vv.copy()))
                losses[key]=(brier,mse)
                scores[key]={"brier":float(brier.mean()),"log_loss":float(np.mean(-te*np.log(pp)-(1-te)*np.log1p(-pp))),
                             "event_rate":float(te.mean()),"mean_probability":float(pp.mean()),
                             "normalized_expected_shortfall_mse":float(mse.mean()),
                             "mean_predicted_shortfall_mwh":float(np.mean(vv*cap*.5)),
                             "mean_observed_shortfall_mwh":float(np.mean(ts*cap*.5)),
                             "shortfall_mae_mwh":float(np.mean(abs(vv-ts)*cap*.5))}
        pairs={}
        for base in ("empirical","linear"):
            for mode in ("raw","adjusted"):
                a,b=losses[base+"_"+mode],losses["ml_"+mode]
                pairs[base+"_"+mode]={"brier":paired_day_diagnostics(days,a[0],b[0]),"shortfall_mse":paired_day_diagnostics(days,a[1],b[1])}
        out[str(threshold)]={"scores":scores,"paired":pairs}
    result={"train_rows":len(train),"calibration_rows":len(cal),"test_rows":len(test),"test_units":int(test.unit.nunique()),"test_dates":sorted(test.date.unique().tolist()),"contracts":out}
    if coherent:
        from coherent_exposure import evaluate_coherent
        result["coherent"]=evaluate_coherent(train,cal,test)
    if projection:
        from risk_moment_reconciliation import evaluate_projection
        result["projection"]=evaluate_projection(train,test,direct,THRESHOLDS)
    if portfolio or mixture:
        from uk_portfolio_dependence import evaluate_portfolio
        result["portfolio"]=evaluate_portfolio(train,cal,test,mixture=mixture)
    return result

def main():
    import argparse
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--coherent",action="store_true")
    mode.add_argument("--projection",action="store_true")
    mode.add_argument("--portfolio",action="store_true")
    mode.add_argument("--mixture",action="store_true")
    args=parser.parse_args()
    slots=schedule();df,audit=acquire_pilot(slots)
    r={"status":"fresh_date_retrospective_fixed_position_risk","scheduled_slots":len(slots),"joined_rows":len(df),"audit":audit,
       "limitations":["New Fridays disjoint from earlier Wednesday pilots; same market and overlapping assets. Schedule truncated at Oct 24 based on observed RF availability.",
       "Fixed positions equal to 25/50/75% of reported operational capacity, not actual contracts. Signed RF volumes retained, no price assumptions.",
       "Revised outcomes used retrospectively, historical publication availability not established. No operational or commercial validation.",
       "Sparse slots and correlated assets/dates; paired diagnostics descriptive only. Probability and expected shortfall models are separate marginal estimators, not a joint distribution."]}
    try:
        if len(audit)!=len(slots) or any(x.get("joined",0)==0 for x in audit):raise ValueError("Incomplete Friday schedule")
        r["input_sha256"]=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        r["evaluation"]=evaluate(df,coherent=args.coherent,projection=args.projection,portfolio=args.portfolio,mixture=args.mixture)
    except Exception as exc:r["evaluation_error"]=str(exc)
    Path("uk-portfolio-mixture.json" if args.mixture else "uk-portfolio-dependence.json" if args.portfolio else "uk-risk-projection.json" if args.projection else "uk-coherent-exposure.json" if args.coherent else "uk-fixed-position-risk.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print(("UK_PORTFOLIO_MIXTURE=" if args.mixture else "UK_PORTFOLIO=" if args.portfolio else "UK_RISK_PROJECTION=" if args.projection else "UK_COHERENT=" if args.coherent else "UK_FIXED_RISK=")+json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
    if "evaluation_error" in r:raise SystemExit("Fixed-position risk benchmark blocked")
if __name__=="__main__":main()
