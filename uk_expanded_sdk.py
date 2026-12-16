"""Evaluate actual SDK inference on expanded retrospective sample.

Same eligible rows and chronology for SDK and direct reference models.
Intermediate commitments are new evaluations, not independently validated.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from contract_risk_sdk import ContractRiskModel,features,logit
from uk_fixed_position_risk import conditional_mean,targets
from uk_expanded_portfolio import schedule,split
from uk_retrospective_pilot import acquire_pilot
from paired_day_diagnostics import paired_day_diagnostics

LEVELS=(.25,.375,.5,.625,.75)

def evaluate(train,cal,test):
    from sklearn.linear_model import LogisticRegression,Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model=ContractRiskModel().fit(train,cal)
    X,C,T=[features(f,max_rows=100000) for f in (train,cal,test)]
    cap=test.capacity.to_numpy(float);days=test.date.to_numpy()
    result={}
    for q in LEVELS:
        e,s=targets(train.actual,train.capacity,q)
        ce,cs=targets(cal.actual,cal.capacity,q)
        te,ts=targets(test.actual,test.capacity,q)
        if len(np.unique(e))!=2 or len(np.unique(ce))!=2:raise ValueError("Missing event class")
        lin=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(X,e)
        ridge=make_pipeline(StandardScaler(),Ridge(alpha=10.)).fit(X,s)
        cp=conditional_mean(X.ratio,e,C.ratio);cv=conditional_mean(X.ratio,s,C.ratio)
        p=conditional_mean(X.ratio,e,T.ratio);v=conditional_mean(X.ratio,s,T.ratio)
        pred={}
        for name,a,b,c,d in [("empirical_direct",cp,cv,p,v),("linear_direct",lin.predict_proba(C)[:,1],ridge.predict(C),lin.predict_proba(T)[:,1],ridge.predict(T))]:
            adj=LogisticRegression(C=1.,max_iter=1000).fit(logit(a),ce)
            shift=float(np.mean(cs-np.maximum(b,0)))
            pred[name]=(np.clip(adj.predict_proba(logit(c))[:,1],1e-5,1-1e-5),np.maximum(np.maximum(d,0)+shift,0))
        pp=[];ss=[];flags=[]
        for i in range(0,len(test),1000):
            part=test.iloc[i:i+1000]
            # The input contains only the four public inference features.
            out=model.predict(part[["forecast","capacity","period","issue_lead_h"]],part.capacity.to_numpy()*q)
            pp.extend(out["probability_shortfall"]);ss.extend(out["expected_shortfall_mwh"]);flags.extend(out["outside_training_feature_range"])
        pred["sdk"]=(np.asarray(pp),np.asarray(ss)/(cap*.5))
        scores={};loss={}
        for name,(p,s) in pred.items():
            brier=(p-te)**2;mse=(s-ts)**2
            loss[name]=(brier,mse)
            scores[name]={"brier":float(brier.mean()),"normalized_expected_shortfall_mse":float(mse.mean()),
                          "mean_probability":float(p.mean()),"event_rate":float(te.mean()),
                          "mean_expected_shortfall_mwh":float(np.mean(s*cap*.5)),
                          "mean_observed_shortfall_mwh":float(np.mean(ts*cap*.5))}
        pairs={base:{k:paired_day_diagnostics(days,loss[base][j],loss["sdk"][j]) for j,k in enumerate(("brier","shortfall_mse"))} for base in ("empirical_direct","linear_direct")}
        result[str(q)]={"scores":scores,"paired":pairs,"outside_training_range_rows":int(sum(flags))}
    return result

def main():
    slots=schedule();df,audit=acquire_pilot(slots)
    report={"status":"expanded_sdk_retrospective_development","audit":audit,"joined_rows":len(df),
            "limitations":["Reuses inspected expanded portfolio dates; new target but not independent validation.",
            "Direct statistical references trained at every evaluated commitment; SDK trains only three anchors and reconciles moments.",
            "Same eligible input rows for all methods; rejected negative forecasts counted explicitly.",
            "Revised RF labels, sparse half-hours, no historical publication-vintage or commercial claim."]}
    try:
        if len(audit)!=len(slots) or any(x.get("joined",0)==0 or x["joined"]/max(x.get("forecast_keys",0),1)<.95 for x in audit):
            raise ValueError("Incomplete expanded schedule")
        digest=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        report["input_sha256"]=digest
        frozen=json.loads(Path("data/uk_expanded_portfolio_case.json").read_text())
        if digest!=frozen["input_sha256"]:raise ValueError("Input changed from archived expanded portfolio sample")
        parts=split(df)
        eligible=[f[(f.forecast>=0)&(f.issue_lead_h>0)].copy() for f in parts]
        report["eligibility"]={name:{"total":len(a),"eligible":len(b),"rejected":len(a)-len(b),"dates":int(b.date.nunique())} for name,a,b in zip(("train","cal","test"),parts,eligible)}
        if tuple(f.date.nunique() for f in eligible)!=(34,40,36):raise ValueError("Missing eligible dates")
        report["evaluation"]=evaluate(*eligible)
    except Exception as exc:report["evaluation_error"]=str(exc)
    Path("uk-expanded-sdk.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_EXPANDED_SDK="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if "evaluation_error" in report:raise SystemExit("Expanded SDK benchmark blocked")
if __name__=="__main__":main()
