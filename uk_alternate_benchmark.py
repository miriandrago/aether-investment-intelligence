"""UK follow-up: stronger conditional quantile baseline on alternate dates.

First and third Wednesdays of Jan-Oct, same two delivery slots. Fit and
calibrate on earlier alternate dates; no reused pilot test dates. This is
a follow-up retrospective comparison, not a prospective operational test.
"""
import datetime as dt
import hashlib,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from uk_retrospective_pilot import acquire_pilot,split_months
from paired_day_diagnostics import paired_day_diagnostics

QS=(.1,.5,.9)
EDGES=np.array([.1,.3,.5,.7,.9])

def schedule():
    return [(dt.date(2025,m,d).isoformat(),p) for m in range(1,11)
            for d in range(1,22) if dt.date(2025,m,d).weekday()==2 and (d<=7 or d>=15)
            for p in (13,37)]

def conditional_quantiles(ratio,residual,target,min_count=100):
    ratio=np.asarray(ratio,float);residual=np.asarray(residual,float);target=np.asarray(target,float)
    if ratio.shape!=residual.shape or ratio.ndim!=1 or target.ndim!=1 or len(ratio)<min_count or not all(np.isfinite(x).all() for x in (ratio,residual,target)):
        raise ValueError("Invalid conditional baseline input")
    bins=np.digitize(ratio,EDGES);out=[]
    for b in np.digitize(target,EDGES):
        # Expand symmetrically to adjacent bins if support is sparse.
        radius=0
        while np.sum(abs(bins-b)<=radius)<min_count:radius+=1
        out.append(np.quantile(residual[abs(bins-b)<=radius],QS))
    return np.asarray(out)

def expand(cal,test,cy,cc,tc):
    scores=np.maximum.reduce([(cal[:,0]-cy)/cc,(cy-cal[:,2])/cc,np.zeros(len(cy))])
    k=math.ceil((len(scores)+1)*.8)
    if k>len(scores):raise ValueError("Insufficient calibration")
    q=float(np.sort(scores)[k-1]);out=test.copy()
    out[:,0]-=q*tc;out[:,2]+=q*tc
    return out,q

def official_center(x,pred):
    # Retain learned endpoints, but ensure interval contains official point.
    return np.column_stack([np.minimum(x[:,0],pred),pred,np.maximum(x[:,2],pred)])

def evaluate(df, decision=False, sensitivity=False, cashflow=False):
    from sklearn.ensemble import HistGradientBoostingRegressor
    d=df.copy();d["month"]=pd.to_datetime(d.date).dt.month
    d["ratio"]=d.forecast/d.capacity;d["logcap"]=np.log1p(d.capacity)
    d["residual"]=(d.actual-d.forecast)/d.capacity
    train,cal,test=split_months(d,True)
    if tuple(x.date.nunique() for x in (train,cal,test))!=(8,6,6):raise ValueError("Need all 20 alternate dates")
    cols=["ratio","logcap","period","issue_lead_h"]
    models=[]
    for q in QS:
        model=HistGradientBoostingRegressor(loss="quantile",quantile=q,max_iter=100,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
        models.append(model.fit(train[cols],train.residual))
    def physical(f,q):
        return f.forecast.to_numpy()[:,None]+f.capacity.to_numpy()[:,None]*np.sort(q,axis=1)
    def methods(f):
        global_q=np.tile(np.quantile(train.residual,QS),(len(f),1))
        local_q=conditional_quantiles(train.ratio,train.residual,f.ratio)
        ml_q=np.column_stack([m.predict(f[cols]) for m in models])
        a,b,c=[physical(f,q) for q in (global_q,local_q,ml_q)]
        return {"pooled":a,"conditional":b,"ml":c,
                "conditional_official_center":official_center(b,f.forecast.to_numpy()),
                "ml_official_center":official_center(c,f.forecast.to_numpy())}
    ca,te=methods(cal),methods(test)
    y=test.actual.to_numpy();cap=test.capacity.to_numpy();pred=test.forecast.to_numpy()
    cy=cal.actual.to_numpy();cc=cal.capacity.to_numpy()
    def loss(x):
        lo,_,hi=x.T
        return hi-lo+10*(np.maximum(lo-y,0)+np.maximum(y-hi,0))
    def metrics(x):
        lo,med,hi=x.T
        return {"mae_mw":float(np.mean(abs(med-y))),"normalized_mae":float(np.mean(abs(med-y)/cap)),
                "coverage":float(np.mean((y>=lo)&(y<=hi))),"lower_miss":float(np.mean(y<lo)),"upper_miss":float(np.mean(y>hi)),
                "width_mw":float(np.mean(hi-lo)),"interval_score_mw":float(np.mean(loss(x)))}
    adjusted={};scores={}
    for key in te:
        adjusted[key],q=expand(ca[key],te[key],cy,cc,cap)
        scores[key]={"raw":metrics(te[key]),"calibrated":metrics(adjusted[key]),"expansion":q}
    pairs={}
    for base,candidate in [("pooled","ml"),("conditional","ml"),("conditional_official_center","ml_official_center")]:
        pairs[candidate+"_vs_"+base]=paired_day_diagnostics(test.date.to_numpy(),loss(adjusted[base]),loss(adjusted[candidate]))
    result={"train_rows":len(train),"calibration_rows":len(cal),"test_rows":len(test),"test_units":int(test.unit.nunique()),"test_dates":sorted(test.date.unique().tolist()),
            "official_mae_mw":float(np.mean(abs(pred-y))),"methods":scores,"paired_interval_diagnostics":pairs}
    if decision:
        from energy_commitment_loss import compare_decisions
        result["illustrative_decisions"]=compare_decisions(adjusted,y,pred,test.date.to_numpy())
    if sensitivity:
        from uk_cost_sensitivity import evaluate_sensitivity
        result["cost_sensitivity"]=evaluate_sensitivity(train,cal,test,cols)
    if cashflow:
        from uk_cashflow_scenarios import evaluate_cashflow
        price_report=json.loads(Path("data/uk_price_audit_case.json").read_text())
        result["illustrative_cashflow"]=evaluate_cashflow(test,adjusted,price_report)
    return result

def main():
    import argparse
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--decision",action="store_true")
    mode.add_argument("--sensitivity",action="store_true")
    mode.add_argument("--cashflow",action="store_true")
    args=parser.parse_args()
    slots=schedule();df,audit=acquire_pilot(slots)
    r={"status":"alternate_dates_retrospective_followup","scheduled_slots":len(slots),"joined_rows":len(df),"audit":audit,
       "limitations":["Protocol designed after prior pilot results; dates disjoint, assets and months overlap.","RF outcomes revised; no historical observation availability or operational claim.","Sparse delivery slots, six evaluation days; no statistical significance, financial result or commercial license clearance.","Conditional residual bins fixed before evaluation; all methods use the same rows and calibration dates."]}
    try:
        if len(audit)!=40 or any(x.get("joined",0)==0 for x in audit):raise ValueError("Incomplete alternate date schedule")
        r["input_sha256"]=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        r["evaluation"]=evaluate(df,decision=args.decision,sensitivity=args.sensitivity,cashflow=args.cashflow)
    except Exception as exc:r["evaluation_error"]=str(exc)
    Path("uk-cashflow-scenarios.json" if args.cashflow else "uk-cost-sensitivity.json" if args.sensitivity else "uk-commitment-proxy.json" if args.decision else "uk-alternate-benchmark.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print(("UK_CASHFLOW=" if args.cashflow else "UK_COST_SENSITIVITY=" if args.sensitivity else "UK_COMMITMENT_PROXY=" if args.decision else "UK_ALTERNATE=")+json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
    if "evaluation_error" in r:raise SystemExit("Alternate benchmark blocked")
if __name__=="__main__":main()
