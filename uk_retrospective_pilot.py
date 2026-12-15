"""Fixed sparse 2025 UK retrospective RF pilot; not an operational backtest.

Second and fourth Wednesdays, periods 13 and 37, every month.
Jan-Jun train; Jul-Sep calibration; Oct-Dec held-out pilot.
No final/revised observation used as a contemporaneous feature.
Raw meter rows are never uploaded or committed by this script.
"""
import collections, datetime as dt, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from paired_day_diagnostics import paired_day_diagnostics
from uk_source_audit import get_json, timestamp, start_time, NESO, ELEXON, RESOURCE, UK, UTC

PERIODS=(13,37)

def schedule():
    return [(d.isoformat(),p) for month in range(1,13)
            for d in (dt.date(2025,month,day) for day in range(8,29) if dt.date(2025,month,day).weekday()==2 and (day<=14 or day>=22))
            for p in PERIODS]

def join(forecasts, actual, date, period):
    start=start_time(date,period)
    cutoff=dt.datetime.combine(dt.date.fromisoformat(date)-dt.timedelta(days=1),dt.time(12),UK).astimezone(UTC)
    fc=collections.defaultdict(list); ac=collections.defaultdict(list); counts=collections.Counter()
    for r in forecasts:
        if not r.get("Generator_Name") or not r.get("Timestamp"):counts["invalid_forecast_key"]+=1;continue
        issued=timestamp(r["Timestamp"],UK)
        if issued>cutoff or timestamp(r["Datetime"],UTC)!=start:counts["forecast_outside_cutoff_or_slot"]+=1;continue
        fc[r["Generator_Name"]].append((issued,r))
    for r in actual:
        key=r.get("nationalGridBmUnitId")
        if key in fc and r.get("settlementRunType")=="RF" and r.get("halfHourEndTime") and timestamp(r["halfHourEndTime"],UTC)==start+dt.timedelta(minutes=30):
            ac[key].append(r)
    rows=[]
    for key,options in sorted(fc.items()):
        counts["forecast_keys"]+=1
        latest=max(x[0] for x in options)
        candidates=[r for t,r in options if t==latest]
        if len(candidates)!=1:counts["duplicate_latest_forecast"]+=1;continue
        if len(ac[key])!=1:counts["missing_or_duplicate_rf"]+=1;continue
        f=candidates[0]; a=ac[key][0]
        try:
            capacity=float(f["Capacity"]);pred=float(f["Wind_Forecast"]);obs=2*float(a["quantity"])
            if capacity<=0 or not all(math.isfinite(x) for x in (capacity,pred,obs)):raise ValueError()
        except (KeyError,TypeError,ValueError):counts["invalid_numeric"]+=1;continue
        counts["negative_meter"]+=int(obs<0)
        counts["above_operational_capacity"]+=int(obs>capacity)
        counts["negative_forecast"]+=int(pred<0)
        rows.append({"date":date,"period":period,"unit":key,"capacity":capacity,"forecast":pred,"actual":obs,
                     "issue_lead_h":(start-latest).total_seconds()/3600,"region":str(f.get("Region") or "unknown")})
    counts["joined"]=len(rows)
    return rows,dict(counts)

def acquire_pilot(slots=None):
    rows=[]; audit=[]
    for date,period in (schedule() if slots is None else slots):
        try:
            f=get_json(NESO,{"resource_id":RESOURCE,"filters":json.dumps({"Date":date,"Settlement_Period":period}),"limit":1000})
            if not f.get("success"):raise ValueError("NESO request unsuccessful")
            result=f["result"]; forecasts=result["records"]
            if result.get("total",len(forecasts))>len(forecasts):raise ValueError("Truncated forecasts")
            actual=get_json(ELEXON,{"settlementDate":date,"settlementPeriod":period,"settlementRunType":"RF","format":"json"})["data"]
            rr,counts=join(forecasts,actual,date,period)
            rows.extend(rr);audit.append({"date":date,"period":period,**counts})
        except Exception as exc:
            audit.append({"date":date,"period":period,"error":str(exc)})
        print("UK_PILOT_SLOT="+json.dumps(audit[-1]),flush=True)
    return pd.DataFrame(rows),audit

def split_months(d, revised=False):
    if revised:
        return d[d.month<=4],d[d.month.between(5,7)],d[d.month.between(8,10)]
    return d[d.month<=6],d[d.month.between(7,9)],d[d.month>=10]

def evaluate(df, revised=False):
    from sklearn.ensemble import HistGradientBoostingRegressor
    d=df.copy();d["month"]=pd.to_datetime(d.date).dt.month
    d["ratio"]=d.forecast/d.capacity
    d["logcap"]=np.log1p(d.capacity)
    d["residual"]=(d.actual-d.forecast)/d.capacity
    train,cal,test=split_months(d,revised)
    if revised and tuple(x.date.nunique() for x in (train,cal,test))!=(8,6,6):raise ValueError("Revised split requires all 20 scheduled dates")
    if min(train.date.nunique(),cal.date.nunique(),test.date.nunique())<4:raise ValueError("Insufficient distinct days in a fixed split")
    # Identical paired rows for all methods; no residual features from test.
    cols=["ratio","logcap","period","issue_lead_h"]
    predictions={}
    qs=(.1,.5,.9)
    for q in qs:
        model=HistGradientBoostingRegressor(loss="quantile",quantile=q,max_iter=100,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
        model.fit(train[cols],train.residual)
        predictions[q]=(model.predict(cal[cols]),model.predict(test[cols]))
    def sorted_intervals(frame,part):
        return np.sort(np.column_stack([predictions[q][part] for q in qs]),axis=1)*frame.capacity.to_numpy()[:,None]+frame.forecast.to_numpy()[:,None]
    y=test.actual.to_numpy(); pred=test.forecast.to_numpy(); cap=test.capacity.to_numpy()
    residual_q=np.quantile(train.residual,qs)
    conv=pred[:,None]+cap[:,None]*residual_q
    ml=sorted_intervals(test,1); mlcal=sorted_intervals(cal,0)
    # Static nonnegative conformal expansion on a disjoint earlier period.
    # Retrospective labels may not yet have existed at historical decision time.
    cy=cal.actual.to_numpy(); cc=cal.capacity.to_numpy()
    s=np.maximum.reduce([(mlcal[:,0]-cy)/cc,(cy-mlcal[:,2])/cc,np.zeros(len(cy))])
    rank=math.ceil(.8*(len(s)+1)); adj=float(np.sort(s)[min(rank,len(s))-1])
    calibrated=ml.copy();calibrated[:,0]-=adj*cap;calibrated[:,2]+=adj*cap
    cv=cal.forecast.to_numpy()[:,None]+cc[:,None]*residual_q
    cs=np.maximum.reduce([(cv[:,0]-cy)/cc,(cy-cv[:,2])/cc,np.zeros(len(cy))])
    cadj=float(np.sort(cs)[min(rank,len(cs))-1])
    convcal=conv.copy();convcal[:,0]-=cadj*cap;convcal[:,2]+=cadj*cap
    def metrics(x):
        lo,med,hi=x.T
        return {"mae_mw":float(np.mean(abs(med-y))),"capacity_normalized_mae":float(np.mean(abs(med-y)/cap)),
            "coverage":float(np.mean((y>=lo)&(y<=hi))),"lower_miss":float(np.mean(y<lo)),"upper_miss":float(np.mean(y>hi)),
            "width_mw":float(np.mean(hi-lo)),"interval_score_mw":float(np.mean(hi-lo+10*(np.maximum(lo-y,0)+np.maximum(y-hi,0))))}
    def interval_loss(x):
        lo,_,hi=x.T
        return hi-lo+10*(np.maximum(lo-y,0)+np.maximum(y-hi,0))
    day=test.date.to_numpy()
    paired={
        "ml_mae_vs_official":paired_day_diagnostics(day,abs(pred-y),abs(ml[:,1]-y)),
        "ml_mae_vs_conventional":paired_day_diagnostics(day,abs(conv[:,1]-y),abs(ml[:,1]-y)),
        "ml_calibrated_interval_vs_conventional":paired_day_diagnostics(day,interval_loss(convcal),interval_loss(calibrated)),
    }
    return {"paired_day_diagnostics":paired,"train_rows":len(train),"calibration_rows":len(cal),"test_rows":len(test),
        "train_days":train.date.nunique().item() if hasattr(train.date.nunique(),"item") else train.date.nunique(),
        "calibration_days":int(cal.date.nunique()),"test_days":int(test.date.nunique()),"test_units":int(test.unit.nunique()),
        "official_forecast":{"mae_mw":float(np.mean(abs(pred-y))),"capacity_normalized_mae":float(np.mean(abs(pred-y)/cap))},
        "conventional_residual":metrics(conv),"conventional_calibrated":metrics(convcal),"ml_residual":metrics(ml),"ml_calibrated":metrics(calibrated),
        "calibration_expansion_ratio":adj,"conventional_calibration_expansion_ratio":cadj}

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--rf-jan-oct',action='store_true')
    args=parser.parse_args()
    slots=[(d,p) for d,p in schedule() if d<'2025-11-01'] if args.rf_jan_oct else schedule()
    df,audit=acquire_pilot(slots)
    r={"status":"revised_availability_selected_retrospective_pilot" if args.rf_jan_oct else "sparse_retrospective_pilot","scheduled_slots":len(slots),"audit":audit,"joined_rows":len(df),
       "limitations":["Only two selected half-hour slots on two Wednesdays per month; not continuous or representative of all hours.",
       "RF revised outcome labels used retrospectively for training/calibration; availability not established at historical decisions.",
       "Net signed metered volume retained; operational capacity not physical bound. No verified equivalence between operational forecast and settlement metering.",
       "No commercial rights clearance, economic result, guaranteed coverage or production claim. No raw observations uploaded."]}
    if args.rf_jan_oct:
        r['split']={'train':'Jan-Apr','calibration':'May-Jul','test':'Aug-Oct'}
        r['limitations'].append('Protocol revised after observing RF availability, before any pilot performance results. Not an untouched confirmatory protocol. All 40 scheduled slots required.')
    try:
        if not len(df):raise ValueError("No matched data")
        if args.rf_jan_oct and (len(audit)!=40 or any(x.get('joined',0)==0 for x in audit)):raise ValueError('Incomplete revised schedule')
        r["input_sha256"]=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        r["evaluation"]=evaluate(df,revised=args.rf_jan_oct)
    except Exception as exc:r["evaluation_error"]=str(exc)
    Path("uk-retrospective-jan-oct.json" if args.rf_jan_oct else "uk-retrospective-pilot.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("UK_RETRO_PILOT="+json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
    if "evaluation_error" in r:raise SystemExit("Pilot evaluation failed")
if __name__=="__main__":main()
