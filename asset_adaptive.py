"""Adaptive asset scenario calibration with a conservative observation embargo.

Development only: Hornsea 1, previously inspected February–May 2024.
Frozen median models; only eligible historical residual trajectories change.
Compare rolling and fixed libraries for both conventional and ML forecasts.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from heft_audit import acquire,RECORD
from heft_wind import load,TRAIN_END,VALID_START,TEST_START,END
from asset_scenarios import CAP,CONTRACTS,complete_days,scores
from temporal_risk import crps
LAG_DAYS=7
WINDOW_DAYS=28
MIN_BLOCKS=12

def eligible_blocks(history,target,rolling=True):
    """Select complete days ending at least seven days before target midnight."""
    target=pd.Timestamp(target)
    cutoff=target-pd.Timedelta(days=LAG_DAYS)
    days=[]
    for d,r in history:
        d=pd.Timestamp(d)
        r=np.asarray(r,float)
        if d+pd.Timedelta(days=1)>cutoff:continue
        if not rolling and d+pd.Timedelta(days=1)>TEST_START-pd.Timedelta(days=LAG_DAYS):continue
        if r.shape!=(48,) or not np.isfinite(r).all():raise ValueError("Invalid residual day")
        days.append((d,r))
    days.sort(key=lambda v:v[0])
    if len({d for d,_ in days})!=len(days):raise ValueError("Duplicate residual day")
    if rolling:days=days[-WINDOW_DAYS:]
    if len(days)<MIN_BLOCKS:raise ValueError("Insufficient eligible residual days")
    return np.array([r for _,r in days])

def simulate(median,blocks):
    median=np.asarray(median,float);blocks=np.asarray(blocks,float)
    if median.shape!=(48,) or blocks.ndim!=2 or blocks.shape[1]!=48 or len(blocks)<MIN_BLOCKS or not np.isfinite(median).all() or not np.isfinite(blocks).all():raise ValueError("Invalid simulation inputs")
    return np.clip(median+blocks,0,CAP)

def interval_score(s,y):
    lo,hi=np.quantile(s,[.1,.9])
    return float(hi-lo+10*max(lo-y,0)+10*max(y-hi,0))

def evaluate(df):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.isotonic import IsotonicRegression
    train=df[df.dtm<TRAIN_END].reset_index(drop=True)
    cal=df[(df.dtm>=VALID_START)&(df.dtm<TEST_START)].reset_index(drop=True)
    test=df[(df.dtm>=TEST_START)&(df.dtm<END)].reset_index(drop=True)
    if len(train)<3000 or len(cal)<720 or len(test)<3500:raise ValueError("Insufficient data")
    cols=[f"x{i}" for i in range(6)]
    curve=IsotonicRegression(y_min=0,y_max=CAP,out_of_bounds="clip").fit(train.x1,train.Wind_MW)
    model=HistGradientBoostingRegressor(loss="quantile",quantile=.5,max_iter=120,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
    model.fit(train[cols],train.Wind_MW.to_numpy()-curve.predict(train.x1))
    def median(part,name):
        p=curve.predict(part.x1)
        return np.clip(p+model.predict(part[cols]) if name=="hybrid" else p,0,CAP)
    results={};daily={}
    for name in ("conventional","hybrid"):
        cm,tm=median(cal,name),median(test,name)
        cy,ty=cal.Wind_MW.to_numpy(),test.Wind_MW.to_numpy()
        history=[(cal.iloc[ix[0]].dtm.normalize(),cy[ix]-cm[ix]) for ix in complete_days(cal)]
        records={m:[] for m in ("fixed","rolling")}
        for ix in complete_days(test):
            day=test.iloc[ix[0]].dtm.normalize()
            for kind in records:
                b=eligible_blocks(history,day,rolling=(kind=="rolling"))
                paths=simulate(tm[ix],b);y=ty[ix]
                row={"date":str(day.date()),"library_days":len(b),**scores(paths,y)}
                row["daily_energy_interval_score_mwh"]=interval_score(paths.sum(axis=1)*.5,y.sum()*.5)
                for mw in CONTRACTS:
                    row[f"shortfall_{int(mw)}MW_interval_score_mwh"]=interval_score(np.maximum(mw-paths,0).sum(axis=1)*.5,np.maximum(mw-y,0).sum()*.5)
                records[kind].append(row)
            # Store only after evaluation. Future iterations filter by embargo.
            history.append((day,ty[ix]-tm[ix]))
        for kind,rec in records.items():
            if len(rec)<75:raise ValueError("Insufficient complete days")
            key=name+"_"+kind
            results[key]={k:float(np.mean([r[k] for r in rec])) for k in rec[0] if k!="date"}
            daily[key]=rec
    return {"status":"post_holdout_asset_adaptive_calibration","asset":"Hornsea 1","source":RECORD,
        "days":len(complete_days(test)),"train_rows":len(train),"observation_lag_days_after_day_end":LAG_DAYS,
        "rolling_max_days":WINDOW_DAYS,"scores":results,"daily":daily,
        "limitations":["Previously inspected February–May 2024 data, developmental comparison only.",
        "Seven-day lag after observation day end is an assumption; archived observation revision and availability dates unverified.",
        "Frozen median models, empirical residual blocks; no guaranteed coverage or calibrated extreme-tail estimates.",
        "Only one UK offshore wind farm, no asset-specific German validation or financial/contract recommendation."]}

def main():
    df=load(acquire(Path("heft-data")));r=evaluate(df)
    r["input_sha256"]=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    Path("asset-adaptive-report.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("ASSET_ADAPTIVE="+json.dumps({k:v for k,v in r.items() if k!="daily"},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
