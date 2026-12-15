"""Asset-level daily energy and physical shortfall scenarios for Hornsea 1.

Previously inspected HEFTcom24 period: development, not independent validation.
Only archived previous-day NWP features. No target prices or generation inputs.
Compare power-curve residual blocks, direct ML, and power-curve residual ML.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from heft_wind import load,LEVELS,CAPACITY_MW,TRAIN_END,VALID_START,TEST_START,END
from heft_audit import acquire,RECORD
from temporal_risk import crps,energy_score
CAP=CAPACITY_MW
CONTRACTS=(300.,600.,900.)

def complete_days(df):
    groups=df.groupby(df.dtm.dt.normalize(),sort=True).indices
    return [np.asarray(ix) for d,ix in groups.items() if len(ix)==48 and
        all(df.iloc[i].dtm==d+__import__("pandas").Timedelta(minutes=30*j) for j,i in enumerate(ix))]

def library(df,q,scaled):
    q=np.asarray(q,float)
    if q.shape!=(len(df),4) or not np.isfinite(q).all() or np.any(np.diff(q,axis=1)<0):
        raise ValueError("Invalid calibration quantiles")
    r=df.Wind_MW.to_numpy()-q[:,2]
    if scaled:r=r/np.where(r<0,np.maximum(q[:,2]-q[:,0],30.),np.maximum(q[:,3]-q[:,2],30.))
    blocks=np.array([r[ix] for ix in complete_days(df)])
    if blocks.ndim!=2 or len(blocks)<15 or not np.isfinite(blocks).all():raise ValueError("Insufficient complete calibration days")
    return blocks

def trajectories(q,blocks,scaled):
    q=np.asarray(q,float);b=np.asarray(blocks,float)
    if q.shape!=(48,4) or b.ndim!=2 or b.shape[1]!=48 or not np.isfinite(b).all() or not np.isfinite(q).all() or np.any(np.diff(q,axis=1)<0):
        raise ValueError("Invalid asset paths")
    e=b*np.where(b<0,np.maximum(q[:,2]-q[:,0],30.),np.maximum(q[:,3]-q[:,2],30.)) if scaled else b
    return np.clip(q[:,2]+e,0,CAP)

def scores(s,y):
    def measure(v,a):
        lo,hi=np.quantile(v,[.1,.9])
        return {"crps":crps(v,a),"coverage":float(lo<=a<=hi),"width":float(hi-lo)}
    out={"daily_energy_"+k:v for k,v in measure(s.sum(axis=1)*.5,float(y.sum()*.5)).items()}
    out["trajectory_energy_score_mw"]=energy_score(s,y)
    out["half_hour_crps_mw"]=float(np.mean([crps(s[:,j],y[j]) for j in range(48)]))
    out["ramp_crps_mw"]=float(np.mean([crps(s[:,j+1]-s[:,j],y[j+1]-y[j]) for j in range(47)]))
    for c in CONTRACTS:
        v=np.maximum(c-s,0).sum(axis=1)*.5;a=float(np.maximum(c-y,0).sum()*.5)
        out.update({f"shortfall_{int(c)}MW_"+k:w for k,w in measure(v,a).items()})
    return out

def evaluate(df):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.isotonic import IsotonicRegression
    train=df[df.dtm<TRAIN_END].reset_index(drop=True)
    cal=df[(df.dtm>=VALID_START)&(df.dtm<TEST_START)].reset_index(drop=True)
    test=df[(df.dtm>=TEST_START)&(df.dtm<END)].reset_index(drop=True)
    if len(train)<3000 or len(cal)<720 or len(test)<3500:raise ValueError("Insufficient data")
    cols=[f"x{i}" for i in range(6)]
    y=lambda p:p.Wind_MW.to_numpy()
    curve=IsotonicRegression(y_min=0,y_max=CAP,out_of_bounds="clip").fit(train.x1,y(train))
    def power(p):return curve.predict(p.x1)
    def clip(q):return np.sort(np.clip(q,0,CAP),axis=1)
    resid=np.quantile(y(cal)-power(cal),LEVELS)
    def conventional(p):return clip(power(p)[:,None]+resid)
    def fit(residual):
        target=y(train)-power(train) if residual else y(train)
        models=[]
        for q in LEVELS:
            m=HistGradientBoostingRegressor(loss="quantile",quantile=q,max_iter=120,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
            m.fit(train[cols],target);models.append(m)
        def predict(p):
            q=np.column_stack([m.predict(p[cols]) for m in models])
            return clip(q+power(p)[:,None] if residual else q)
        return predict
    direct,residual=fit(False),fit(True)
    predictors={"power_curve_blocks":(conventional,False),"direct_ml_scaled":(direct,True),
        "residual_ml_scaled":(residual,True),"residual_ml_unscaled":(residual,False)}
    result={};daily={}
    for name,(fn,scaled) in predictors.items():
        blocks=library(cal,fn(cal),scaled);q=fn(test);records=[]
        for ix in complete_days(test):
            s=trajectories(q[ix],blocks,scaled)
            records.append({"date":str(test.iloc[ix[0]].dtm.date()),**scores(s,y(test)[ix])})
        if len(records)<75:raise ValueError("Insufficient complete test days")
        result[name]={k:float(np.mean([r[k] for r in records])) for k in records[0] if k!="date"}
        daily[name]=records
    return {"status":"post_holdout_asset_scenario_development","source":RECORD,"asset":"Hornsea 1","capacity_mw":CAP,
        "train_rows":len(train),"calibration_days":len(complete_days(cal)),"test_days":len(complete_days(test)),
        "scores":result,"daily":daily,"limitations":["Previously inspected 2024 period; no independent confirmation.",
            "One offshore wind farm in GB, no German asset-level evidence. Cap fixed at 1200 MW.",
            "Archived forecasts with prior-day 00 UTC reference; actual delivery latency unverified.",
            "Whole-day calibration residuals preserve empirical temporal dependence; 21-day calibration sample is small and seasonal.",
            "Physical contract shortfall is energy exposure, not a financial loss or balancing obligation. No trading or revenue claims."]}

def main():
    df=load(acquire(Path("heft-data")))
    r=evaluate(df)
    r["input_sha256"]=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    Path("asset-scenario-report.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("ASSET_SCENARIOS="+json.dumps({k:v for k,v in r.items() if k!="daily"},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
