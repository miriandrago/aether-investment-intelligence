"""Development-only daily wind scenario evaluation.

Resample whole standardized residual days from the calibration period, then
apply them to conditional median and asymmetric scale for a target day.
No IID hour assumption, no guaranteed joint or financial calibration.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from aether import SMARD,timestamp,iso
from weather_risk import START,HOUR,weather_archive,joined_rows,split
from confirmatory_weather import REQUESTS,TEST_START,TEST_END
from train_wind_model import train_export
from wind_inference import FILES

def full_days(rows):
    groups={}
    for i,r in enumerate(rows):
        t=r[0]; groups.setdefault(t//(24*HOUR),[]).append(i)
    return [np.array(idx) for day,idx in sorted(groups.items()) if len(idx)==24 and all(rows[i][0]==day*24*HOUR+j*HOUR for j,i in enumerate(idx))]

def scales(q):
    q=np.asarray(q,dtype=float)
    if q.ndim!=2 or q.shape[1]!=4 or not np.isfinite(q).all() or np.any(q<0) or np.any(np.diff(q,axis=1)<0):
        raise ValueError("Invalid quantile array")
    # Minimum scale avoids exploding normalized residuals near zero generation.
    return np.maximum(q[:,2]-q[:,0],100.),np.maximum(q[:,3]-q[:,2],100.)

def residual_library(rows,q,conditional=True):
    y=np.array([r[2] for r in rows]); q=np.asarray(q)
    lo,hi=scales(q)
    residual=y-q[:,2]
    z=residual/np.where(residual<0,lo,hi) if conditional else residual
    blocks=np.array([z[ix] for ix in full_days(rows)])
    if len(blocks)<28: raise ValueError("Require at least 28 complete calibration days")
    return blocks

def paths(q,blocks,conditional=True):
    q=np.asarray(q);lo,hi=scales(q); blocks=np.asarray(blocks,dtype=float)
    if q.shape!=(24,4) or blocks.ndim!=2 or blocks.shape[1]!=24 or not np.isfinite(blocks).all():
        raise ValueError("Require a 24-hour target and finite residual blocks")
    d=blocks*np.where(blocks<0,lo,hi) if conditional else blocks
    return np.maximum(0.,q[:,2]+d)

def crps(samples,actual):
    s=np.sort(np.asarray(samples,dtype=float));n=len(s)
    if not n: raise ValueError("Empty scenario sample")
    return float(np.mean(abs(s-actual))-np.dot(2*np.arange(1,n+1)-n-1,s)/(n*n))

def energy_score(s,y):
    s=np.asarray(s);y=np.asarray(y)
    return float(np.linalg.norm(s-y,axis=1).mean()-.5*np.linalg.norm(s[:,None,:]-s[None,:,:],axis=2).mean())

def score_days(rows,q,blocks,conditional):
    vals=[]
    for ix in full_days(rows):
        y=np.array([rows[i][2] for i in ix])
        s=paths(q[ix],blocks,conditional)
        sums=s.sum(axis=1);actual=float(y.sum())
        lo,hi=np.quantile(sums,[.1,.9])
        ramp=s[:,1:]-s[:,:-1];yr=y[1:]-y[:-1]
        vals.append({"date":iso(rows[ix[0]][0])[:10],"daily_energy_crps_mwh":crps(sums,actual),
            "daily_energy_coverage":float(lo<=actual<=hi),"daily_energy_interval_width_mwh":float(hi-lo),
            "hourly_crps_mwh":float(np.mean([crps(s[:,j],y[j]) for j in range(24)])),
            "trajectory_energy_score":energy_score(s,y),"ramp_crps_mwh":float(np.mean([crps(ramp[:,j],yr[j]) for j in range(23)]))})
    if len(vals)<80: raise ValueError("Insufficient test days")
    return {"days":len(vals),**{k:float(np.mean([v[k] for v in vals])) for k in vals[0] if k!="date"}}

def main():
    from xgboost import XGBRegressor
    w,urls=weather_archive(windows=REQUESTS)
    sm=SMARD(timestamp(START),timestamp(TEST_END))
    rows=joined_rows(w,sm.series("onshore"),sm.series("wind_forecast_on"))
    _,cal,test=split(rows,24,TEST_START,TEST_END)
    manifest=train_export(rows,Path("wind-model"))
    def hybrid(part):
        x=np.array([r[1]+[r[3]] for r in part]);p=[]
        for f in FILES:
            m=XGBRegressor(n_jobs=2);m.load_model(Path("wind-model")/f);p.append(np.maximum(0,x[:,-1]+m.predict(x)))
        return np.sort(np.column_stack(p),axis=1)
    residual=np.quantile([r[2]-r[3] for r in cal],[.1,.2,.5,.9])
    baseline=lambda part:np.maximum(0,np.array([r[3] for r in part])[:,None]+residual)
    qc,qt=hybrid(cal),hybrid(test)
    bc,bt=baseline(cal),baseline(test)
    h=residual_library(cal,qc); b=residual_library(cal,bc,False)
    # Same conditional medians, but raw residual blocks: ablation isolates scaling.
    u=residual_library(cal,qc,False)
    result={"status":"development_temporal_scenarios","calibration_days":len(h),"period":"October–December 2025",
        "conditional_scaled_blocks":score_days(test,qt,h,True),"conditional_unscaled_blocks":score_days(test,qt,u,False),
        "conventional_unscaled_blocks":score_days(test,bt,b,False),"input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
        "model_training_sha256":manifest["input_sha256"],
        "limitations":["Previously inspected test quarter; development comparison only.","Empirical whole-day residual blocks from May–June 2025 preserve within-day rank/dependence patterns, not cross-day dependence.",
        "Conditional scaling is heuristic; no calibrated joint probability or financial VaR claim.","No asset-level validation; national forecast vintage unverified."]}
    Path("temporal-risk-report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("TEMPORAL_RISK="+json.dumps(result,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
