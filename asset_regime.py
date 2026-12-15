"""Regime-conditioned adaptive wind-farm scenarios.

Development only on the previously inspected Hornsea 1 sample. Match past
forecast weather regimes, not realized target generation. Preserve whole-day
residual trajectories and retain a uniform weight floor.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from heft_audit import acquire,RECORD
from heft_wind import load,TRAIN_END,VALID_START,TEST_START,END
from asset_scenarios import CAP,CONTRACTS,complete_days
from asset_adaptive import LAG_DAYS,WINDOW_DAYS,MIN_BLOCKS,simulate

def descriptor(part):
    w=part.x1.to_numpy()
    if len(w)!=48:raise ValueError("Require 48 forecast periods")
    d=np.array([w.mean(),w.std(),np.mean(abs(np.diff(w))),part.x2.mean(),part.x3.mean(),part.x4.mean()])
    if not np.isfinite(d).all():raise ValueError("Invalid forecast descriptor")
    return d

def regime_weights(descriptors,target,scale):
    h=np.asarray(descriptors,float);t=np.asarray(target,float);s=np.asarray(scale,float)
    if h.ndim!=2 or len(h)<MIN_BLOCKS or h.shape[1:]!=t.shape or s.shape!=t.shape or not all(np.isfinite(v).all() for v in (h,t,s)) or np.any(s<=0):
        raise ValueError("Invalid weather descriptors")
    dist=np.mean(((h-t)/s)**2,axis=1)
    # Bandwidth determined from eligible weather only. Half uniform keeps
    # support across regimes, reducing overconfidence from a small library.
    bandwidth=max(float(np.median(dist)),1e-6)
    k=np.exp(-(dist-dist.min())/(2*bandwidth));k/=k.sum()
    return .5/len(h)+.5*k

def eligible(history,day):
    cutoff=pd.Timestamp(day)-pd.Timedelta(days=LAG_DAYS)
    h=sorted([v for v in history if v[0]+pd.Timedelta(days=1)<=cutoff],key=lambda v:v[0])[-WINDOW_DAYS:]
    if len(h)<MIN_BLOCKS or len({v[0] for v in h})!=len(h):raise ValueError("Insufficient or duplicate eligible days")
    return np.array([v[1] for v in h]),np.array([v[2] for v in h])

def weighted_score(values,actual,weights):
    v=np.asarray(values,float);w=np.asarray(weights,float)
    if v.ndim!=1 or w.shape!=v.shape or not len(v) or not np.isfinite(v).all() or not np.isfinite(actual) or not np.isfinite(w).all() or np.any(w<0) or not np.isclose(w.sum(),1):
        raise ValueError("Invalid weighted distribution")
    # Weighted empirical CRPS and interpolated midpoint quantiles. The same
    # quantile definition applies to every comparison including uniform.
    order=np.argsort(v);v=v[order];w=w[order];keep=w>0;v=v[keep];w=w[keep]
    crps=np.dot(w,abs(v-actual))-.5*np.sum(w[:,None]*w[None,:]*abs(v[:,None]-v[None,:]))
    lo,hi=np.interp([.1,.9],np.cumsum(w)-w/2,v)
    return {"crps":float(max(0.,crps)),"coverage":float(lo<=actual<=hi),"width":float(hi-lo),
        "interval_score":float(hi-lo+10*max(lo-actual,0)+10*max(actual-hi,0))}

def score_paths(paths,y,weights):
    out={"daily_energy_"+k:v for k,v in weighted_score(paths.sum(axis=1)*.5,y.sum()*.5,weights).items()}
    for c in CONTRACTS:
        out.update({f"shortfall_{int(c)}MW_"+k:v for k,v in weighted_score(np.maximum(c-paths,0).sum(axis=1)*.5,np.maximum(c-y,0).sum()*.5,weights).items()})
    distances=np.linalg.norm(paths-y,axis=1)
    pairs=np.linalg.norm(paths[:,None,:]-paths[None,:,:],axis=2)
    out["trajectory_energy_score_mw"]=float(weights@distances-.5*weights@pairs@weights)
    out["effective_scenarios"]=float(1/np.sum(weights**2))
    return out

def evaluate(df):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.isotonic import IsotonicRegression
    train=df[df.dtm<TRAIN_END].reset_index(drop=True)
    cal=df[(df.dtm>=VALID_START)&(df.dtm<TEST_START)].reset_index(drop=True)
    test=df[(df.dtm>=TEST_START)&(df.dtm<END)].reset_index(drop=True)
    if len(train)<3000 or len(cal)<720 or len(test)<3500:raise ValueError("Insufficient data")
    cols=[f"x{i}" for i in range(6)]
    curve=IsotonicRegression(y_min=0,y_max=CAP,out_of_bounds="clip").fit(train.x1,train.Wind_MW)
    m=HistGradientBoostingRegressor(loss="quantile",quantile=.5,max_iter=120,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
    m.fit(train[cols],train.Wind_MW.to_numpy()-curve.predict(train.x1))
    def median(part,hybrid):
        p=curve.predict(part.x1)
        return np.clip(p+m.predict(part[cols]) if hybrid else p,0,CAP)
    scale=np.maximum(np.std([descriptor(train.iloc[ix]) for ix in complete_days(train)],axis=0),[.5,.3,.05,.05,.1,.1])
    models=("conventional","hybrid")
    histories={};medians={}
    for name in models:
        cm=median(cal,name=="hybrid");medians[name]=median(test,name=="hybrid")
        histories[name]=[(cal.iloc[ix[0]].dtm.normalize(),descriptor(cal.iloc[ix]),cal.Wind_MW.to_numpy()[ix]-cm[ix]) for ix in complete_days(cal)]
    records=[]
    for ix in complete_days(test):
        day=test.iloc[ix[0]].dtm.normalize();d=descriptor(test.iloc[ix]);y=test.Wind_MW.to_numpy()[ix]
        row={"date":str(day.date()),"methods":{}};samples={}
        for name in models:
            desc,b=eligible(histories[name],day)
            p=simulate(medians[name][ix],b)
            w=regime_weights(desc,d,scale);u=np.full(len(b),1/len(b))
            for kind,v in (("uniform",u),("regime",w)):
                row["methods"][name+"_"+kind]=score_paths(p,y,v)
                samples[name+"_"+kind]=(p,v)
        # Fixed equal-weight pool, no target outcome-based selection.
        for kind in ("uniform","regime"):
            p,w=samples["conventional_"+kind];q,v=samples["hybrid_"+kind]
            row["methods"]["pool_"+kind]=score_paths(np.concatenate([p,q]),y,np.concatenate([w,v])*.5)
        records.append(row)
        for name in models:histories[name].append((day,d,y-medians[name][ix]))
    if len(records)<75:raise ValueError("Insufficient complete days")
    methods=records[0]["methods"]
    return {"status":"post_holdout_asset_weather_regime_development","source":RECORD,"asset":"Hornsea 1",
        "days":len(records),"train_rows":len(train),"weather_feature_scales":scale.tolist(),
        "scores":{m:{k:float(np.mean([r["methods"][m][k] for r in records])) for k in methods[m]} for m in methods},
        "daily":records,"limitations":["Previously inspected 2024 period; development only.",
        "Regime matching uses only archived forecast wind level, variability, ramps, spatial spread and circular direction. Seven-day assumed observation embargo, max 28 eligible days.",
        "Fixed 50% uniform weight floor; equal-weight conventional/ML mixture is a diagnostic, not selected using target observations.",
        "Weighted midpoint quantiles differ slightly from previous unweighted quantile convention; compare within this experiment.",
        "One offshore asset, unverified observation vintages, no calibrated operational probabilities or financial claim."]}

def main():
    df=load(acquire(Path("heft-data")));r=evaluate(df)
    r["input_sha256"]=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    Path("asset-regime-report.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("ASSET_REGIME="+json.dumps({k:v for k,v in r.items() if k!="daily"},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
