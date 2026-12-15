"""Independent wind-only retrospective experiment using HEFTcom24 public data.

Not an official competition entry: wind-only, fixed UTC day, no solar,
no live submissions, no participant leaderboard comparison.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from heft_audit import acquire,RECORD

CAPACITY_MW=1200.
LEVELS=(.1,.2,.5,.9)
TRAIN_END=pd.Timestamp("2024-01-09",tz="UTC")
VALID_START=pd.Timestamp("2024-01-30",tz="UTC")
TEST_START=pd.Timestamp("2024-02-20",tz="UTC")
END=pd.Timestamp("2024-05-20",tz="UTC")

def features_from_netcdf(path):
    import xarray as xr
    rows=[]
    with xr.open_dataset(path) as ds:
        if not {"reference_time","valid_time","latitude","longitude"}.issubset(ds.sizes):
            raise ValueError("Unknown forecast schema")
        if not np.issubdtype(ds.valid_time.dtype,np.integer):
            raise ValueError("Expected integer lead-hour axis")
        leads=np.asarray(ds.valid_time.values,dtype=float)
        if len(leads)<2 or np.any(np.diff(leads)<=0) or leads[0]!=0 or leads[-1]!=120:
            raise ValueError("Unexpected lead grid")
        names=("WindSpeed","WindSpeed:100","WindDirection:100","Temperature")
        # Spatial means of wind, circular mean components of direction, temperature,
        # and spatial spread in 100m wind. No observed generation or future price input.
        for ref in pd.to_datetime(ds.reference_time.values,utc=True):
            if ref.hour!=0 or ref.minute!=0: continue
            run=ds.sel(reference_time=ref.tz_localize(None).to_datetime64())
            wind=np.asarray(run[names[1]].transpose("valid_time","latitude","longitude"))
            direction=np.deg2rad(np.asarray(run[names[2]].transpose("valid_time","latitude","longitude")))
            def mean(v): return np.mean(v,axis=(1,2))
            x=np.column_stack([mean(np.asarray(run[names[0]].transpose("valid_time","latitude","longitude"))),
                mean(wind),np.std(wind,axis=(1,2)),mean(np.sin(direction)),mean(np.cos(direction)),
                mean(np.asarray(run[names[3]].transpose("valid_time","latitude","longitude")))])
            # Valid time is reference + lead hours. Interpolate only inside the same
            # archived run. Fixed 00 UTC reference on the previous calendar day.
            for lead in np.arange(24,48,.5):
                t=ref+pd.Timedelta(hours=float(lead))
                if t>=END: continue
                v=[float(np.interp(lead,leads,x[:,j])) for j in range(x.shape[1])]
                if not np.isfinite(v).all(): continue
                if ref>t.normalize()-pd.Timedelta(hours=14,minutes=40):
                    raise ValueError("Forecast reference violates previous-day 09:20 UTC cutoff")
                rows.append({"dtm":t,"ref":ref,**{f"x{i}":a for i,a in enumerate(v)}})
    return pd.DataFrame(rows)

def load(paths):
    features=pd.concat([features_from_netcdf(p) for n,p in paths.items() if n.endswith(".nc")],ignore_index=True)
    if features.empty or features.dtm.duplicated().any(): raise ValueError("Empty or duplicate forecast targets")
    energy=pd.concat([pd.read_csv(p) for n,p in paths.items() if n.endswith(".csv")],ignore_index=True)
    energy["dtm"]=pd.to_datetime(energy.dtm,utc=True)
    if energy.dtm.duplicated().any(): raise ValueError("Duplicate energy timestamps")
    df=features.merge(energy[["dtm","Wind_MW","DA_Price","SS_Price"]],on="dtm",validate="one_to_one")
    df=df.dropna().sort_values("dtm").reset_index(drop=True)
    for name in ("Wind_MW","DA_Price","SS_Price"):
        df=df[np.isfinite(df[name])]
    if not df.Wind_MW.between(0,CAPACITY_MW*1.05).all(): raise ValueError("Unexpected generation range")
    # Retain only matched complete UTC days for comparable settlement totals.
    df=df[df.groupby(df.dtm.dt.normalize()).dtm.transform("size")==48]
    return df.reset_index(drop=True)

def revenue(actual_mw,bid_mw,da,ss):
    # Competition-inspired quadratic penalty on energy imbalance in MWh.
    y=np.asarray(actual_mw)*.5; bid=np.asarray(bid_mw)*.5
    d=y-bid
    return bid*np.asarray(da)+d*(np.asarray(ss)-.07*d)

def metrics(y,q):
    e=y[:,None]-q
    levels=np.array(LEVELS)
    return {"mae_mw":float(np.mean(abs(e[:,2]))),"pinball_mw":float(np.mean(np.maximum(levels*e,(levels-1)*e))),
            "coverage":float(np.mean((y>=q[:,0])&(y<=q[:,3])))}

def evaluate(df):
    from sklearn.ensemble import HistGradientBoostingRegressor
    train=df[df.dtm<TRAIN_END]; val=df[(df.dtm>=VALID_START)&(df.dtm<TEST_START)]
    test=df[(df.dtm>=TEST_START)&(df.dtm<END)]
    for part,n in ((train,3000),(val,700),(test,3500)):
        if len(part)<n: raise ValueError(f"Insufficient complete matched periods: {len(part)} < {n}")
    cols=[f"x{i}" for i in range(6)]
    models=[]
    for q in LEVELS:
        m=HistGradientBoostingRegressor(loss="quantile",quantile=q,max_iter=120,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
        m.fit(train[cols],train.Wind_MW); models.append(m)
    def predict(part): return np.sort(np.clip(np.column_stack([m.predict(part[cols]) for m in models]),0,CAPACITY_MW),axis=1)
    v=predict(val); p=predict(test)
    # Constant climatological quantiles from training only, a deliberately simple baseline.
    base=np.clip(np.quantile(train.Wind_MW,LEVELS),0,CAPACITY_MW)
    bv=np.tile(base,(len(val),1)); bt=np.tile(base,(len(test),1))
    def settle(part,bid): return revenue(part.Wind_MW,bid,part.DA_Price,part.SS_Price)
    # Choose the quantile for each model solely using validation revenue.
    chosen=max(range(4),key=lambda j:float(settle(val,v[:,j]).sum()))
    base_chosen=max(range(4),key=lambda j:float(settle(val,bv[:,j]).sum()))
    def summarize(bid):
        r=settle(test,bid); q=float(np.quantile(r,.05))
        return {"total_revenue_gbp":float(r.sum()),"period_revenue_p05_gbp":q,
                "lower_tail_mean_gbp":float(r[r<=q].mean()),"mean_abs_imbalance_mwh":float(np.mean(abs(test.Wind_MW.to_numpy()-bid)*.5))}
    return {"status":"wind_only_retrospective","source":RECORD,
            "counts":{"train":len(train),"validation":len(val),"test":len(test)},
            "periods":{"train":[str(train.dtm.min()),str(train.dtm.max())],"validation":[str(val.dtm.min()),str(val.dtm.max())],"test":[str(test.dtm.min()),str(test.dtm.max())]},
            "weather_ml":metrics(test.Wind_MW.to_numpy(),p),"climatology":metrics(test.Wind_MW.to_numpy(),bt),
            "strategy":{"weather_quantile":LEVELS[chosen],"climatology_quantile":LEVELS[base_chosen],
                "weather_ml":summarize(p[:,chosen]),"climatology":summarize(bt[:,base_chosen]),"weather_median":summarize(p[:,2]),
                "perfect_generation_reference":summarize(test.Wind_MW.to_numpy())},
            "limitations":["Wind-only Hornsea 1, not the hybrid competition portfolio or official leaderboard comparison.",
                "Fixed previous-day 00 UTC reference and UTC calendar delivery days; actual archive delivery latency not independently recorded.",
                "Integer valid_time interpreted as lead hours based on documented NWP horizon; same-run interpolation to half-hourly targets.",
                "Actual historical GB prices, competition-inspired quadratic penalty (0.07); retrospective simulation, not realized revenue.",
                "Climatology is a simple baseline, not an operational forecast. Limited training duration; no commercial validation."]}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--directory",default="heft-data")
    p.add_argument("--output",default="heft-wind-report.json")
    args=p.parse_args()
    df=load(acquire(Path(args.directory)))
    r=evaluate(df)
    r["input_sha256"]=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    Path(args.output).write_text(json.dumps(r,indent=2,allow_nan=False),encoding="utf-8")
    print("HEFT_WIND="+json.dumps(r,allow_nan=False,separators=(",",":")),flush=True)
if __name__=="__main__":main()
