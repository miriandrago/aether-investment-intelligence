"""Development-only marginal interval calibration on GEFCom2014.

Exclude the final 150 common days (prior calibration and frozen test).
Re-fit from scratch on earlier data. No new independent validation claim.
Calibrate intervals, not scenario distributions or joint probabilities.
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from gefcom_multiasset import acquire, task15_tables, prepare, common_days, weights, descriptor, FEATURES
from asset_regime import weighted_score

ALPHA = .2
EMBARGO = pd.Timedelta(days=8)
METRICS = {"daily_energy":24., "shortfall_0.25":6., "shortfall_0.5":12., "shortfall_0.75":18.}

def split(days):
    if len(days)<510:
        raise ValueError("Need >=510 common days for development protocol")
    early=days[:-150]
    return early[:-240],early[-240:-180],early[-180:-120],early[-120:]

def interval(sample, w):
    order=np.argsort(sample)
    v=np.asarray(sample)[order]; w=np.asarray(w)[order]
    keep=w>0; v=v[keep]; w=w[keep]
    return np.interp([.1,.9],np.cumsum(w)-w/2,v)

def conformity(lo,hi,y):
    return max(float(lo-y),float(y-hi),0.)

def eligible(history,day,n):
    return [r for r in history if r[0]+EMBARGO<=day][-n:]

def adjustment(scores, alpha=ALPHA):
    x=np.asarray(scores,float)
    if len(x)<28 or not np.isfinite(x).all() or np.any(x<0):
        raise ValueError("Need >=28 finite nonnegative calibration scores")
    rank=math.ceil((len(x)+1)*(1-alpha))
    if not 1<=rank<=len(x):raise ValueError("Insufficient calibration for alpha")
    return float(np.sort(x)[rank-1])

def bounds(lo,hi,q,maximum):
    if not 0<=lo<=hi<=maximum+1e-9 or not np.isfinite(q) or q<0:
        raise ValueError("Invalid interval or correction")
    return max(0.,lo-q),min(maximum,hi+q)

def interval_metrics(lo,hi,y):
    return {"coverage":float(lo<=y<=hi),"width":float(hi-lo),
            "interval_score":float(hi-lo+2/ALPHA*(max(lo-y,0)+max(y-hi,0)))}

def tail_scores(lo,hi,y):
    """Separate lower and upper misses; expanding only, never shrinking."""
    return max(float(lo-y),0.),max(float(y-hi),0.)

def asymmetric_bounds(lo,hi,lower,upper,maximum):
    l,_=bounds(lo,hi,lower,maximum)
    _,u=bounds(lo,hi,upper,maximum)
    return l,u

def tail_metrics(lo,hi,y):
    return {"lower_miss":float(y<lo),"upper_miss":float(y>hi)}

def evaluate(df, directional=False):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.ensemble import HistGradientBoostingRegressor
    train_days,warm_days,cal_days,dev_days=split(common_days(df))
    result={}
    for zone,g in df.groupby("ZONEID"):
        train=g[g.day.isin(train_days)]
        curve=IsotonicRegression(y_min=0,y_max=1,out_of_bounds="clip").fit(train.speed100,train.TARGETVAR)
        model=HistGradientBoostingRegressor(loss="quantile",quantile=.5,max_iter=120,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
        model.fit(train[FEATURES],train.TARGETVAR.to_numpy()-curve.predict(train.speed100))
        def med(p):
            c=curve.predict(p.speed100)
            return c,np.clip(c+model.predict(p[FEATURES]),0,1)
        scale=np.maximum(np.std([descriptor(p) for _,p in train.groupby("day")],axis=0),[.5,.3,.05,.5,.5])
        history=[]; scores={}; tail_history={}; rows=[]
        for day,p in g[g.day.isin(warm_days+cal_days+dev_days)].groupby("day"):
            c,h=med(p); y=p.TARGETVAR.to_numpy(); desc=descriptor(p)
            if day not in warm_days:
                past=eligible(history,day,28)
                if len(past)<12:raise ValueError("Insufficient residuals")
                w=weights([r[1] for r in past],desc,scale)
                a=np.clip(c+np.array([r[2] for r in past]),0,1)
                b=np.clip(h+np.array([r[3] for r in past]),0,1)
                row={}
                for name,paths,ww in [("conventional_regime",a,w),("hybrid_regime",b,w),("pool_regime",np.concatenate([a,b]),np.tile(w*.5,2))]:
                    vals={"daily_energy":(paths.sum(axis=1),y.sum())}
                    for t in (.25,.5,.75):
                        vals["shortfall_"+str(t)]=(np.maximum(t-paths,0).sum(axis=1),np.maximum(t-y,0).sum())
                    for metric,(sample,truth) in vals.items():
                        lo,hi=interval(sample,ww)
                        key=(name,metric)
                        record=scores.setdefault(key,[])
                        if day in dev_days:
                            q=adjustment([r[1] for r in eligible(record,day,60)])
                            l,u=bounds(lo,hi,q,METRICS[metric])
                            raw=interval_metrics(lo,hi,truth)
                            adj=interval_metrics(l,u,truth)
                            row[name+"."+metric]={**{"raw_"+k:v for k,v in raw.items()},**{"calibrated_"+k:v for k,v in adj.items()},"raw_crps":weighted_score(sample,truth,ww)["crps"],"correction":q}
                        if directional:
                            tails=tail_history.setdefault(key,[])
                            if day in dev_days:
                                recent=eligible(tails,day,60)
                                lower=adjustment([r[1] for r in recent],ALPHA/2)
                                upper=adjustment([r[2] for r in recent],ALPHA/2)
                                al,au=asymmetric_bounds(lo,hi,lower,upper,METRICS[metric])
                                dst=row[name+"."+metric]
                                for prefix,low,high in [("raw",lo,hi),("calibrated",l,u),("directional",al,au)]:
                                    dst.update({prefix+"_"+k:v for k,v in tail_metrics(low,high,truth).items()})
                                dst.update({"directional_"+k:v for k,v in interval_metrics(al,au,truth).items()})
                                dst.update({"lower_correction":lower,"upper_correction":upper})
                            tails.append((day,*tail_scores(lo,hi,truth)))
                        record.append((day,conformity(lo,hi,truth)))
                if day in dev_days:rows.append(row)
            history.append((day,desc,y-c,y-h))
        result[str(int(zone))]={k:{m:float(np.mean([r[k][m] for r in rows])) for m in rows[0][k]} for k in rows[0]}
        print("CALIBRATION_ZONE="+str(zone),flush=True)
    first=next(iter(result.values()))
    aggregate={k:{m:float(np.mean([r[k][m] for r in result.values()])) for m in first[k]} for k in first}
    return {"status":"retrospective_development_only","nominal_coverage":1-ALPHA,"training_days":len(train_days),"warmup_days":len(warm_days),"calibration_days":len(cal_days),"development_days":len(dev_days),"excluded_final_days":150,"development_start":str(dev_days[0]),"development_end":str(dev_days[-1]),"zones":len(result),"aggregate":aggregate,"zone_scores":result,"limitations":["Earlier data were used to fit the previous benchmark; not independent evidence.","Rolling calibration uses only scores at least eight calendar days old. Time dependence means no guaranteed nominal coverage.","Marginal intervals only; scenarios and CRPS are unchanged. No joint risk or financial claim.","Normalized power and unverified forecast issue times; commercial data rights unresolved."]}

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--directional",action="store_true")
    args=parser.parse_args()
    raw,_=task15_tables(acquire(Path("gefcom2014.zip")))
    r=evaluate(prepare(raw),directional=args.directional)
    if args.directional:
        r["method"]="separate rolling nonnegative lower/upper miss scores, alpha/2 per tail"
        r["limitations"].append("Directional comparison on reused development period only; no guaranteed tail coverage.")
    Path("gefcom-directional-report.json" if args.directional else "gefcom-calibration-report.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print(("GEFCOM_DIRECTIONAL=" if args.directional else "GEFCOM_CAL=")+json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
