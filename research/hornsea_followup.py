"""Audit missing days and compare a fixed earlier empirical wind reference.
See docs/hornsea-interpretation-protocol.md. Not a causal outage analysis.
"""
import hashlib,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from heft_audit import acquire
from heft_wind import features_from_netcdf,TRAIN_END,TEST_START,END,CAPACITY_MW
from hornsea_trigger_sensitivity import sensitivity,EXPECTED_HASH,COMMITMENT_MW
from hornsea_operational_strata import WINDOWS

def reconstruct(paths):
    features=pd.concat([features_from_netcdf(p) for n,p in paths.items() if n.endswith(".nc")],ignore_index=True)
    energy=pd.concat([pd.read_csv(p) for n,p in paths.items() if n.endswith(".csv")],ignore_index=True)
    energy["dtm"]=pd.to_datetime(energy.dtm,utc=True)
    if features.empty or features.dtm.duplicated().any() or energy.dtm.duplicated().any():raise ValueError("Invalid source timestamps")
    merged=features.merge(energy[["dtm","Wind_MW","DA_Price","SS_Price"]],on="dtm",validate="one_to_one")
    clean=merged.dropna().sort_values("dtm").reset_index(drop=True)
    for name in ("Wind_MW","DA_Price","SS_Price"):clean=clean[np.isfinite(clean[name])]
    if not clean.Wind_MW.between(0,CAPACITY_MW*1.05).all():raise ValueError("Invalid generation")
    retained=clean[clean.groupby(clean.dtm.dt.normalize()).dtm.transform("size")==48].reset_index(drop=True)
    return retained,day_audit(features,energy,merged,clean,retained)

def day_audit(features,energy,merged,clean,retained):
    counts=[f.groupby(f.dtm.dt.normalize()).size() for f in (features,energy,merged,clean,retained)]
    keys=("eligible_forecast_targets","energy_targets","matched_targets","finite_complete_targets","retained_targets")
    out=[]
    for d in pd.date_range(TEST_START,END,inclusive="left",freq="D"):
        row={"date":d.date().isoformat(),**{k:int(c.get(d,0)) for k,c in zip(keys,counts)}}
        if row["retained_targets"]!=48:out.append(row)
    return out

def analyze(df):
    from sklearn.isotonic import IsotonicRegression
    train=df[df.dtm<TRAIN_END];test=df[(df.dtm>=TEST_START)&(df.dtm<END)]
    if (len(train),len(test))!=(3504,4224):raise ValueError("Original counts changed")
    lo,hi=float(train.x1.min()),float(train.x1.max())
    curve=IsotonicRegression(increasing=True,out_of_bounds="clip",y_min=0,y_max=CAPACITY_MW).fit(train.x1,train.Wind_MW)
    def summary(f):
        if f.empty:raise ValueError("Empty fixed stratum")
        pred=curve.predict(f.x1); y=f.Wind_MW.to_numpy(); d=np.maximum(COMMITMENT_MW-y,0)*.5
        sweep=sensitivity(f.x1,y,f.DA_Price,f.SS_Price)
        rows=[]
        for t in sweep["thresholds"]:
            n=t["both"]+t["deficit_without_payout_count"]
            rows.append({"threshold_mps":t["threshold_mps"],"both":t["both"],"trigger_count":t["trigger_count"],"deficit_count":n,
              "nondeficit_count":len(f)-n,"payment_without_deficit":t["payout_without_deficit_count"],
              "payment_given_deficit":t["both"]/n if n else None,
              "deficit_given_payment":t["both"]/t["trigger_count"] if t["trigger_count"] else None,
              "payment_given_no_deficit":t["false_trigger_given_no_deficit"],"no_payment_given_deficit":t["missed_trigger_given_deficit"]})
        return {"intervals":len(f),"days":int(f.dtm.dt.normalize().nunique()),"deficit_frequency":float((d>0).mean()),"mean_deficit_mwh":float(d.mean()),
          "mean_actual_mw":float(y.mean()),"mean_reference_mw":float(pred.mean()),"mean_signed_residual_mw":float((y-pred).mean()),"mae_mw":float(np.abs(y-pred).mean()),
          "outside_training_wind_support":int(((f.x1<lo)|(f.x1>hi)).sum()),"mean_cfd_2012_price_proxy_gbp":float(d.mean()*140),
          "six_thresholds":rows}
    parts={name:test[(test.dtm>=pd.Timestamp(start,tz="UTC"))&(test.dtm<pd.Timestamp(end,tz="UTC"))] for name,start,end in WINDOWS}
    if sum(map(len,parts.values()))!=len(test):raise ValueError("Incomplete strata")
    return {"training_wind_support_mps":[lo,hi],"earlier_in_sample":summary(train),"evaluation":summary(test),
       "strata":{k:summary(v) for k,v in parts.items()},
       "transition_days_combined":summary(pd.concat([parts["feb_boundary"],parts["may_boundary"]])),
       "cfd_base_price_gbp_2012_per_mwh":140,
       "limitations":["Earlier isotonic fit is empirical forecast-to-generation reference, not physical turbine curve or unaffected control.","Signed residual is descriptive, not cable-attributable losses. Monotonic fit ignores cut-out.","CfD proxy uses base-year price; not nominal 2024 or actual eligible revenue."]}

def main():
    with tempfile.TemporaryDirectory() as tmp:
        df,missing=reconstruct(acquire(Path(tmp)))
        h=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        if h!=EXPECTED_HASH:raise ValueError("Original archive hash mismatch")
        if len(missing)!=2:raise ValueError("Expected exactly two excluded days")
        report={"status":"verified_archive_followup_audit","input_sha256":h,"excluded_days":missing,**analyze(df)}
    Path("hornsea-followup-result.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("HORNSEA_FOLLOWUP="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
