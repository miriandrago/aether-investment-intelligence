"""Predeclared operational calendar strata; same historical archive, no causality."""
import hashlib,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from heft_audit import acquire
from heft_wind import load,TRAIN_END,TEST_START,END
from hornsea_trigger_sensitivity import sensitivity,EXPECTED_HASH,COMMITMENT_MW

WINDOWS=(("initial_fault_overlap","2024-02-20","2024-02-24"),
 ("feb_boundary","2024-02-24","2024-02-25"),
 ("ongoing_deratings","2024-02-25","2024-05-09"),
 ("may_boundary","2024-05-09","2024-05-10"),
 ("circuit1_full_outage","2024-05-10","2024-05-20"))
BINS=((0.,6.),(6.,9.),(9.,float("inf")))

def summarize(f):
    n=len(f)
    if not n:return {"intervals":0,"deficit_frequency":None,"mean_deficit_mwh":None,"mean_forecast_wind_mps":None,"payment_given_deficit":None,"deficit_given_payment":None}
    w=f.x1.to_numpy(); y=f.Wind_MW.to_numpy()
    if not np.isfinite([w,y]).all() or (w<0).any() or (y<0).any():raise ValueError("Invalid wind/generation")
    d=np.maximum(COMMITMENT_MW-y,0)*.5; loss=d>0; t=w<6
    both=int((loss&t).sum())
    return {"intervals":n,"deficit_frequency":float(loss.mean()),"mean_deficit_mwh":float(d.mean()),"mean_forecast_wind_mps":float(w.mean()),
       "payment_given_deficit":both/int(loss.sum()) if loss.any() else None,"deficit_given_payment":both/int(t.sum()) if t.any() else None}

def stratify(f):
    if not len(f) or f.dtm.duplicated().any() or str(f.dtm.dt.tz)!="UTC":raise ValueError("Require unique UTC targets")
    out=[]
    for name,start,end in WINDOWS:
        g=f[(f.dtm>=pd.Timestamp(start,tz="UTC"))&(f.dtm<pd.Timestamp(end,tz="UTC"))]
        row={"stratum":name,"start_inclusive":start,"end_exclusive":end,"days":int(g.dtm.dt.normalize().nunique()),**summarize(g)}
        row["wind_bins"]=[{"lower_mps":lo,"upper_mps":hi if np.isfinite(hi) else None,**summarize(g[(g.x1>=lo)&(g.x1<hi)])} for lo,hi in BINS]
        if sum(b["intervals"] for b in row["wind_bins"])!=len(g):raise ValueError("Bins incomplete")
        out.append(row)
    if sum(x["intervals"] for x in out)!=len(f):raise ValueError("Strata incomplete")
    return out

def main():
    with tempfile.TemporaryDirectory() as tmp:
        df=load(acquire(Path(tmp)))
        h=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        if h!=EXPECTED_HASH:raise ValueError("Archive mismatch")
        train=df[df.dtm<TRAIN_END];test=df[(df.dtm>=TEST_START)&(df.dtm<END)]
        if (len(train),len(test))!=(3504,4224):raise ValueError("Sample mismatch")
        report={"status":"exploratory_operational_stratification","input_sha256":h,"test_days":int(test.dtm.dt.normalize().nunique()),
           "earlier_reference":summarize(train),"evaluation":summarize(test),"strata":stratify(test),
           "limitations":["All test strata overlap documented transmission restrictions; no healthy control.","UTC boundary dates reported separately.","Weather bins descriptive, not causal; no adjustment for unobserved availability or season.","No observed wind, verified loss or contract."]}
    Path("hornsea-operational-result.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("HORNSEA_OPERATIONAL="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
