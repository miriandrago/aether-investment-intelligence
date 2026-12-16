"""Sensitivity of a hypothetical forecast-index cover and price-valued deficit.

Exact same previously inspected HEFTcom24 sample; no tuning or observed wind
claim. All prices are ex-post valuation inputs, not predictors.
"""
import hashlib,json,tempfile
from pathlib import Path
import numpy as np
from heft_audit import acquire,RECORD
from heft_wind import load,TRAIN_END,TEST_START,END
from hornsea_parametric import calculate,COMMITMENT_MW,PAYOUT_GBP

THRESHOLDS=(4.,5.,6.,7.,8.,9.)
EXPECTED_HASH="714c619c084b781c9a5814aa35f3ca274149823bb7dfa96cbe0f083f82831c68"

def sensitivity(wind,generation,da,ss):
    w,y,d,s=map(lambda x:np.asarray(x,float),(wind,generation,da,ss))
    if w.ndim!=1 or not len(w) or any(x.shape!=w.shape for x in (y,d,s)) or not np.isfinite([w,y,d,s]).all() or (w<0).any() or (y<0).any():
        raise ValueError("Invalid aligned observations")
    deficit=np.maximum(COMMITMENT_MW-y,0)*.5
    loss=deficit>0
    # Nonnegative cost proxy; negative market prices are not loss events.
    # Also retain signed valuation as a transparent sensitivity.
    proxies={k:deficit*np.maximum(p,0) for k,p in (("day_ahead",d),("imbalance",s))}
    valuations={k:{"mean_positive_price_proxy_gbp":float(proxies[k].mean()),
         "mean_signed_valuation_gbp":float((deficit*p).mean()),
         "negative_price_intervals":int((p<0).sum()),"negative_price_deficit_intervals":int(((p<0)&loss).sum())}
         for k,p in (("day_ahead",d),("imbalance",s))}
    rows=[]
    for h in THRESHOLDS:
        t=w<h;payout=PAYOUT_GBP*t
        rows.append({"threshold_mps":h,"intervals":len(w),"trigger_count":int(t.sum()),
           "trigger_frequency":float(t.mean()),"payout_without_deficit_count":int((t&~loss).sum()),
           "deficit_without_payout_count":int((~t&loss).sum()),
           "both":int((t&loss).sum()),"neither":int((~t&~loss).sum()),
           "false_trigger_given_no_deficit":float((t&~loss).sum()/(~loss).sum()) if (~loss).any() else None,
           "missed_trigger_given_deficit":float((~t&loss).sum()/loss.sum()) if loss.any() else None,
           "no_deficit_given_trigger":float((t&~loss).sum()/t.sum()) if t.any() else None,
           "mean_payout_gbp":float(payout.mean()),
           "price_proxy_comparison":{k:{"mean_proxy_gbp":float(v.mean()),
               "mean_absolute_gap_gbp":float(np.abs(payout-v).mean()),
               "mean_uncovered_proxy_gbp":float(np.maximum(v-payout,0).mean()),
               "payout_to_proxy_ratio":float(payout.sum()/v.sum()) if v.sum()>0 else None}
               for k,v in proxies.items()}})
    return {"generation_deficit_frequency":float(loss.mean()),"mean_deficit_mwh":float(deficit.mean()),
        "price_valuations":valuations,"thresholds":rows}

def main():
    with tempfile.TemporaryDirectory() as tmp:
        paths=acquire(Path(tmp));df=load(paths)
        h=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        if h!=EXPECTED_HASH:raise ValueError("Original matched archive differs")
        import pandas as pd
        import xarray as xr
        schemas={}
        for name,p in paths.items():
            if name.endswith(".csv"):schemas[name]=list(pd.read_csv(p,nrows=0).columns)
            elif name.endswith(".nc"):
                with xr.open_dataset(p) as ds:schemas[name]=list(ds.data_vars)
        train=df[df.dtm<TRAIN_END];test=df[(df.dtm>=TEST_START)&(df.dtm<END)]
        if (len(train),len(test))!=(3504,4224):raise ValueError("Original sample counts changed")
        report={"status":"retrospective_forecast_index_sensitivity","source":RECORD,"input_sha256":h,
            "source_schema":schemas,"commitment_mw":COMMITMENT_MW,"payout_gbp":PAYOUT_GBP,
            "historical_estimate":sensitivity(train.x1,train.Wind_MW,train.DA_Price,train.SS_Price),
            "retrospective_test":sensitivity(test.x1,test.Wind_MW,test.DA_Price,test.SS_Price),
            "limitations":["Forecast index only; no independently verified observed wind in matched inputs.",
            "HEFTcom reports export cable fault from Jan 19 2024 and negative-price shutdowns; not all shortfalls weather driven.",
            "Price proxy values missing generation against assumed commitment at observed day-ahead reference and imbalance prices; not actual lost revenue or actual insured loss.",
            "Negative price clipped at zero for nonnegative proxy; signed alternative also reported. No assumed sale or settlement contract.",
            "Previously inspected sample; thresholds descriptive, no selection or optimization. No commercial or prospective claim."]}
    Path("hornsea-sensitivity-result.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("HORNSEA_SENSITIVITY="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
