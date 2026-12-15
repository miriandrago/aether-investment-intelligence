"""Exploratory block-resampling sensitivity from archived daily paired losses.

Dates are sparse weekly samples. Moving blocks preserve adjacent sampled
dates, not continuous weather trajectories. Intervals are descriptive,
not confirmatory confidence intervals or hypothesis tests.
"""
import json
from pathlib import Path
import numpy as np

def block_sensitivity(daily, lengths=(1,2,3,4), draws=10000, seed=42):
    ordered=sorted(daily,key=lambda x:x["date"])
    dates=[x["date"] for x in ordered]
    gains=np.array([x["baseline_loss"]-x["candidate_loss"] for x in ordered],float)
    base=np.array([x["baseline_loss"] for x in ordered],float)
    if len(set(dates))!=len(dates) or len(dates)<2 or not np.isfinite(gains).all() or not np.isfinite(base).all() or np.any(base<0) or np.any(base-gains<0) or draws<1:
        raise ValueError("Invalid paired daily loss records")
    n=len(gains); out={}
    for k in lengths:
        if not isinstance(k,int) or k<1 or k>=n:raise ValueError("Invalid block length")
        rng=np.random.default_rng(seed)
        starts=rng.integers(0,n-k+1,size=(draws,(n+k-1)//k))
        ix=(starts[:,:,None]+np.arange(k)).reshape(draws,-1)[:,:n]
        sampled=gains[ix].mean(axis=1)
        deletion=[float(np.delete(gains,np.arange(i,i+k)).mean()) for i in range(n-k+1)]
        out[str(k)]={"resampled_gain_percentiles":np.quantile(sampled,[.025,.5,.975]).tolist(),
                      "positive_resample_fraction":float(np.mean(sampled>0)),
                      "leave_contiguous_block_out_gain_range":[min(deletion),max(deletion)]}
    return {"dates":n,"equal_date_mean_gain":float(gains.mean()),
            "equal_date_relative_gain":float(gains.mean()/base.mean()) if base.mean()>0 else None,
            "blocks":out}

def evaluate(report):
    p=report["evaluation"]["projection"]["paired"]["empirical_adjusted"]
    return {"status":"exploratory_block_resampling_on_development_dates",
        "input_sha256":report["input_sha256"],"source_run":report["provenance"]["run_id"],
        "contracts":{t:{metric:block_sensitivity(d["daily"]) for metric,d in metrics.items()} for t,metrics in p.items()},
        "limitations":["13 weekly sampled development dates; overlapping noncircular blocks of 1–4 sampled dates.",
        "Equal date weighting; 10000 resamples do not create new observations.",
        "Percentiles and positive fractions are sensitivity diagnostics, not p-values, posterior probabilities or confirmatory confidence intervals.",
        "Model selection and retrospective RF labels prevent operational or independent claims. No multiple-testing adjustment."]}

def main():
    report=json.loads(Path("data/uk_risk_projection_case.json").read_text())
    result=evaluate(report)
    Path("uk-risk-block-sensitivity.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("UK_RISK_BLOCK="+json.dumps(result,separators=(",",":"),allow_nan=False))
if __name__=="__main__":main()
