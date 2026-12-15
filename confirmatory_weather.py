"""Pre-specified new German holdout: Oct–Dec 2025. No July–September reuse."""
import json,hashlib
from pathlib import Path
import numpy as np
from aether import SMARD,timestamp
from weather_risk import START,WINDOWS,weather_archive,joined_rows,benchmark
TEST_START="2025-10-01"
TEST_END="2026-01-01"
# Preserve the original training and validation windows, skip the inspected summer.
REQUESTS=WINDOWS[:5]+[("2025-10-01","2025-11-30"),("2025-12-01","2025-12-31")]

def paired_bootstrap(days):
    """Exploratory paired 7-day circular block bootstrap; serial dependence matters."""
    d=np.array([v["baseline_eur"]-v["hybrid_eur"] for v in days])
    if len(d)<28: raise ValueError("Require at least four weeks")
    rng=np.random.default_rng(42)
    n=len(d)
    starts=rng.integers(0,n,size=(2000,int(np.ceil(n/7))))
    idx=(starts[:,:,None]+np.arange(7))%n
    sums=d[idx.reshape(2000,-1)[:,:n]].sum(axis=1)
    return {"daily_count":n,"total_difference_eur":float(d.sum()),"bootstrap_95pct_eur":np.quantile(sums,[.025,.975]).tolist(),
            "method":"Paired circular 7-day blocks, 2,000 resamples; illustrative penalty difference, not actual savings."}
def main():
    w,urls=weather_archive(windows=REQUESTS,lead_hours=24)
    source=SMARD(timestamp(START),timestamp(TEST_END))
    rows=joined_rows(w,source.series("onshore"),source.series("wind_forecast_on"))
    r=benchmark(rows,24,("hist_gradient_boosting","lightgbm","xgboost"),hybrid=True,test_start=TEST_START,test_end=TEST_END)
    r["status"]="new_temporal_holdout"
    r["periods"]={"train":"Oct 2024–Apr 2025","validation":"May–Jun 2025","test":"Oct–Dec 2025"}
    r["paired_cost_uncertainty"]=paired_bootstrap(r["hybrid_experimental"]["daily_cost_differences"])
    r["input_sha256"]=hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()
    r["weather_urls"]=urls;r["smard_urls"]=source.sources
    Path("confirmatory-weather-report.json").write_text(json.dumps(r,indent=2,allow_nan=False),encoding="utf-8")
    print("CONFIRMATORY="+json.dumps({k:v for k,v in r.items() if k not in ("weather_urls","smard_urls","test_example")},separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
