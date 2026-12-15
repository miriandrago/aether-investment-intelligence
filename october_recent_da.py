"""Frozen October follow-up to Q3 price-learning development."""
import hashlib,json,re,urllib.request
from pathlib import Path
from urllib.parse import urljoin
import numpy as np
from aether import SMARD,timestamp
from weather_risk import START,weather_archive,joined_rows,split
from confirmatory_weather import TEST_START
from german_settlement import read_prices,quarter_series,REBAP_BASE
from train_wind_model import train_export
from wind_inference import FILES
from market_risk import build_rows
from market_recent import build_da_rows
from financial_calibration import EXTENDED_MONTHS
from q3_frozen import INDEX,Links,WINDOWS as Q3_WINDOWS,NEEDED,paired_interval
from recent_da_benchmark import run
NEW_END="2026-11-01"
OCT_ORIGINS=("2026-10-01",NEW_END)
WINDOWS=Q3_WINDOWS+[("2026-10-01","2026-10-31")]

def discover_october(html):
    p=Links();p.feed(html);out={}
    for link in p.links:
        url=urljoin(INDEX,link)
        if not url.startswith(REBAP_BASE):continue
        rel=url[len(REBAP_BASE):]
        m=re.fullmatch(r"(20260[789]|202610)_reBAP\.CSV(?:\?[^#]+)?",rel,re.I)
        if not m:continue
        month=m.group(1)
        if month in out and out[month]!=rel:raise ValueError("Ambiguous official monthly CSV "+month)
        out[month]=rel
    if set(out)!=set(NEEDED)|{"202610"}:raise ValueError("Required official monthly CSVs not confirmed: "+str(sorted(out)))
    return out

def acquire_october():
    req=urllib.request.Request(INDEX,headers={"User-Agent":"Aether-research/0.4"})
    with urllib.request.urlopen(req,timeout=60) as f:raw=f.read(8_000_001)
    if len(raw)>8_000_000:raise ValueError("Unexpected source index size")
    return discover_october(raw.decode("utf-8",errors="replace")),hashlib.sha256(raw).hexdigest()

def compare(result):
    rows=result["daily"]
    def daily_difference(row,reference):
        m=row["methods"]
        return float(np.mean([m[f"{reference}_{mw}MW"]["cash_flow_eur_crps_eur"]-m[f"recent_direct_{mw}MW"]["cash_flow_eur_crps_eur"] for mw in (0,10,20)]))
    return {"primary_recent_direct_vs_recent_statistical":paired_interval([daily_difference(r,"conventional_recent") for r in rows]),
        "secondary_vs_original_hybrid":paired_interval([daily_difference(r,"hybrid") for r in rows]),
        "secondary_vs_original_conventional":paired_interval([daily_difference(r,"conventional") for r in rows])}

def main():
    from xgboost import XGBRegressor
    months,index_hash=acquire_october()
    print("OCTOBER_DISCOVERED="+json.dumps(months),flush=True)
    rebap,hashes=read_prices({**EXTENDED_MONTHS,**months})
    start,end=timestamp(TEST_START),timestamp(NEW_END)
    actual,au=quarter_series(4067,"DE",start,end);da,du=quarter_series(4169,"DE-LU",start,end)
    market=build_rows(da,actual,rebap,start,end)
    w,wu=weather_archive(windows=WINDOWS)
    sm=SMARD(timestamp(START),end)
    rows=joined_rows(w,sm.series("onshore"),sm.series("wind_forecast_on"))
    _,cal,test=split(rows,24,TEST_START,NEW_END)
    manifest=train_export(rows,Path("wind-model"))
    x=np.array([r[1]+[r[3]] for r in test]);op=x[:,-1];qs=[]
    for f in FILES:
        m=XGBRegressor(n_jobs=2);m.load_model(Path("wind-model")/f);qs.append(np.maximum(0,op+m.predict(x)))
    hq=np.sort(np.column_stack(qs),axis=1)
    bq=np.maximum(0,op[:,None]+np.quantile([r[2]-r[3] for r in cal],[.1,.2,.5,.9]))
    result=run(test,hq,bq,market,da,actual,rebap,origins=OCT_ORIGINS,report_start=OCT_ORIGINS[0],recent_rows=build_da_rows(da,actual,start,end),min_days=28,strong_baseline=True)
    result.update(compare(result))
    result.update({"status":"prespecified_october_recent_da_evaluation","period":"October 2026",
        "wind_input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
        "market_input_sha256":hashlib.sha256(json.dumps(market,separators=(",",":")).encode()).hexdigest(),
        "model_training_sha256":manifest["input_sha256"],"index_sha256":index_hash,
        "sources":{"rebap":hashes,"actual":au,"day_ahead":du,"weather":wu},
        "limitations":["October was not evaluated in previous repository experiments. Direct recent DA model selected using Q3 only. Other alternatives are secondary diagnostics, not independent model selection.",
        "Primary endpoint: equal-weight average daily cash-flow CRPS across fixed 0/10/20 MW hypothetical contracts versus matched recent statistical baseline. Secondary paired comparisons against original hybrid and conventional models.",
        "Only about one month of complete UTC days; paired seven-day circular bootstrap is descriptive and uncertain, not proof of generalization.",
        "DA labels trained independently of final reBAP, with assumed D-1 00 UTC cutoff and 90-day rolling window. Final reBAP uses assumed 45-day month-end lag. Historical issue times and revisions unverified.",
        "National share proxy, fixed operator nomination, no asset costs, fees, penalties or trading. No real financial gain or operational probability claim."]})
    Path("october-recent-da-report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("OCTOBER_RECENT_DA="+json.dumps({k:v for k,v in result.items() if k not in ("daily","sources")},separators=(",",":"),allow_nan=False),flush=True)

if __name__=="__main__":main()
