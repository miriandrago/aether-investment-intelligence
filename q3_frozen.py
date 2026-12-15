"""Frozen Q3 2026 comparative evaluation.

Pre-specified after Q2 development, before viewing any Q3 result.
Same joint scenario models, fixed reference, and optimizer/gate.
No selection of winning variants on Q3 for a confirmatory claim.
"""
import hashlib,json,re,urllib.request
from html.parser import HTMLParser
from urllib.parse import urljoin,urlsplit,unquote
from pathlib import Path
import numpy as np
from aether import SMARD,timestamp
from weather_risk import START,weather_archive,joined_rows,split
from confirmatory_weather import TEST_START
from german_settlement import read_prices,quarter_series,REBAP_BASE
from train_wind_model import train_export
from wind_inference import FILES
from financial_calibration import EXTENDED_MONTHS,EXTENDED_WINDOWS
from joint_decision import run
NEW_START="2026-07-01"
NEW_END="2026-10-01"
ORIGINS=("2026-07-01","2026-08-01","2026-09-01","2026-10-01")
WINDOWS=EXTENDED_WINDOWS+[("2026-07-01","2026-08-31"),("2026-09-01","2026-09-30")]
INDEX="https://www.50hertz.com/Vertragspartner/Bilanzkreiskunden"
NEEDED=("202607","202608","202609")

class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=="a":
            href=dict(attrs).get("href")
            if href:self.links.append(href)

def discover_months(html):
    p=Links();p.feed(html);out={}
    for link in p.links:
        url=urljoin(INDEX,link)
        if not url.startswith(REBAP_BASE):continue
        rel=url[len(REBAP_BASE):]
        m=re.fullmatch(r"(20260[789])_reBAP\.CSV(?:\?[^#]+)?",rel,re.I)
        if not m:continue
        month=m.group(1)
        if month in out and out[month]!=rel:raise ValueError("Ambiguous official CSV link "+month)
        out[month]=rel
    if set(out)!=set(NEEDED):raise ValueError("Official index did not expose all Q3 CSV links: "+str(sorted(out)))
    return out

def acquire_months():
    req=urllib.request.Request(INDEX,headers={"User-Agent":"Aether-research/0.4"})
    with urllib.request.urlopen(req,timeout=60) as f:
        raw=f.read(8_000_001)
    if len(raw)>8_000_000:raise ValueError("Unexpected index size")
    return discover_months(raw.decode("utf-8",errors="replace")),hashlib.sha256(raw).hexdigest()

def paired_interval(differences,block=7,repetitions=2000):
    """Circular paired daily block bootstrap of mean difference, descriptive."""
    a=np.asarray(differences,dtype=float)
    if a.ndim!=1 or len(a)<2*block or not np.isfinite(a).all():raise ValueError("Insufficient finite paired daily differences")
    rng=np.random.default_rng(42)
    starts=rng.integers(0,len(a),size=(repetitions,int(np.ceil(len(a)/block))))
    idx=((starts[:,:,None]+np.arange(block))%len(a)).reshape(repetitions,-1)[:,:len(a)]
    means=a[idx].mean(axis=1)
    return {"mean_daily_difference":float(a.mean()),"mean_daily_ci95":[float(v) for v in np.quantile(means,[.025,.975])],
        "total_difference":float(a.sum()),"block_days":block,"bootstrap_repetitions":repetitions}

def comparison(result):
    rows=result["daily"]
    forecast={m:{k:float(np.mean([r["forecast_scores"][m][k] for r in rows])) for k in rows[0]["forecast_scores"][m]} for m in ("hybrid","conventional")}
    return {"forecast_scores":forecast,
        "primary_crps_improvement_conventional_minus_hybrid":paired_interval([r["forecast_scores"]["conventional"]["crps_eur"]-r["forecast_scores"]["hybrid"]["crps_eur"] for r in rows]),
        "primary_gated_cash_flow_gain_vs_reference":paired_interval([r["hybrid_gated"]-r["conventional_fixed_p10"] for r in rows]),
        "gated_cash_flow_gain_vs_conventional_gate":paired_interval([r["hybrid_gated"]-r["conventional_gated"] for r in rows])}

def main():
    from xgboost import XGBRegressor
    months,index_hash=acquire_months()
    print("Q3_DISCOVERED="+json.dumps(months),flush=True)
    rebap,hashes=read_prices({**EXTENDED_MONTHS,**months})
    start,end=timestamp(TEST_START),timestamp(NEW_END)
    actual,au=quarter_series(4067,"DE",start,end);da,du=quarter_series(4169,"DE-LU",start,end)
    market=build_market(da,actual,rebap,start,end)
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
    result=run(test,hq,bq,market,da,actual,rebap,origins=ORIGINS,report_start=NEW_START)
    result.update(comparison(result))
    result.update({"status":"prespecified_q3_joint_forecast_and_decision_evaluation","period":"July–September 2026",
        "wind_input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
        "market_input_sha256":hashlib.sha256(json.dumps(market,separators=(",",":")).encode()).hexdigest(),
        "model_training_sha256":manifest["input_sha256"],"index_sha256":index_hash,
        "sources":{"rebap":hashes,"actual":au,"day_ahead":du,"weather":wu},
        "limitations":["Pre-specified Q3 comparison; previous periods used for development. No Q3 outcome used in model or gate selection.",
        "Primary comparisons: CRPS conventional minus hybrid extended tails on common fixed operator nomination; gated hybrid incremental cash flow versus conventional fixed P10. Positive favors hybrid.",
        "Paired circular 7-day block bootstrap, descriptive intervals; no guaranteed coverage under regime shifts.",
        "Final-label publication lag assumed 45 days after local month end. Forecast and data vintages unverified.",
        "Hypothetical national share, heuristic scenarios, no asset, fees, PPA, intraday, market impact or operational trading claim."]})
    Path("q3-frozen-report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("Q3_FROZEN="+json.dumps({k:v for k,v in result.items() if k not in ("daily","sources")},separators=(",",":"),allow_nan=False),flush=True)

from market_risk import build_rows as build_market
if __name__=="__main__":main()
