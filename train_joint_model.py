"""Research-only real-model export and authenticated historical replay."""
import os,json,hashlib
from pathlib import Path
from datetime import datetime,timedelta,timezone
import numpy as np
from aether import SMARD,timestamp,iso
from weather_risk import START,weather_archive,joined_rows,split
from confirmatory_weather import TEST_START
from financial_calibration import EXTENDED_MONTHS
from q3_frozen import acquire_months,WINDOWS
from confirmatory_policy import available
from german_settlement import read_prices,quarter_series,Q
from train_wind_model import train_export
from wind_inference import FILES,predict_batch
from market_risk import build_rows,partition,LEVELS,DAY
from joint_tail_risk import rank_uniform,joint_paths
from joint_inference import PRICE_FILES,SCHEMA,digest,evaluate_request
from joint_contract_risk import compare_contracts
from temporal_risk import full_days
from financial_policy import SHARE
ORIGIN="2026-09-01"
END="2026-10-01"

def main():
    from xgboost import XGBRegressor
    from fastapi.testclient import TestClient
    from api import app
    root=Path("joint-model");root.mkdir(exist_ok=True)
    origin,end=timestamp(ORIGIN),timestamp(END)
    months,_=acquire_months()
    # Final September outcomes are not needed for model training or replay.
    months.pop("202609")
    rebap,_=read_prices({**EXTENDED_MONTHS,**months})
    start=timestamp(TEST_START)
    actual,_=quarter_series(4067,"DE",start,origin)
    da,_=quarter_series(4169,"DE-LU",start,origin)
    market=build_rows(da,actual,rebap,start,origin)
    tr=[r for r in market if available(r[0]//DAY*DAY,origin)]
    if len(tr)<20*96:raise ValueError("Insufficient available market training")
    x=np.array([r[1] for r in tr]);y=np.array([r[2] for r in tr])
    for j in range(3):
        for i,q in enumerate(LEVELS):
            m=XGBRegressor(objective="reg:quantileerror",quantile_alpha=float(q),n_estimators=100,max_depth=3,min_child_weight=30,learning_rate=.05,reg_lambda=2.,random_state=42,n_jobs=2,tree_method="hist")
            m.fit(x,y[:,j]);m.save_model(root/f"market_{j}_{i}.json")
    # Historical wind model and forecast templates. Target day uses forecasts
    # only: avoid fetching actual generation for September.
    w,_=weather_archive(windows=WINDOWS)
    sm=SMARD(timestamp(START),end)
    op=sm.series("wind_forecast_on")
    # Fetch observed hourly generation only before replay origin.
    historical=SMARD(timestamp(START),origin)
    rows=joined_rows(w,historical.series("onshore"),op)
    manifest=train_export(rows,root/"wind")
    _,_,test=split(rows,24,TEST_START,ORIGIN)
    eligible=[]
    for ix in full_days(test):
        t=test[ix[0]][0];keys=[t+j*Q for j in range(96)]
        if available(t,origin) and all(k in actual and k in da and k in rebap for k in keys):
            eligible.append((t,ix,keys))
    history=[]
    for t,ix,keys in eligible[-60:]:
        yy=np.array([actual[k] for k in keys]).reshape(24,4)
        if not np.allclose(yy.sum(axis=1),[test[i][2] for i in ix],rtol=.002,atol=1):raise ValueError("Energy mismatch")
        req=[{"target_utc":iso(test[i][0]),"reference_utc":iso(test[i][0]-86400000),"winds_ms":test[i][1][:6],"operator_mwh":test[i][3]} for i in ix]
        preds=predict_batch(root/"wind",req)
        med=np.array([r["quantiles_mwh"]["p50"] for r in preds])
        frac=np.divide(yy,yy.sum(axis=1,keepdims=True),out=np.full_like(yy,.25),where=yy.sum(axis=1,keepdims=True)>0)
        history.append({"start":t,"error":yy.sum(axis=1)-med,"fractions":frac,
            "prices":np.array([[da[k],rebap[k][0]-da[k],rebap[k][1]-da[k]] for k in keys])})
    np.savez_compressed(root/"templates.npz",generation_ranks=rank_uniform([h["error"] for h in history]),
        price_ranks=rank_uniform([h["prices"] for h in history]),fractions=np.array([h["fractions"] for h in history]),starts=np.array([h["start"] for h in history]))
    names=list(PRICE_FILES)+["templates.npz","wind/manifest.json"]+["wind/"+n for n in FILES]
    m={"schema":SCHEMA,"origin_utc":iso(origin),"end_utc":iso(end),
        "market_training_sha256":hashlib.sha256(json.dumps(tr,separators=(",",":")).encode()).hexdigest(),
        "market_training_quarters":len(tr),"files":{n:digest(root/n) for n in names}}
    (root/"joint-manifest.json").write_text(json.dumps(m,indent=2))
    hours=[]
    for i in range(24):
        t=origin+i*3600000
        hours.append({"target_utc":iso(t),"reference_utc":iso(t-86400000),
            "winds_ms":[v for name in w for v in w[name][t]],"operator_mwh":op[t]})
    lag={}
    for name,n in (("d2",2),("d7",7)):
        t=origin-n*DAY;lag[name+"_day_utc"]=iso(t)
        lag[name+"_da"]=[da[t+j*Q] for j in range(96)]
        lag[name+"_wind"]=[actual[t+j*Q] for j in range(96)]
    payload={"day_start_utc":iso(origin),"hours":hours,"market_history":lag,"national_share":SHARE,
        "nomination_mwh":np.repeat([r["operator_mwh"]*SHARE/4 for r in hours],4).tolist(),
        "contracts":[{"contract_mw":v,"ppa_price":80.} for v in (0.,10.,20.)],"cash_floor_eur":10000.}
    os.environ["AETHER_TOKEN"]="ci-local-joint-token";os.environ["AETHER_JOINT_MODEL_DIR"]=str(root.resolve())
    client=TestClient(app);url="/energy-risk/joint-forecast-contract";headers={"X-Aether-Token":"ci-local-joint-token"}
    assert client.post(url,json=payload).status_code==401
    r=client.post(url,json=payload,headers=headers)
    assert r.status_code==200,r.text
    result=r.json();assert result["template_count"]==len(history) and len(result["alternatives"])==3
    # Validate integrity guard using a corrupt manifest hash without retaining it.
    orig=(root/"joint-manifest.json").read_text();m["files"]["templates.npz"]="0"*64
    (root/"joint-manifest.json").write_text(json.dumps(m))
    try:assert client.post(url,json=payload,headers=headers).status_code==422
    finally:(root/"joint-manifest.json").write_text(orig)
    report={"http_status":r.status_code,"unauthorized_status":401,"tamper_rejection_status":422,
        "market_training_quarters":len(tr),"wind_training_sha256":manifest["input_sha256"],
        "template_count":len(history),"origin_utc":iso(origin),"result":result,
        "limitations":["Historical research replay with hypothetical contract prices and national share. No realized target-day outcomes used for inference.","Package generated locally in CI; not uploaded for commercial distribution."]}
    Path("joint-export-report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("JOINT_EXPORT="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
