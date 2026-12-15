"""Train the fixed research XGBoost residual model and export native JSON."""
import json,hashlib
from pathlib import Path
import numpy as np
from aether import SMARD,timestamp
from weather_risk import START,TRAIN_END,WINDOWS,weather_archive,joined_rows,HOUR
from wind_inference import FEATURES,FILES,LEVELS,predict

def train_export(rows,directory):
    from xgboost import XGBRegressor
    train=[r for r in rows if timestamp(START)<=r[0]<timestamp(TRAIN_END)-48*HOUR]
    if len(train)<4500: raise ValueError("Insufficient training rows")
    x=np.array([r[1]+[r[3]] for r in train])
    y=np.array([r[2]-r[3] for r in train])
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    hashes={}
    for q,name in zip(LEVELS,FILES):
        m=XGBRegressor(objective="reg:quantileerror",quantile_alpha=q,n_estimators=160,max_depth=4,min_child_weight=20,reg_lambda=1.,learning_rate=.05,random_state=42,n_jobs=2,tree_method="hist")
        m.fit(x,y)
        path=directory/name
        m.save_model(path)
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest={"schema":"aether-conditional-wind-v1","features":list(FEATURES),"files":hashes,
        "input_sha256":hashlib.sha256(json.dumps(train,separators=(",",":")).encode()).hexdigest(),
        "training_period":"October 2024–April 2025 with 48-hour embargo","training_n":len(train)}
    (directory/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest
def main():
    w,_=weather_archive(windows=WINDOWS[:4])
    source=SMARD(timestamp(START),timestamp(TRAIN_END))
    rows=joined_rows(w,source.series("onshore"),source.series("wind_forecast_on"))
    manifest=train_export(rows,Path("wind-model"))
    result=predict("wind-model","2025-05-01T12:00:00Z","2025-04-30T12:00:00Z",[8,5,7,4,6,3],12000)
    import os
    from fastapi.testclient import TestClient
    from api import app
    os.environ["AETHER_TOKEN"]="ci-local-smoke-token"
    os.environ["AETHER_WIND_MODEL_DIR"]=str(Path("wind-model").resolve())
    client=TestClient(app)
    payload={"target_utc":"2025-05-01T12:00:00Z","reference_utc":"2025-04-30T12:00:00Z","winds_ms":[8,5,7,4,6,3],"operator_mwh":12000}
    response=client.post("/energy-risk/predict",json=payload,headers={"X-Aether-Token":"ci-local-smoke-token"})
    assert response.status_code==200,response.text
    assert response.json()["quantiles_mwh"]==result["quantiles_mwh"]
    assert client.post("/energy-risk/predict",json=payload).status_code==401
    from datetime import datetime,timedelta
    hours=[]
    for i in range(24):
        t=datetime.fromisoformat("2025-05-01T00:00:00+00:00")+timedelta(hours=i)
        hours.append({**payload,"target_utc":t.isoformat(),"reference_utc":(t-timedelta(hours=24)).isoformat(),
                      "day_ahead_prices":[80]*4,"imbalance_prices":[200]*4})
    stress=client.post("/energy-risk/forecast-stress",json={"hours":hours,"national_share":.001,"contract":"baseload","contract_mw":10,"ppa_price":80},headers={"X-Aether-Token":"ci-local-smoke-token"})
    assert stress.status_code==200,stress.text
    body=stress.json()
    assert body["forecast_hours"]==24 and len(body["forecasts"])==24
    assert len(body["scenario_cash_flows"])==3
    assert all(len(v)==3 for v in body["scenario_cash_flows"].values())
    print("MODEL_EXPORT="+json.dumps({"manifest":manifest,"synthetic_input_smoke":result,"authenticated_api_http_status":response.status_code,
          "integrated_stress_http_status":stress.status_code,"integrated_stress_hours":24,"scenario_cash_flows":body["scenario_cash_flows"]}),flush=True)
if __name__=="__main__":main()
