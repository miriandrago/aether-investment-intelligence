"""Reproducible public-data experiment. No fallback to synthetic observations."""
import argparse,json,hashlib
from pathlib import Path
from aether import SMARD,timestamp,iso
from predictive_risk import fit,evaluate,predict,financial_paths,HOUR

def experiment(source):
    f=source.series("wind_forecast_on")
    a=source.series("onshore")
    rows=[(t,f[t],a[t]) for t in sorted(set(f)&set(a)) if f[t]>=0 and a[t]>=0]
    train=[r for r in rows if timestamp("2024-10-01")<=r[0]<timestamp("2024-11-01")]
    cal=[r for r in rows if timestamp("2024-11-01")<=r[0]<timestamp("2024-12-01")]
    test=[r for r in rows if timestamp("2024-12-01")<=r[0]<timestamp("2024-12-16")]
    for part,expected in ((train,744),(cal,720),(test,360)):
        if len(part)<.95*expected:
            raise ValueError("Insufficient matched public observations; no synthetic replacement")
    model=fit(train,cal)
    metrics=evaluate(model,test)
    day=[r for r in test if timestamp("2024-12-12")<=r[0]<timestamp("2024-12-13")]
    if len(day)!=24: raise ValueError("Reference day incomplete")
    path=financial_paths(model,[(t,f) for t,f,a in day],.001,25,80,80,180,250)
    return {"status":"public_data_experiment","source":"SMARD published German onshore wind generation and forecast, hourly MWh","source_urls":source.sources,
            "training_period":"2024-10-01 to 2024-10-31 UTC","calibration_period":"2024-11-01 to 2024-11-30 UTC","test_period":"2024-12-01 to 2024-12-15 UTC",
            "model":model,"metrics":metrics,"input_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
            "reference_day":[{"timestamp":iso(t),"published_forecast_mwh":f,"actual_mwh":a,"p10":predict(model,t,f)[0],"p50":predict(model,t,f)[1],"p90":predict(model,t,f)[2]} for t,f,a in day],
            "illustrative_financial_scenarios":path,
            "limitations":["Published forecast vintage and observation release timing not verified; chronological retrospective validation, not a trading backtest.","National onshore wind only; no asset-level or weather-model calibration. No independent test across seasons.","Prices fixed and synthetic; reference day chosen as historical case, not for model fitting."]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="wind-calibration-report.json")
    args=p.parse_args()
    r=experiment(SMARD(timestamp("2024-10-01"),timestamp("2024-12-16")))
    Path(args.output).write_text(json.dumps(r,indent=2,allow_nan=False),encoding="utf-8")
    print("WIND_METRICS="+json.dumps(r["metrics"],allow_nan=False))
    print("WIND_CASE="+json.dumps({k:r[k] for k in ("status","source","training_period","calibration_period","test_period","metrics","reference_day","illustrative_financial_scenarios","limitations","input_sha256")},separators=(",",":"),allow_nan=False))
if __name__=="__main__": main()
