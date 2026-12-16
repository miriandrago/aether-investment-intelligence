"""German national wind data feasibility, not unit-level SDK transfer.

Source: Bundesnetzagentur | SMARD.de, CC BY 4.0.
Unofficial chart-data transport; official downloadable series are the source.
Four fixed normal weeks in 2025, quarter-hour MWh, no vintage guarantee.
"""
import datetime as dt,json,math,urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

BASE="https://www.smard.de/app/chart_data"
REGION="DE"
RES="quarterhour"
FILTERS={"wind_onshore_actual":4067,"wind_onshore_forecast":123,
         "wind_offshore_actual":1225,"wind_offshore_forecast":3791}
WEEKS=("2025-01-13","2025-04-14","2025-07-14","2025-10-13")
TZ=ZoneInfo("Europe/Berlin")
ATTRIBUTION="Bundesnetzagentur | SMARD.de (CC BY 4.0)"
STEP=900000

def get(url):
    req=urllib.request.Request(url,headers={"User-Agent":"Aether research data feasibility/1.0","Accept":"application/json"})
    with urllib.request.urlopen(req,timeout=35) as r:
        body=r.read(2*1024*1024+1)
    if len(body)>2*1024*1024:raise ValueError("Response exceeds size limit")
    return json.loads(body)

def epoch(day):
    return int(dt.datetime.combine(dt.date.fromisoformat(day),dt.time(),TZ).timestamp()*1000)

def parse(payload,start,end):
    data={};missing=0
    for row in payload["series"]:
        if not isinstance(row,list) or len(row)!=2 or type(row[0]) is not int:raise ValueError("Unexpected series row")
        t,v=row
        if not start<=t<end:continue
        if (t-start)%STEP or t in data:raise ValueError("Invalid or duplicate time grid")
        if v is None:missing+=1;data[t]=None;continue
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0:raise ValueError("Invalid wind MWh")
        data[t]=float(v)
    return data,missing

def summarize(actual,forecast):
    t=sorted(set(actual)&set(forecast))
    pairs=[(actual[k],forecast[k]) for k in t if actual[k] is not None and forecast[k] is not None]
    if not pairs:raise ValueError("No matched wind pairs")
    n=len(pairs);errors=[f-a for a,f in pairs]
    return {"matched_intervals":n,"forecast_mae_mwh":math.fsum(abs(x) for x in errors)/n,
        "signed_forecast_minus_actual_mean_mwh":math.fsum(errors)/n,
        "deficit_frequency":sum(x>0 for x in errors)/n,
        "total_positive_forecast_deficit_mwh":math.fsum(max(x,0) for x in errors),
        "total_actual_mwh":math.fsum(a for a,f in pairs)}

def main():
    report={"status":"german_aggregate_wind_source_feasibility","attribution":ATTRIBUTION,
      "source":"https://www.smard.de/en/downloadcenter/download-market-data/",
      "samples":[],"limitations":["National aggregated wind, not individual installations or a commercial portfolio.",
        "Chart interface unofficial; download licence does not guarantee automated access or availability.",
        "Historical forecast publication vintages not established; observed deficits are not actual balancing positions or costs.",
        "No scaling of UK model, no economic savings claim; fixed sample weeks only."]}
    try:
        indices={}
        for k,f in FILTERS.items():
            i=get(f"{BASE}/{f}/{REGION}/index_{RES}.json")["timestamps"]
            if not isinstance(i,list) or any(type(t) is not int for t in i):raise ValueError("Unexpected index")
            indices[k]=set(i)
        for day in WEEKS:
            start=epoch(day);end=epoch((dt.date.fromisoformat(day)+dt.timedelta(days=7)).isoformat())
            item={"week_start":day,"expected_intervals":(end-start)//STEP,"series":{}}
            series={}
            for k,f in FILTERS.items():
                if start not in indices[k]:raise ValueError("Prespecified week absent from index")
                p=get(f"{BASE}/{f}/{REGION}/{f}_{REGION}_{RES}_{start}.json")
                v,missing=parse(p,start,end)
                item["series"][k]={"time_keys":len(v),"missing_values":missing,
                    "nonmissing_values":len(v)-missing}
                series[k]=v
            item["onshore"]=summarize(series["wind_onshore_actual"],series["wind_onshore_forecast"])
            item["offshore"]=summarize(series["wind_offshore_actual"],series["wind_offshore_forecast"])
            report["samples"].append(item)
    except Exception as exc:report["error"]=str(exc)
    Path("de-smard-wind-probe.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DE_SMARD_WIND_PROBE="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if "error" in report:raise SystemExit("German source feasibility blocked")
if __name__=="__main__":main()
