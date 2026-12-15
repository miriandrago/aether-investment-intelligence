"""Bounded NESO/Elexon source compatibility audit; no performance evaluation.

Three prespecified delivery dates (winter, summer, DST transition), two
settlement periods each. No raw data committed. Inspect identifier overlap,
publication cutoff and timestamp conventions before designing a backtest.
"""
import datetime as dt
import json, urllib.parse, urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

RESOURCE="81413643-508e-4358-8414-c87e7c4bcc43"
NESO="https://api.neso.energy/api/3/action/datastore_search"
ELEXON="https://data.elexon.co.uk/bmrs/api/v1/datasets/B1610"
DATES=("2025-02-03","2025-07-07","2025-10-26")
PERIODS=(1,12)
UK=ZoneInfo("Europe/London")
UTC=dt.timezone.utc
MAX_BYTES=8*1024*1024

def get_json(url, params):
    req=urllib.request.Request(url+"?"+urllib.parse.urlencode(params),headers={"User-Agent":"Aether-source-audit/0.1","Accept":"application/json"})
    with urllib.request.urlopen(req,timeout=45) as response:
        raw=response.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES:raise ValueError("Response exceeds bounded audit")
    return json.loads(raw)

def timestamp(s,zone):
    v=dt.datetime.fromisoformat(s.replace("Z","+00:00"))
    if v.tzinfo is None:v=v.replace(tzinfo=zone)
    return v.astimezone(UTC)

def start_time(date,period):
    return dt.datetime.combine(dt.date.fromisoformat(date),dt.time(),UK).astimezone(UTC)+dt.timedelta(minutes=30*(period-1))

def audit(date,period):
    start=start_time(date,period)
    cutoff=dt.datetime.combine(dt.date.fromisoformat(date)-dt.timedelta(days=1),dt.time(12),UK).astimezone(UTC)
    response=get_json(NESO,{"resource_id":RESOURCE,"filters":json.dumps({"Date":date,"Settlement_Period":period}),"limit":1000})
    if not response.get("success"):raise ValueError("NESO unsuccessful")
    result=response["result"]; forecasts=result["records"]
    if result.get("total",len(forecasts))>len(forecasts):raise ValueError("Truncated forecast sample")
    actual=get_json(ELEXON,{"settlementDate":date,"settlementPeriod":period,"settlementRunType":"II","format":"json"})["data"]
    fids={str(r["Generator_Name"]) for r in forecasts if r.get("Generator_Name")}
    aids={str(r["nationalGridBmUnitId"]) for r in actual if r.get("nationalGridBmUnitId")}
    selected=[r for r in forecasts if r.get("Timestamp") and timestamp(r["Timestamp"],UK)<=cutoff]
    selected_ids={str(r["Generator_Name"]) for r in selected}
    offsets={}
    for r in forecasts:
        k=str((timestamp(r["Datetime"],UTC)-start).total_seconds()/60)
        offsets[k]=offsets.get(k,0)+1
    actual_offsets={}
    for r in actual:
        if r.get("halfHourEndTime"):
            k=str((timestamp(r["halfHourEndTime"],UTC)-start).total_seconds()/60)
            actual_offsets[k]=actual_offsets.get(k,0)+1
    return {"date":date,"period":period,"forecast_rows":len(forecasts),"actual_rows":len(actual),"forecast_units":len(fids),"actual_units":len(aids),"exact_identifier_overlap":len(fids&aids),"before_noon_d_minus_1_units":len(selected_ids),"before_cutoff_and_matched":len(selected_ids&aids),"forecast_datetime_offset_minutes_from_expected_start":offsets,"actual_end_offset_minutes_from_expected_start":actual_offsets,"actual_publish_time_present":sum(bool(r.get("publishTime")) for r in actual),"forecast_fields":sorted(forecasts[0]) if forecasts else [],"actual_fields":sorted(actual[0]) if actual else []}

def main():
    out=[]
    for date in DATES:
        for period in PERIODS:
            try:out.append(audit(date,period))
            except Exception as exc:out.append({"date":date,"period":period,"error":str(exc)})
    report={"status":"source_audit_only","neso_resource":RESOURCE,"samples":out,"limitations":["Forecast publication timestamp documented as UK local time; audit dates avoid ambiguous publication hour, not a general DST parser.","Interim settlement quantities are MWh, not MW; observation vintage and release lag must be established separately.","Exact ID overlap is not proof of metering equivalence or asset identity. No forecast accuracy, customer value or license clearance claim."]}
    Path("uk-source-audit.json").write_text(json.dumps(report,indent=2))
    print("UK_SOURCE_AUDIT="+json.dumps(report,separators=(",",":")),flush=True)
    if all("error" in r for r in out):raise SystemExit("All audit requests failed")
if __name__=="__main__":main()
