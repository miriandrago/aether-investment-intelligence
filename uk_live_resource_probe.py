"""Read-only compatibility probe of documented current NESO resources.

No prediction or prospective data capture. Do not fabricate missing issue
timestamps from receipt time. Aggregate diagnostics only.
"""
import datetime as dt,json,math
from pathlib import Path
from uk_source_audit import get_json,NESO,RESOURCE,UTC,UK,start_time
from uk_prospective_forecast import probe_schedule,source_timestamp,select_forecasts

LIVE={"day_ahead":"90e581e9-2d7f-4eaa-8fe0-6e323ee0f5f7",
      "fourteen_day":"342aae25-d3a6-436c-b168-db8b247ccb83"}

def schema_summary(response):
    if not response.get("success"):raise ValueError("Source unsuccessful")
    r=response["result"];rows=r["records"]
    return {"total":r.get("total"),"sample_rows":len(rows),"fields":sorted({k for row in rows for k in row}),
            "timestamp_present":sum(bool(x.get("Timestamp")) for x in rows),
            "dates":sorted({str(x.get("Date")) for x in rows if x.get("Date")})}

def inspect_slot(response,date,period,received_at):
    s=schema_summary(response)
    rows=response["result"]["records"]
    if s["total"]!=len(rows):raise ValueError("Truncated slot")
    target=start_time(date,period)
    units=set();valid=set();wrong=0
    for row in rows:
        try:
            unit=row["Generator_Name"]
            if not isinstance(unit,str) or not unit.strip():raise ValueError()
            units.add(unit)
            if source_timestamp(row["Datetime"],UTC)!=target:wrong+=1;continue
            f,c=float(row["Wind_Forecast"]),float(row["Capacity"])
            if math.isfinite(f) and math.isfinite(c) and f>=0 and c>0:valid.add(unit)
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError):continue
    selected,diag=select_forecasts(response,date,period,received_at)
    return {**s,"distinct_units":len(units),"valid_target_numeric_units":len(valid),
            "wrong_target_rows":wrong,"strict_issue_time_eligible_units":len(selected),"selection":diag}

def request(resource,params):
    return get_json(NESO,{"resource_id":resource,**params})

def main():
    now=dt.datetime.now(UTC).isoformat();out={}
    for name,resource in LIVE.items():
        report={"resource":resource,"slots":[]}
        try:report["schema_sample"]=schema_summary(request(resource,{"limit":5}))
        except Exception as exc:report["schema_error"]=str(exc)
        for date,period in probe_schedule(now):
            r={"date":date,"period":period}
            try:
                response=request(resource,{"filters":json.dumps({"Date":date,"Settlement_Period":period}),"limit":1000})
                r.update(inspect_slot(response,date,period,dt.datetime.now(UTC).isoformat()))
            except Exception as exc:r["error"]=str(exc)
            report["slots"].append(r)
        out[name]=report
    result={"status":"live_resource_compatibility_probe","started_at":now,"historical_resource":RESOURCE,"resources":out,
        "limitations":["A single early sample may precede daily publication. No raw observations, forecasts or identifiers emitted.",
        "No verified identifier overlap or model portability; missing issue timestamps are not replaced by receipt times.",
        "No actual prospective pilot or commercial rights clearance."]}
    Path("uk-live-resource-probe.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("UK_LIVE_RESOURCE_PROBE="+json.dumps(result,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
