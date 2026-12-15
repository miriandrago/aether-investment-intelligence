"""Follow-up source audit: distinguish missing interim vintages from missing data.

Uses the six fixed samples in uk_source_audit, checking latest data and
explicit settlement runs. No model fitting, raw data publication or vintage
assumptions. Latest revised observations are not point-in-time labels.
"""
import collections
import json, math
from pathlib import Path
from uk_source_audit import (
    get_json, timestamp, start_time, NESO, ELEXON, RESOURCE,
    DATES, PERIODS, UK, UTC, dt,
)

RUN_TYPES=(None,"II","SF","R1","R2","R3","RF")

def summary(forecasts, actual, date, period):
    start=start_time(date,period)
    cutoff=dt.datetime.combine(dt.date.fromisoformat(date)-dt.timedelta(days=1),dt.time(12),UK).astimezone(UTC)
    fc={str(r["Generator_Name"]):r for r in forecasts if r.get("Generator_Name") and r.get("Timestamp") and timestamp(r["Timestamp"],UK)<=cutoff and timestamp(r["Datetime"],UTC)==start}
    eligible=collections.defaultdict(list)
    bm_overlap=set()
    run_counts=collections.Counter()
    wrong_end=0
    for r in actual:
        run_counts[str(r.get("settlementRunType"))]+=1
        if r.get("bmUnit") in fc:bm_overlap.add(r["bmUnit"])
        key=r.get("nationalGridBmUnitId")
        if key not in fc:continue
        if not r.get("halfHourEndTime") or timestamp(r["halfHourEndTime"],UTC)!=start+dt.timedelta(minutes=30):
            wrong_end+=1;continue
        eligible[key].append(r)
    usable=0;duplicates=0;bad=0;negative=0;over_capacity=0;published=0
    errors=[];lags=[]
    for key,rows in eligible.items():
        if len(rows)!=1:duplicates+=1;continue
        r=rows[0];f=fc[key]
        try:
            cap=float(f["Capacity"]); forecast=float(f["Wind_Forecast"]); actual_mw=2*float(r["quantity"])
            if not all(math.isfinite(v) for v in (cap,forecast,actual_mw)) or cap<=0:raise ValueError("invalid numbers")
        except (KeyError,TypeError,ValueError):bad+=1;continue
        negative+=actual_mw<0;over_capacity+=actual_mw>cap
        # Do not clip or silently discard negative volumes or capacity exceedances.
        usable+=1;errors.append(abs(actual_mw-forecast))
        if r.get("publishTime"):
            published+=1;lags.append((timestamp(r["publishTime"],UTC)-start).total_seconds()/3600)
    return {"actual_rows":len(actual),"run_counts":dict(run_counts),"forecast_units_at_cutoff":len(fc),
            "exact_ngc_matches":len(eligible),"bm_unit_overlap":len(bm_overlap),"wrong_end":wrong_end,
            "duplicate_units":duplicates,"invalid_numeric_units":bad,"numeric_matched_units":usable,
            "negative_metered_units":negative,"above_forecast_capacity_units":over_capacity,
            "matched_publish_time_present":published,"matched_publish_lag_hours_range":[min(lags),max(lags)] if lags else None,
            "fields":sorted(actual[0]) if actual else []}

def main():
    out=[]
    for date in DATES:
        for period in PERIODS:
            try:
                f=get_json(NESO,{"resource_id":RESOURCE,"filters":json.dumps({"Date":date,"Settlement_Period":period}),"limit":1000})
                if not f.get("success"):raise ValueError("NESO unsuccessful")
                result=f["result"];forecasts=result["records"]
                if result.get("total",len(forecasts))>len(forecasts):raise ValueError("Truncated forecasts")
            except Exception as exc:
                out.append({"date":date,"period":period,"forecast_error":str(exc)});continue
            runs=[]
            for run in RUN_TYPES:
                params={"settlementDate":date,"settlementPeriod":period,"format":"json"}
                if run is not None:params["settlementRunType"]=run
                try:
                    data=get_json(ELEXON,params)["data"]
                    runs.append({"requested_run":run or "default",**summary(forecasts,data,date,period)})
                except Exception as exc:runs.append({"requested_run":run or "default","error":str(exc)})
            out.append({"date":date,"period":period,"runs":runs})
            print("UK_VINTAGE_SAMPLE="+json.dumps(out[-1],separators=(",",":")),flush=True)
    report={"status":"source_vintage_audit_only","samples":out,"limitations":["Exact identifier and timestamp matches are necessary but not proof of metering equivalence.","Default or later settlement runs may contain revisions unavailable at historical decision times. Do not use as historical features without verified availability.","MWh per half hour multiplied by two to obtain mean MW; no clipping or performance claims.","Publication times and commercial data rights remain to be assessed."]}
    Path("uk-vintage-audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_VINTAGE_AUDIT="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if not any("actual_rows" in r for s in out for r in s.get("runs",[])):raise SystemExit("No successful actual data responses")
if __name__=="__main__":main()
