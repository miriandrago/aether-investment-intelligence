"""Audit label availability before the expanded benchmark's first test date.

No inference of publish times from run type. Check a fixed first/last
training/calibration slot per month, all archived settlement run types.
"""
import collections,json
from pathlib import Path
from uk_source_audit import get_json,NESO,ELEXON,RESOURCE,start_time,UK,UTC,dt
from uk_expanded_portfolio import schedule
from uk_retrospective_pilot import join
from observation_vintage import available_observations

RUNS=("II","SF","R1","R2","R3","RF")

def audit_schedule():
    slots=schedule()
    out=[]
    for m in range(1,8):
        chosen=[x for x in slots if int(x[0][5:7])==m]
        out.extend((chosen[0],chosen[-1]))
    return out

def summarize(rows,actual,cutoff,date,period):
    end=start_time(date,period)+dt.timedelta(minutes=30)
    units={r["unit"] for r in rows}
    selected=[r for r in actual if r.get("nationalGridBmUnitId") in units]
    chosen,diag=available_observations(selected,cutoff)
    eligible={k[0]:v[1] for k,v in chosen.items() if k[1]==end}
    rf={r["unit"]:r["actual"]*.5 for r in rows}
    diff=[abs(eligible[k]-rf[k]) for k in eligible]
    return {"rf_matched_units":len(units),"available_units":len(eligible),
            "coverage":len(eligible)/len(units) if units else None,
            "mean_absolute_revision_mwh":sum(diff)/len(diff) if diff else None,
            "availability_diagnostics":diag}

def main():
    first_test=min(d for d,p in schedule() if d>="2025-08-01")
    cutoff=dt.datetime.combine(dt.date.fromisoformat(first_test)-dt.timedelta(days=1),dt.time(12),UK).astimezone(UTC).isoformat()
    samples=[]
    for date,period in audit_schedule():
        r={"date":date,"period":period,"runs":{}}
        try:
            f=get_json(NESO,{"resource_id":RESOURCE,"filters":json.dumps({"Date":date,"Settlement_Period":period}),"limit":1000})
            if not f.get("success") or f["result"]["total"]>len(f["result"]["records"]):raise ValueError("Incomplete forecast response")
            all_actual=[]
            for run in RUNS:
                try:
                    a=get_json(ELEXON,{"settlementDate":date,"settlementPeriod":period,"settlementRunType":run,"format":"json"})["data"]
                    a=[x for x in a if x.get("settlementRunType")==run]
                    r["runs"][run]={"rows":len(a),"publish_time_present":sum(bool(x.get("publishTime")) for x in a)}
                    all_actual.extend(a)
                    if run=="RF":rf=a
                except Exception as exc:r["runs"][run]={"error":str(exc)}
            if any("error" in v for v in r["runs"].values()):raise ValueError("One or more vintage requests failed")
            rows,counts=join(f["result"]["records"],rf,date,period)
            if not rows:raise ValueError("No RF-matched eligible forecast units")
            r.update(summarize(rows,all_actual,cutoff,date,period))
        except Exception as exc:r["error"]=str(exc)
        samples.append(r)
        print("UK_ASOF_SLOT="+json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
    good=[r for r in samples if "error" not in r]
    report={"status":"historical_label_availability_audit_only","cutoff_utc":cutoff,"first_test_date":first_test,
            "planned_slots":len(samples),"successful_slots":len(good),"samples":samples,
            "rf_matched_units_total":sum(r["rf_matched_units"] for r in good),
            "available_units_total":sum(r["available_units"] for r in good),
            "limitations":["Availability at first test decision only; a stricter fit/calibration cutoff would also be needed.",
            "Missing publication timestamps are not inferred. Missing archived runs do not establish historical nonavailability.",
            "Fixed 14-slot feasibility sample, not an operational backtest or a commercial data rights check."]}
    Path("uk-asof-label-audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_ASOF_LABEL_AUDIT="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if len(good)!=len(samples):raise SystemExit("Incomplete availability audit")
if __name__=="__main__":main()
