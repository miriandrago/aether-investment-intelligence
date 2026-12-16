"""Read-only settlement observation feasibility and prospective selection.

The run type is explicit; no fallback to later revised labels or inferred
publication dates. This is a feasibility probe, not a registered pilot.
"""
import collections,datetime as dt,json,math
from pathlib import Path
from uk_source_audit import get_json,NESO,ELEXON,UK,UTC,start_time
from uk_live_resource_probe import LIVE
from prospective_risk_panel import case_key
from prospective_risk_ledger import digest
from observation_vintage import utc

def timestamp_diagnostics(rows,units,date,period,run):
    """Aggregate timestamp formats; never infer a missing offset."""
    expected=start_time(date,period)+dt.timedelta(minutes=30)
    counts=collections.Counter(); examples=set(); fields=set()
    for r in rows:
        if r.get("nationalGridBmUnitId") not in units or r.get("settlementRunType")!=run:continue
        fields.update(r.keys())
        value=r.get("halfHourEndTime")
        if value is None:counts["missing_end"]+=1;continue
        if not isinstance(value,str):counts["non_string_end"]+=1;continue
        try:
            parsed=dt.datetime.fromisoformat(value.replace("Z","+00:00"))
        except ValueError:counts["malformed_end"]+=1;continue
        if parsed.tzinfo is None:
            counts["naive_end"]+=1
            counts["naive_wall_clock_matches_utc"]+=int(parsed==expected.replace(tzinfo=None))
            counts["naive_wall_clock_matches_uk"]+=int(parsed==expected.astimezone(UK).replace(tzinfo=None))
        else:counts["aware_exact_end" if parsed.astimezone(UTC)==expected else "aware_wrong_end"]+=1
        if len(examples)<5:examples.add(value)
    return {"counts":dict(counts),"timestamp_examples":sorted(examples),"fields":sorted(fields),"expected_end_utc":expected.isoformat()}

RUNS=("II","SF","R1","RF")

def settlement_end(row,date,period,allow_naive_utc=False):
    """Experimental source-specific normalization, requiring independent slot keys."""
    value=row["halfHourEndTime"]
    try:return utc(value),False
    except ValueError:
        if not allow_naive_utc or not isinstance(value,str):raise
        parsed=dt.datetime.fromisoformat(value)
        if parsed.tzinfo is not None or "T" not in value:raise ValueError("Invalid naive end")
        if row.get("settlementDate")!=date or type(row.get("settlementPeriod")) is not int or row["settlementPeriod"]!=period:
            raise ValueError("Missing or inconsistent settlement slot keys")
        expected=start_time(date,period)+dt.timedelta(minutes=30)
        if parsed!=expected.replace(tzinfo=None):raise ValueError("Naive end does not match expected UTC")
        return parsed.replace(tzinfo=UTC),True

def select_observations(rows,*,date,period,run,units,received_at,allow_naive_utc=False):
    if run not in RUNS or period not in (13,37):raise ValueError("Unsupported run or period")
    if not isinstance(rows,list):raise ValueError("Expected settlement rows")
    target=start_time(date,period)
    case_key("probe",target.isoformat(),.5)
    end=target+dt.timedelta(minutes=30)
    received=utc(received_at)
    if received<end:raise ValueError("Delivery interval not completed")
    units=set(units)
    if not units or any(not isinstance(u,str) or not u.strip() for u in units):
        raise ValueError("Require fixed unit cohort")
    candidates=collections.defaultdict(list)
    counts=collections.Counter()
    for r in rows:
        u=r.get("nationalGridBmUnitId")
        if u not in units:continue
        if r.get("settlementRunType")!=run:
            counts["wrong_run"]+=1;continue
        try:
            parsed,normalized=settlement_end(r,date,period,allow_naive_utc)
            counts["naive_utc_normalized"]+=int(normalized)
            if parsed!=end:
                counts["wrong_target"]+=1;continue
        except (TypeError,ValueError,KeyError,AttributeError,OverflowError):
            counts["invalid_end"]+=1;continue
        candidates[u].append(r)
    out={}
    for u,rr in candidates.items():
        if len(rr)!=1:
            counts["duplicate_units"]+=1;continue
        r=rr[0]
        try:
            if isinstance(r["quantity"],bool):raise ValueError("Invalid quantity")
            quantity=float(r["quantity"])
            if not math.isfinite(quantity):raise ValueError("Invalid quantity")
            raw=r.get("publishTime")
            published=utc(raw) if raw is not None and raw!="" else None
            if published is not None and not end<=published<=received:
                raise ValueError("Invalid publication chronology")
            out[u]={"unit":u,"target_end":end.isoformat(),"received_at":received.isoformat(),
                    "actual_mwh":quantity,"source_sha256":digest(r),
                    "source_publish_time":published.isoformat() if published is not None else None}
            counts["without_source_publication"]+=int(published is None)
            counts["negative_quantity"]+=int(quantity<0)
        except (TypeError,ValueError,KeyError,AttributeError,OverflowError):
            counts["invalid_latest"]+=1
    return out,{"planned_units":len(units),"source_rows":len(rows),"eligible_units":len(out),
                "missing_units":len(units)-len(out),**dict(counts)}

def request_observations(date,period,run):
    rows=get_json(ELEXON,{"settlementDate":date,"settlementPeriod":period,"settlementRunType":run,"format":"json"})["data"]
    return rows,dt.datetime.now(UTC).isoformat()

def cohort(now):
    # Feasibility proxy only: current forecast IDs, not a registered cohort.
    date=(utc(now).astimezone(UK).date()+dt.timedelta(days=1)).isoformat()
    r=get_json(NESO,{"resource_id":LIVE["fourteen_day"],"filters":json.dumps({"Date":date,"Settlement_Period":13}),"limit":1000})
    if not r.get("success"):raise ValueError("Current forecast request failed")
    result=r["result"];rows=result["records"]
    if result.get("total")!=len(rows):raise ValueError("Incomplete forecast response")
    return {r["Generator_Name"] for r in rows if isinstance(r.get("Generator_Name"),str) and r["Generator_Name"].strip()}

def probe_schedule(now):
    day=utc(now).astimezone(UK).date()
    return [((day-dt.timedelta(days=age)).isoformat(),13 if i%2==0 else 37,age)
            for i,age in enumerate((7,21,45,90))]

def main():
    now=dt.datetime.now(UTC).isoformat()
    report={"status":"current_settlement_feasibility_only","started_at":now,"samples":[],
        "limitations":["Current 14-day forecast IDs are a compatibility proxy only, not a frozen cohort.",
          "Explicit run types queried separately, no fallback or substitution.",
          "Receipt time records this probe, not historical availability; missing source publication is not imputed.",
          "Availability at four sampled ages cannot establish routine latency or metering equivalence.",
          "Experimental naive UTC normalization requires exact settlementDate, settlementPeriod and expected UTC end; default remains strict.",
          "Aggregate counts only; no ongoing collection, actual pilot or rights clearance."]}
    try:
        units=cohort(now)
        if not units:raise ValueError("Empty current forecast cohort")
        report["current_forecast_units"]=len(units)
        for date,period,age in probe_schedule(now):
            item={"date":date,"period":period,"age_days":age,"runs":{}}
            for run in RUNS:
                try:
                    rows,received=request_observations(date,period,run)
                    _,diag=select_observations(rows,date=date,period=period,run=run,units=units,received_at=received)
                    _,experimental=select_observations(rows,date=date,period=period,run=run,units=units,received_at=received,allow_naive_utc=True)
                    item["runs"][run]={**diag,"experimental_naive_utc":experimental,
                                       "timestamp_diagnostics":timestamp_diagnostics(rows,units,date,period,run)}
                except Exception as exc:item["runs"][run]={"error":str(exc)}
            report["samples"].append(item)
            print("UK_SETTLEMENT_SLOT="+json.dumps(item,separators=(",",":"),allow_nan=False),flush=True)
    except Exception as exc:report["error"]=str(exc)
    Path("uk-current-settlement-probe.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_CURRENT_SETTLEMENT_PROBE="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if "error" in report:raise SystemExit("Settlement feasibility probe blocked")
if __name__=="__main__":main()
