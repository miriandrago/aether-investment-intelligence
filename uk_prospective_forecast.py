"""Read-only forecast feed probe and strict capture selection.

No live pilot, no raw source records written or uploaded. A capture time
is the actual retrieval completion time, not the provider issue timestamp.
"""
import collections,datetime as dt,math,json
from pathlib import Path
from uk_source_audit import get_json,NESO,RESOURCE,UK,UTC,start_time
from observation_vintage import utc
from prospective_risk_ledger import digest
from prospective_risk_panel import decision_cutoff,case_key

def source_timestamp(value,zone):
    t=dt.datetime.fromisoformat(value.replace("Z","+00:00"))
    if t.tzinfo is not None:return t.astimezone(UTC)
    candidates=set()
    for fold in (0,1):
        aware=t.replace(tzinfo=zone,fold=fold)
        v=aware.astimezone(UTC)
        if v.astimezone(zone).replace(tzinfo=None)==t:candidates.add(v)
    if len(candidates)!=1:raise ValueError("Ambiguous or nonexistent source timestamp")
    return candidates.pop()

def select_forecasts(response,date,period,received_at):
    if period not in (13,37):raise ValueError("Unsupported delivery period")
    target=start_time(date,period)
    case_key("probe",target.isoformat(),.5)
    received=utc(received_at)
    if received>decision_cutoff(target.isoformat()):
        raise ValueError("Forecast response arrived after decision cutoff")
    if not response.get("success"):raise ValueError("Forecast request unsuccessful")
    result=response["result"];records=result["records"]
    if result.get("total") is None or result["total"]!=len(records):
        raise ValueError("Incomplete or inconsistent source response")
    groups=collections.defaultdict(list);counts=collections.Counter()
    for r in records:
        try:
            unit=r["Generator_Name"]
            if not isinstance(unit,str) or not unit.strip():raise ValueError("Invalid unit")
            issued=source_timestamp(r["Timestamp"],UK)
            if source_timestamp(r["Datetime"],UTC)!=target:
                counts["wrong_target"]+=1;continue
            if issued>received:
                counts["issued_after_receipt"]+=1;continue
            if issued>=target:raise ValueError("Invalid lead")
            groups[unit].append((issued,r))
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError):counts["invalid_record"]+=1
    out={}
    for unit,rows in sorted(groups.items()):
        latest=max(t for t,r in rows)
        selected=[r for t,r in rows if t==latest]
        # Even identical duplicates are rejected to match historical protocol.
        if len(selected)!=1:counts["duplicate_latest"]+=1;continue
        r=selected[0]
        try:
            f,c=float(r["Wind_Forecast"]),float(r["Capacity"])
            if not math.isfinite(f) or not math.isfinite(c) or f<0 or c<=0:raise ValueError("Invalid numeric")
        except (ValueError,TypeError,KeyError,OverflowError):counts["invalid_latest_numeric"]+=1;continue
        out[unit]={"unit":unit,"target_start":target.isoformat(),"issued_at":latest.isoformat(),
                   "received_at":received.isoformat(),"forecast_mw":f,"capacity_mw":c,
                   "forecast_source_sha256":digest(r)}
    return out,{"source_rows":len(records),"eligible_units":len(out),**dict(counts)}

def retrieve(date,period):
    response=get_json(NESO,{"resource_id":RESOURCE,"filters":json.dumps({"Date":date,"Settlement_Period":period}),"limit":1000})
    received=dt.datetime.now(UTC).isoformat()
    return select_forecasts(response,date,period,received)

def probe_schedule(now):
    local=utc(now).astimezone(UK)
    days=[]
    for offset in (1,2,3):
        d=(local.date()+dt.timedelta(days=offset)).isoformat()
        try:
            target=start_time(d,13).isoformat()
            case_key("probe",target,.5)
        except ValueError:continue
        if utc(now)<decision_cutoff(target):days.append(d)
        if len(days)==2:break
    return [(d,p) for d in days for p in (13,37)]

def main():
    now=dt.datetime.now(UTC).isoformat()
    samples=[]
    for d,p in probe_schedule(now):
        try:
            rows,diag=retrieve(d,p)
            samples.append({"date":d,"period":p,**diag})
        except Exception as exc:samples.append({"date":d,"period":p,"error":str(exc)})
    report={"status":"current_feed_feasibility_only","probe_started_at":now,"samples":samples,
            "limitations":["One execution before D-1 noon, possibly earlier than forecast publication; zero rows does not prove feed unavailable at deadline.",
             "Only counts and errors emitted. No actual pilot, data rights clearance or forecast accuracy claim.",
             "Forecast record digest is canonical JSON, not original response bytes or independent timestamp."]}
    Path("uk-current-feed-probe.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_CURRENT_FEED_PROBE="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
