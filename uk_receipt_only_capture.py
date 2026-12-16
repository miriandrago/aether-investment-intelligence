"""Experimental receipt-only capture for current NESO forecast products.

No issue time is manufactured. A receipt proves only local observed
availability, not provider issue time or equivalence to training forecasts.
"""
import collections,datetime as dt,math,json
from pathlib import Path
from uk_source_audit import UTC,start_time
from uk_live_resource_probe import LIVE,request
from uk_prospective_forecast import source_timestamp,probe_schedule
from prospective_risk_panel import case_key,decision_cutoff
from prospective_risk_ledger import digest,sha,finite
from observation_vintage import utc

def select_capture(response,*,product,date,period,received_at):
    if product not in LIVE or period not in (13,37):raise ValueError("Unsupported product or period")
    target=start_time(date,period)
    case_key("probe",target.isoformat(),.5)
    received=utc(received_at)
    if received>decision_cutoff(target.isoformat()):raise ValueError("Response received after cutoff")
    if not response.get("success"):raise ValueError("Source unsuccessful")
    result=response["result"];rows=result["records"]
    if not isinstance(rows,list) or result.get("total")!=len(rows):raise ValueError("Incomplete source response")
    groups=collections.defaultdict(list);counts=collections.Counter()
    for r in rows:
        u=r.get("Generator_Name")
        if not isinstance(u,str) or not u.strip():counts["invalid_unit"]+=1;continue
        groups[u].append(r)
    out={}
    response_hash=digest(response)
    for unit,rr in sorted(groups.items()):
        if len(rr)!=1:counts["duplicate_units"]+=1;continue
        r=rr[0]
        try:
            if r.get("Date")!=date or type(r.get("Settlement_Period")) is not int or r["Settlement_Period"]!=period:
                raise ValueError("Invalid slot keys")
            if source_timestamp(r["Datetime"],UTC)!=target:raise ValueError("Wrong target")
            if r.get("Timestamp") not in (None,""):raise ValueError("Unexpected issue timestamp; review schema")
            if isinstance(r["Wind_Forecast"],bool) or isinstance(r["Capacity"],bool):raise ValueError("Invalid numeric")
            f,c=float(r["Wind_Forecast"]),float(r["Capacity"])
            if not math.isfinite(f) or not math.isfinite(c) or f<0 or c<=0:raise ValueError("Invalid numeric")
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError):
            counts["invalid_record"]+=1;continue
        payload={"schema":"aether-receipt-only-capture-v1","product":product,"resource_id":LIVE[product],
            "unit":unit,"date":date,"period":period,"target_start":target.isoformat(),
            "received_at":received.isoformat(),"issued_at":None,"forecast_mw":f,"capacity_mw":c,
            "source_sha256":digest(r),"response_sha256":response_hash}
        out[unit]={**payload,"capture_sha256":digest(payload)}
    return out,{"source_rows":len(rows),"distinct_units":len(groups),"eligible_units":len(out),**dict(counts)}

def verify_capture(record,*,product):
    """Verify sealed receipt-only record before experimental inference."""
    if not isinstance(record,dict):raise ValueError("Expected capture record")
    p=dict(record);claimed=p.pop("capture_sha256",None)
    if claimed!=digest(p):raise ValueError("Capture digest mismatch")
    required={"schema","product","resource_id","unit","date","period","target_start",
              "received_at","issued_at","forecast_mw","capacity_mw","source_sha256","response_sha256"}
    if set(p)!=required or p["schema"]!="aether-receipt-only-capture-v1":
        raise ValueError("Unexpected capture schema")
    if product not in LIVE or p["product"]!=product or p["resource_id"]!=LIVE[product]:
        raise ValueError("Wrong forecast product")
    if p["issued_at"] is not None or type(p["period"]) is not int or p["period"] not in (13,37):
        raise ValueError("Invalid issue policy or period")
    target=start_time(p["date"],p["period"]).isoformat()
    case_key(p["unit"],target,.5)
    if p["target_start"]!=target or utc(p["received_at"])>decision_cutoff(target):
        raise ValueError("Invalid target or late receipt")
    if finite(p["forecast_mw"])<0 or finite(p["capacity_mw"])<=0:
        raise ValueError("Invalid numeric values")
    sha(p["source_sha256"]);sha(p["response_sha256"])
    return p

def retrieve(product,date,period):
    response=request(LIVE[product],{"filters":json.dumps({"Date":date,"Settlement_Period":period}),"limit":1000})
    return select_capture(response,product=product,date=date,period=period,received_at=dt.datetime.now(UTC).isoformat())

def main():
    now=dt.datetime.now(UTC).isoformat()
    samples=[]
    for date,period in probe_schedule(now):
        for product in LIVE:
            row={"date":date,"period":period,"product":product}
            try:
                _,diag=retrieve(product,date,period);row.update(diag)
            except Exception as exc:row["error"]=str(exc)
            samples.append(row)
    report={"status":"receipt_only_feasibility","started_at":now,"samples":samples,
       "limitations":["Local receipt timestamps are not independent trusted timestamps.",
          "Digests cover parsed JSON, not original response bytes.",
          "No original records or individual identifiers published; no live pilot, inference or forecast product equivalence.",
          "Issue time remains null; source-specific UTC delivery convention is experimental."]}
    Path("uk-receipt-only-probe.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_RECEIPT_ONLY_PROBE="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
