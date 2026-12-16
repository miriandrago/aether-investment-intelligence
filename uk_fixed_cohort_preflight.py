"""Preflight for the exact historical-only pilot cohort, without registration.

No unit identifiers, raw data or individual predictions leave the process.
Tests present forecast availability and recent SF compatibility, not future
availability or accuracy. Does not change cohort on observed missingness.
"""
import datetime as dt,hashlib,json
from pathlib import Path
from uk_source_audit import UK,UTC,start_time
from uk_expanded_portfolio import schedule,split
from uk_retrospective_pilot import acquire_pilot
from local_receipt_pilot import select_units,COHORT_SIZE
from uk_prospective_forecast import probe_schedule
from uk_receipt_only_capture import retrieve
from uk_prospective_observation import request_observations,select_observations
from prospective_risk_panel import case_key
from receipt_pilot_panel import PRODUCT,RUN,FIRST_OUTCOME_DAY,DEADLINE_DAYS

AGES=(35,40,45,50,55,59)

def overlap(units,records,*,publication_required=False):
    fixed=set(units)
    if not fixed:raise ValueError("Empty cohort")
    matched=fixed&records.keys()
    if publication_required:
        matched={u for u in matched if records[u].get("source_publish_time")}
    return {"planned_units":len(fixed),"eligible_units":len(matched),
            "missing_units":len(fixed-matched),"complete":matched==fixed}

def observation_schedule(day):
    out=[]
    for age in AGES:
        date=(day-dt.timedelta(days=age)).isoformat()
        for period in (13,37):
            try:case_key("probe",start_time(date,period).isoformat(),.5)
            except ValueError:continue
            out.append((date,period,age))
    return out

def main():
    report={"status":"fixed_cohort_preflight_only","forecast_samples":[],"settlement_samples":[],
        "limitations":["Cohort selected only from original historical training/calibration rows, never altered after current checks.",
         "Current forecasts sampled before cutoff, not necessarily within registered 10–12 UK capture window.",
         "Recent SF observations retrieved now, not historical point-in-time proof; limited sampled dates.",
         "No real pilot registration, individual IDs, predictions, rights clearance or production guarantee."]}
    try:
        slots=schedule();df,audit=acquire_pilot(slots)
        if len(audit)!=len(slots) or any(x.get("joined",0)==0 or x["joined"]/max(x.get("forecast_keys",0),1)<.95 for x in audit):
            raise ValueError("Incomplete archived historical sample")
        h=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        ref=json.loads(Path("data/uk_expanded_sdk_case.json").read_text())
        if h!=ref["input_sha256"]:raise ValueError("Historical input changed")
        report["input_sha256"]=h
        a,b,_=split(df);a,b=[f[(f.forecast>=0)&(f.issue_lead_h>0)].copy() for f in (a,b)]
        units=select_units(a,b)
        if len(units)!=COHORT_SIZE:raise ValueError("Unexpected cohort size")
        report["cohort_size"]=len(units)
        now=dt.datetime.now(UTC);report["probe_started_at"]=now.isoformat()
        for date,period in probe_schedule(now.isoformat()):
            item={"date":date,"period":period}
            try:
                records,diag=retrieve(PRODUCT,date,period)
                item.update(overlap(units,records));item["source_eligible_units"]=diag["eligible_units"]
            except Exception as exc:item["error"]=type(exc).__name__
            report["forecast_samples"].append(item)
        for date,period,age in observation_schedule(now.astimezone(UK).date()):
            item={"date":date,"period":period,"age_days":age}
            try:
                rows,received=request_observations(date,period,RUN)
                records,diag=select_observations(rows,date=date,period=period,run=RUN,units=units,
                                                 received_at=received,allow_naive_utc=True)
                item.update(overlap(units,records,publication_required=True));item["source_rows"]=diag["source_rows"]
                end=start_time(date,period)+dt.timedelta(minutes=30)
                receipt=dt.datetime.fromisoformat(received)
                item["inside_outcome_window"]=end+dt.timedelta(days=FIRST_OUTCOME_DAY)<=receipt<=end+dt.timedelta(days=DEADLINE_DAYS)
            except Exception as exc:item["error"]=type(exc).__name__
            report["settlement_samples"].append(item)
        report["forecast_complete_slots"]=sum(x.get("complete",False) for x in report["forecast_samples"])
        report["settlement_complete_in_window_slots"]=sum(x.get("complete",False) and x.get("inside_outcome_window",False) for x in report["settlement_samples"])
    except Exception as exc:report["error"]=type(exc).__name__
    Path("uk-fixed-cohort-preflight.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_FIXED_COHORT_PREFLIGHT="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if "error" in report or any("error" in x for k in ("forecast_samples","settlement_samples") for x in report[k]):
        raise SystemExit("Preflight request failure")
if __name__=="__main__":main()
