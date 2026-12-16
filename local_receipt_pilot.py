"""Local-only, single-writer runner for the experimental receipt pilot.

No secrets, model bytes, unit IDs or per-unit predictions printed. Run from
a trusted checkout with an external private directory and backed-up key.
"""
import argparse,datetime as dt,hashlib,hmac,json,os,tempfile
from pathlib import Path
import pandas as pd
from private_risk_artifact import signature,read_bounded
from private_lead_artifact import train_and_freeze,restore
from prospective_risk_ledger import digest
from prospective_risk_panel import decision_cutoff,case_key
from receipt_pilot_panel import (register,verify_plan,freeze_bundle,capture_outcomes,evaluate,
                                PERIODS,LEVELS,METHODS,RUN,PRODUCT,DEADLINE_DAYS,WINDOW_HOURS,FIRST_OUTCOME_DAY)
from uk_source_audit import UTC,UK,start_time
from uk_receipt_only_capture import retrieve,verify_capture
from uk_prospective_observation import request_observations

COHORT_SIZE=20
DAYS=30
MAX_RECORD_BYTES=8*1024*1024

def now():
    return dt.datetime.now(UTC)

def key_from_env():
    key=bytes.fromhex(os.environ.get("AETHER_PILOT_KEY",""))
    if len(key)!=32:raise ValueError("Set AETHER_PILOT_KEY to a securely stored 32-byte hex key")
    return key

def root_path(value):
    root=Path(value).expanduser().resolve()
    repo=Path(__file__).resolve().parent
    if root==repo or repo in root.parents:raise ValueError("Private pilot directory must be outside checkout")
    return root

def put(path,payload,key):
    # Atomic exclusive publication; interrupted writes cannot replace old evidence.
    encoded=json.dumps({"payload":payload,"hmac_sha256":signature(payload,key)},
                       sort_keys=True,allow_nan=False).encode()
    if len(encoded)>MAX_RECORD_BYTES:raise ValueError("Record exceeds size limit")
    fd,temp=tempfile.mkstemp(dir=path.parent,prefix=".pending-")
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(encoded);f.flush();os.fsync(f.fileno())
        os.link(temp,path)
    finally:
        os.unlink(temp)

def get(path,key):
    e=json.loads(read_bounded(path,MAX_RECORD_BYTES))
    if not hmac.compare_digest(signature(e["payload"],key),e["hmac_sha256"]):
        raise ValueError("Private evidence authentication failed")
    return e["payload"]

def select_units(train,cal,n=COHORT_SIZE):
    # Fixed historical-only cohort, no current forecast or outcome selection.
    all_dates=set(train.date)|set(cal.date)
    rows=pd.concat([train,cal],ignore_index=True)
    counts=rows.groupby("unit").date.nunique()
    eligible=counts[counts==len(all_dates)].index
    rank=rows[rows.unit.isin(eligible)].groupby("unit").capacity.median()
    units=sorted(rank.index,key=lambda u:(-float(rank[u]),str(u)))[:n]
    if len(units)!=n:raise ValueError("Insufficient complete historical units")
    return sorted(str(u) for u in units)

def planned_dates(start,count=DAYS):
    d=dt.date.fromisoformat(start);out=[]
    while len(out)<count:
        try:case_key("probe",start_time(d.isoformat(),13).isoformat(),.5)
        except ValueError:pass
        else:out.append(d.isoformat())
        d+=dt.timedelta(days=1)
    return out

def init(root,key,start):
    from uk_expanded_portfolio import schedule,split
    from uk_retrospective_pilot import acquire_pilot
    dates=planned_dates(start)
    if now()>=decision_cutoff(start_time(dates[0],13).isoformat())-dt.timedelta(hours=WINDOW_HOURS):
        raise ValueError("Start must leave time to register before capture window")
    root.mkdir(mode=0o700,parents=False,exist_ok=False)
    for name in ("predictions","outcomes"): (root/name).mkdir(mode=0o700)
    slots=schedule();df,audit=acquire_pilot(slots)
    if len(audit)!=len(slots) or any(x.get("joined",0)==0 or x["joined"]/max(x.get("forecast_keys",0),1)<.95 for x in audit):
        raise ValueError("Incomplete historical sample")
    ref=json.loads((Path(__file__).resolve().parent/"data/uk_expanded_sdk_case.json").read_text())
    if hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()!=ref["input_sha256"]:
        raise ValueError("Historical source differs from archived sample")
    a,b,_=split(df)
    a,b=[f[(f.forecast>=0)&(f.issue_lead_h>0)].copy() for f in (a,b)]
    units=select_units(a,b)
    m=train_and_freeze(root/"model",a,b,key=key)
    p=register(registered_at=now().isoformat(),manifest=m,units=units,dates=dates)
    put(root/"plan.json",p,key)
    return {"status":"registered","units":len(units),"dates":len(dates),"unit_slots":len(units)*len(dates)*2,
            "plan_sha256":p["plan_sha256"],"first_date":dates[0],"last_date":dates[-1]}

def load_plan(root,key):
    p=get(root/"plan.json",key);verify_plan(p);return p

def slot_path(root,kind,date,period):
    return root/kind/f"{date}-{period}.json"

def predict_slot(root,key,plan,model,date,period):
    path=slot_path(root,"predictions",date,period)
    if path.exists():return "already_saved"
    if model.manifest["artifact_sha256"]!=plan["artifact_sha256"] or model.manifest["frozen_at"]!=plan["model_frozen_at"]:
        raise ValueError("Model does not match registered plan")
    cutoff=decision_cutoff(start_time(date,period).isoformat())
    if not cutoff-dt.timedelta(hours=WINDOW_HOURS)<=now()<cutoff-dt.timedelta(seconds=60):
        return "outside_capture_window"
    captures,_=retrieve(PRODUCT,date,period)
    if not set(plan["units"])<=captures.keys():return "incomplete_source"
    cs=[captures[u] for u in plan["units"]]
    records=[verify_capture(c,product=PRODUCT) for c in cs]
    frame=pd.DataFrame([{"forecast":r["forecast_mw"],"capacity":r["capacity_mw"],"period":r["period"]} for r in records])
    outputs=[{} for _ in records];flags=[]
    curve=model.predict_curve(frame)
    for q in LEVELS:
        result=curve[str(q)]
        flags.append(sum(bool(x) for x in result["outside_training_feature_range"]))
        for i,o in enumerate(outputs):
            o[str(q)]={name:{k:float(v[i]) for k,v in result["methods"][name].items()} for name in METHODS}
    finished=now()
    if finished>=cutoff-dt.timedelta(seconds=30):return "insufficient_write_margin"
    bundles=[freeze_bundle(plan,c,o,completed_at=finished.isoformat()) for c,o in zip(cs,outputs)]
    put(path,{"bundles":bundles,"outside_range_counts":flags},key)
    return "saved"

def observe_slot(root,key,plan,date,period):
    path=slot_path(root,"outcomes",date,period)
    if path.exists():return "already_saved"
    end=start_time(date,period)+dt.timedelta(minutes=30)
    if not end+dt.timedelta(days=FIRST_OUTCOME_DAY)<=now()<=end+dt.timedelta(days=DEADLINE_DAYS):
        return "outside_observation_window"
    rows,received=request_observations(date,period,RUN)
    outcomes,_=capture_outcomes(plan,rows,date=date,period=period,received_at=received)
    if len(outcomes)!=len(plan["units"]):return "incomplete_source"
    put(path,{"outcomes":outcomes},key)
    return "saved"

def tick(root,key,*,mode):
    plan=load_plan(root,key);counts={}
    model=None
    for date in plan["dates"]:
        for period in PERIODS:
            if mode=="capture":
                cutoff=decision_cutoff(start_time(date,period).isoformat())
                if not cutoff-dt.timedelta(hours=WINDOW_HOURS)<=now()<cutoff:continue
                if model is None:model=restore(root/"model",key=key,expected_artifact_sha256=plan["artifact_sha256"])
                result=predict_slot(root,key,plan,model,date,period)
            else:
                end=start_time(date,period)+dt.timedelta(minutes=30)
                if not end+dt.timedelta(days=FIRST_OUTCOME_DAY)<=now()<=end+dt.timedelta(days=DEADLINE_DAYS):continue
                result=observe_slot(root,key,plan,date,period)
            counts[result]=counts.get(result,0)+1
    return {"status":"tick","mode":mode,"slots":counts}

def report(root,key):
    p=load_plan(root,key);b=[];o=[]
    for date in p["dates"]:
        for period in PERIODS:
            pred=slot_path(root,"predictions",date,period)
            obs=slot_path(root,"outcomes",date,period)
            if pred.exists():b.extend(get(pred,key)["bundles"])
            if obs.exists():o.extend(get(obs,key)["outcomes"])
    return evaluate(p,b,o)

def health(root,key,*,at=None):
    """Read-only aggregate collection status; never compute interim scores."""
    plan=load_plan(root,key)
    at=now() if at is None else at
    if at.tzinfo is None:raise ValueError("Require aware clock")
    counts={kind:{state:0 for state in ("saved","pending","open","closing","missed","invalid")}
            for kind in ("predictions","outcomes")}
    for date in plan["dates"]:
        for period in PERIODS:
            target=start_time(date,period)
            cutoff=decision_cutoff(target.isoformat())
            end=target+dt.timedelta(minutes=30)
            for kind,first,last,margin in (
                ("predictions",cutoff-dt.timedelta(hours=WINDOW_HOURS),cutoff,dt.timedelta(seconds=60)),
                ("outcomes",end+dt.timedelta(days=FIRST_OUTCOME_DAY),end+dt.timedelta(days=DEADLINE_DAYS),dt.timedelta(days=1))):
                path=slot_path(root,kind,date,period)
                if path.exists():
                    try:
                        payload=get(path,key)
                        if kind=="predictions":
                            records=payload["bundles"]
                            ids=[r["capture"]["unit"] for r in records]
                            if any(r["plan_sha256"]!=plan["plan_sha256"] or
                                (r["capture"]["date"],r["capture"]["period"])!=(date,period) for r in records):
                                raise ValueError("Wrong slot")
                        else:
                            records=payload["outcomes"]
                            ids=[r["observation"]["unit"] for r in records]
                            if any(r["plan_sha256"]!=plan["plan_sha256"] or
                                (r["date"],r["period"])!=(date,period) for r in records):
                                raise ValueError("Wrong slot")
                        if len(ids)!=len(plan["units"]) or set(ids)!=set(plan["units"]):
                            raise ValueError("Incomplete cohort")
                        state="saved"
                    except (OSError,ValueError,KeyError,TypeError,AttributeError):
                        state="invalid"
                elif at>=last:state="missed"
                elif at<first:state="pending"
                elif at>=last-margin:state="closing"
                else:state="open"
                counts[kind][state]+=1
    blocked=any(c["missed"] or c["invalid"] for c in counts.values())
    complete=all(c["saved"]==len(plan["dates"])*len(PERIODS) for c in counts.values())
    return {"status":"blocked" if blocked else "records_present" if complete else "collecting",
        "checked_at":at.isoformat(),"slots":counts,"planned_slots_per_kind":len(plan["dates"])*len(PERIODS),
        "scores_computed":False,"production_authorized":False,
        "limitations":"Checks HMAC and slot/cohort identity; full semantic scoring validation remains in report."}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("init","capture","observe","report","health"))
    parser.add_argument("--root",required=True)
    parser.add_argument("--start")
    parser.add_argument("--confirm-private-rights",action="store_true",help="Operator confirms private storage and applicable source terms reviewed")
    a=parser.parse_args()
    root=root_path(a.root);key=key_from_env()
    if a.command=="init":
        if not a.start or not a.confirm_private_rights:parser.error("init requires --start and --confirm-private-rights")
        result=init(root,key,a.start)
    else:
        # Single operator/tick at once. Stale lock requires manual inspection.
        lock=root/".runner-lock";lock.mkdir(mode=0o700,exist_ok=False)
        try:result=report(root,key) if a.command=="report" else health(root,key) if a.command=="health" else tick(root,key,mode=a.command)
        finally:lock.rmdir()
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=="__main__":main()
