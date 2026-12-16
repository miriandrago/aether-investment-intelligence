"""Pre-registration and sealed evidence for a receipt-only risk pilot.

Different protocol from the explicit-issue-time panel. Fixed product, cohort,
dates, levels, capture window, settlement vintage and outcome deadline.
No trusted clock, recurring collector or production authorization.
"""
import datetime as dt
import math
from uk_source_audit import UK,UTC,start_time
from uk_live_resource_probe import LIVE
from prospective_risk_panel import LEVELS,METHODS,decision_cutoff,case_key
from prospective_risk_ledger import digest,sha,finite
from observation_vintage import utc
from uk_receipt_only_capture import verify_capture
from uk_prospective_observation import select_observations
from private_risk_artifact import method_hashes
from paired_day_diagnostics import paired_day_diagnostics

PERIODS=(13,37)
RUN="SF"
PRODUCT="fourteen_day"
DEADLINE_DAYS=60
FIRST_OUTCOME_DAY=35
WINDOW_HOURS=2

def seal(payload,field):
    return {**payload,field:digest(payload)}

def check(record,field):
    p=dict(record);claimed=p.pop(field,None)
    if claimed!=digest(p):raise ValueError("Digest mismatch")
    return p

def register(*,registered_at,manifest,units,dates):
    registered=utc(registered_at)
    frozen=utc(manifest["frozen_at"])
    artifact=sha(manifest["artifact_sha256"])
    if manifest["schema"]!="aether-private-lead-independent-v1" or manifest["method_hashes"]!=method_hashes(artifact) or frozen>registered:
        raise ValueError("Require previously frozen lead-independent candidate")
    units=list(units);dates=list(dates)
    if not units or len(units)!=len(set(units)) or any(not isinstance(u,str) or not u.strip() for u in units):
        raise ValueError("Require fixed unique units")
    if not dates or len(dates)!=len(set(dates)):raise ValueError("Require fixed unique dates")
    for date in dates:
        if dt.date.fromisoformat(date).isoformat()!=date:raise ValueError("Noncanonical date")
        for period in PERIODS:
            target=start_time(date,period).isoformat()
            case_key("probe",target,.5)
            if registered>=decision_cutoff(target)-dt.timedelta(hours=WINDOW_HOURS):
                raise ValueError("Registration must precede capture window")
    return seal({"schema":"aether-receipt-pilot-plan-v1","registered_at":registered.isoformat(),
        "model_frozen_at":frozen.isoformat(),"artifact_sha256":artifact,"model_hashes":method_hashes(artifact),
        "product":PRODUCT,"resource_id":LIVE[PRODUCT],"units":sorted(units),"dates":sorted(dates),
        "periods":list(PERIODS),"levels":list(LEVELS),"capture_window_hours":WINDOW_HOURS,
        "observation_run":RUN,"observation_first_day":FIRST_OUTCOME_DAY,"observation_deadline_days":DEADLINE_DAYS,
        "selection_policy":"first_complete_slot_snapshot_no_replacement",
        "primary_metric":"normalized_expected_deficit_mse","secondary_metric":"brier","weighting":"equal_date",
        "acceptance_rule":"positive_equal_date_and_leave_one_date_out_gain_vs_both_references_at_all_levels_primary_only"},
        "plan_sha256")

def verify_plan(plan):
    p=check(plan,"plan_sha256")
    m={"schema":"aether-private-lead-independent-v1","frozen_at":p["model_frozen_at"],
       "artifact_sha256":p["artifact_sha256"],"method_hashes":p["model_hashes"]}
    if register(registered_at=p["registered_at"],manifest=m,units=p["units"],dates=p["dates"])!=plan:
        raise ValueError("Invalid plan")

def verify_slot(plan,date,period):
    if date not in plan["dates"] or period not in PERIODS:raise ValueError("Unplanned slot")

def freeze_bundle(plan,capture,outputs,*,completed_at):
    verify_plan(plan)
    c=verify_capture(capture,product=PRODUCT)
    verify_slot(plan,c["date"],c["period"])
    if c["unit"] not in plan["units"]:raise ValueError("Unplanned unit")
    cutoff=decision_cutoff(c["target_start"])
    receipt=utc(c["received_at"]);finished=utc(completed_at)
    if not cutoff-dt.timedelta(hours=WINDOW_HOURS)<=receipt<=finished<=cutoff:
        raise ValueError("Capture/inference outside registered window")
    if set(outputs)!={str(q) for q in LEVELS}:raise ValueError("Require all five levels")
    canonical={}
    for q in LEVELS:
        p=outputs[str(q)]
        if set(p)!=set(METHODS):raise ValueError("Require all matched methods")
        canonical[str(q)]={}
        for name,o in p.items():
            if set(o)!={"probability_shortfall","expected_shortfall_mwh"}:raise ValueError("Invalid prediction fields")
            prob,short=map(finite,(o["probability_shortfall"],o["expected_shortfall_mwh"]))
            if not 0<=prob<=1 or short<0:raise ValueError("Invalid prediction output")
            canonical[str(q)][name]={"probability_shortfall":prob,"expected_shortfall_mwh":short}
    return seal({"schema":"aether-receipt-pilot-prediction-v1","plan_sha256":plan["plan_sha256"],
        "capture":capture,"completed_at":finished.isoformat(),"outputs":canonical},"bundle_sha256")

def capture_outcomes(plan,rows,*,date,period,received_at):
    verify_plan(plan);verify_slot(plan,date,period)
    end=start_time(date,period)+dt.timedelta(minutes=30)
    received=utc(received_at)
    if not end+dt.timedelta(days=FIRST_OUTCOME_DAY)<=received<=end+dt.timedelta(days=DEADLINE_DAYS):
        raise ValueError("Outcome outside registered window")
    selected,diag=select_observations(rows,date=date,period=period,run=RUN,units=plan["units"],
                                      received_at=received_at,allow_naive_utc=True)
    out=[]
    for o in selected.values():
        # This pilot requires an explicit source publication timestamp.
        if o["source_publish_time"] is None:continue
        out.append(seal({"schema":"aether-receipt-pilot-outcome-v1","plan_sha256":plan["plan_sha256"],
            "run":RUN,"date":date,"period":period,"observation":o},"outcome_sha256"))
    return out,diag

def score(plan,bundle,outcome):
    b=check(bundle,"bundle_sha256")
    if freeze_bundle(plan,b["capture"],b["outputs"],completed_at=b["completed_at"])!=bundle:
        raise ValueError("Invalid prediction bundle")
    o=check(outcome,"outcome_sha256")
    if set(o)!={"schema","plan_sha256","run","date","period","observation"} or o["schema"]!="aether-receipt-pilot-outcome-v1" or o["plan_sha256"]!=plan["plan_sha256"] or o["run"]!=RUN:
        raise ValueError("Wrong outcome policy")
    c=b["capture"];v=o["observation"]
    if (o["date"],o["period"],v["unit"])!=(c["date"],c["period"],c["unit"]):
        raise ValueError("Mismatched observation")
    end=utc(c["target_start"])+dt.timedelta(minutes=30)
    published=utc(v["source_publish_time"]);received=utc(v["received_at"])
    if utc(v["target_end"])!=end or not end<=published<=received<=end+dt.timedelta(days=DEADLINE_DAYS) or received<end+dt.timedelta(days=FIRST_OUTCOME_DAY):
        raise ValueError("Invalid outcome chronology")
    sha(v["source_sha256"])
    actual=finite(v["actual_mwh"]);capacity=finite(c["capacity_mw"])*.5
    result={}
    for q in LEVELS:
        deficit=max(q*capacity-actual,0.)
        result[str(q)]={name:{"brier":(p["probability_shortfall"]-int(deficit>0))**2,
            "normalized_expected_deficit_mse":((p["expected_shortfall_mwh"]-deficit)/capacity)**2}
            for name,p in b["outputs"][str(q)].items()}
    return result

def evaluate(plan,bundles,outcomes):
    verify_plan(plan)
    expected={(u,d,p) for u in plan["units"] for d in plan["dates"] for p in PERIODS}
    pred={};obs={};snapshots={}
    for b in bundles:
        raw=check(b,"bundle_sha256")
        if freeze_bundle(plan,raw["capture"],raw["outputs"],completed_at=raw["completed_at"])!=b:
            raise ValueError("Invalid bundle")
        c=b["capture"];key=(c["unit"],c["date"],c["period"])
        if key not in expected or key in pred:raise ValueError("Unexpected or duplicate prediction")
        slot=key[1:];identity=(c["response_sha256"],c["received_at"])
        if slot in snapshots and snapshots[slot]!=identity:raise ValueError("Mixed source snapshots")
        snapshots[slot]=identity;pred[key]=b
    for o in outcomes:
        raw=check(o,"outcome_sha256");key=(raw["observation"]["unit"],raw["date"],raw["period"])
        if key not in expected or key in obs:raise ValueError("Unexpected or duplicate outcome")
        obs[key]=o
    paired={k:score(plan,pred[k],obs[k]) for k in sorted(pred.keys()&obs.keys())}
    result={"status":"complete" if len(paired)==len(expected) else "incomplete",
        "planned_unit_slots":len(expected),"paired_unit_slots":len(paired),
        "missing_predictions":len(expected-pred.keys()),"missing_outcomes":len(expected-obs.keys()),
        "scores":None,"paired_diagnostics":None,"primary_screen_passed":False,"production_authorized":False}
    if result["status"]!="complete":return result
    result["scores"]={str(q):{name:{metric:math.fsum(
        math.fsum(paired[(u,d,p)][str(q)][name][metric] for u in plan["units"] for p in PERIODS)/(len(plan["units"])*len(PERIODS))
        for d in plan["dates"])/len(plan["dates"]) for metric in ("brier","normalized_expected_deficit_mse")}
        for name in METHODS} for q in LEVELS}
    days=[d for u,d,p in sorted(paired)]
    rows=[paired[k] for k in sorted(paired)]
    diagnostics={}
    for q in LEVELS:
        diagnostics[str(q)]={}
        for base in ("empirical_direct","linear_direct"):
            diagnostics[str(q)][base]={}
            for metric in ("normalized_expected_deficit_mse","brier"):
                diagnostics[str(q)][base][metric]=paired_day_diagnostics(
                    days,[r[str(q)][base][metric] for r in rows],
                    [r[str(q)]["sdk"][metric] for r in rows])
    result["paired_diagnostics"]=diagnostics
    result["primary_screen_passed"]=all(
        d["equal_day_mean_gain"]>0 and d["leave_one_day_out_gain_range"] is not None
        and d["leave_one_day_out_gain_range"][0]>0
        for by_level in diagnostics.values() for by_base in by_level.values()
        for d in [by_base["normalized_expected_deficit_mse"]])
    return result
