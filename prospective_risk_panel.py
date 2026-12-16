"""Paired prospective risk validation with predeclared cases and models.

Local experimental protocol. Digests establish content identity, not trusted
timestamps. Missing predictions/outcomes block a complete-panel comparison.
"""
import datetime as dt
import math
from zoneinfo import ZoneInfo
from observation_vintage import utc
from prospective_risk_ledger import digest,sha,finite,freeze_prediction,attach_observation

METHODS=("sdk","empirical_direct","linear_direct")
LEVELS=(.25,.375,.5,.625,.75)
UK=ZoneInfo("Europe/London")

def case_key(unit,target_start,level):
    if not isinstance(unit,str) or not unit.strip() or level not in LEVELS:
        raise ValueError("Invalid case identity")
    target=utc(target_start)
    local=target.astimezone(UK)
    if (local.hour,local.minute) not in ((6,0),(18,0)) or local.second or local.microsecond:
        raise ValueError("Only UK settlement periods 13 and 37 supported on normal days")
    # DST transition days have shifted settlement period numbering.
    midnight=dt.datetime.combine(local.date(),dt.time(),UK)
    next_midnight=dt.datetime.combine(local.date()+dt.timedelta(days=1),dt.time(),UK)
    if (next_midnight.astimezone(dt.timezone.utc)-midnight.astimezone(dt.timezone.utc)).total_seconds()!=86400:
        raise ValueError("DST transition dates excluded")
    return (unit,target.isoformat(),float(level))

def decision_cutoff(target_start):
    day=utc(target_start).astimezone(UK).date()-dt.timedelta(days=1)
    return dt.datetime.combine(day,dt.time(12),UK).astimezone(dt.timezone.utc)

def seal(payload,field):
    return {**payload,field:digest(payload)}

def check(record,field):
    payload=dict(record);claimed=payload.pop(field,None)
    if claimed!=digest(payload):raise ValueError("Digest mismatch")
    return payload

def register_plan(*,registered_at,model_frozen_at,model_hashes,cases,observation_deadline):
    registered,frozen,deadline=map(utc,(registered_at,model_frozen_at,observation_deadline))
    if frozen>registered or set(model_hashes)!=set(METHODS):
        raise ValueError("Freeze all three models before registration")
    hashes={k:sha(v) for k,v in model_hashes.items()}
    keys=[case_key(*c) for c in cases]
    if not keys or len(set(keys))!=len(keys):
        raise ValueError("Require unique planned cases")
    if any(registered>=decision_cutoff(t) or deadline<utc(t)+dt.timedelta(minutes=30) for _,t,_ in keys):
        raise ValueError("Registration must precede decisions; deadline follows delivery")
    return seal({"schema":"aether-paired-plan-v1","registered_at":registered.isoformat(),
         "model_frozen_at":frozen.isoformat(),"model_hashes":hashes,
         "cases":[list(k) for k in sorted(keys)],"observation_deadline":deadline.isoformat(),
         "primary_metric":"normalized_expected_deficit_mse",
         "secondary_metric":"brier","weighting":"equal_date"},"plan_sha256")

def verify_plan(plan):
    p=check(plan,"plan_sha256")
    canonical=register_plan(**{k:p[k] for k in ("registered_at","model_frozen_at","model_hashes","cases","observation_deadline")})
    if canonical!=plan:raise ValueError("Invalid plan")

def freeze_case(plan,*,unit,target_start,level,issued_at,captured_at,forecast_mw,capacity_mw,forecast_source_sha256,outputs):
    verify_plan(plan)
    key=case_key(unit,target_start,level)
    if list(key) not in plan["cases"] or set(outputs)!=set(METHODS):
        raise ValueError("Require registered case and all three methods")
    if not utc(plan["registered_at"])<=utc(captured_at)<=decision_cutoff(key[1]):
        raise ValueError("Capture outside predeclared decision window")
    predictions={}
    for name in METHODS:
        result=outputs[name]
        if set(result)!={"probability_shortfall","expected_shortfall_mwh"}:raise ValueError("Unexpected output fields")
        predictions[name]=freeze_prediction(unit=unit,target_start=key[1],issued_at=issued_at,
          captured_at=captured_at,model_frozen_at=plan["model_frozen_at"],model_sha256=plan["model_hashes"][name],
          forecast_mw=forecast_mw,capacity_mw=capacity_mw,commitment_mw=finite(capacity_mw)*key[2],**result)
    return seal({"schema":"aether-paired-case-v1","plan_sha256":plan["plan_sha256"],"case":list(key),
                 "forecast_source_sha256":sha(forecast_source_sha256),"predictions":predictions},"case_sha256")

def score_case(plan,bundle,observation):
    verify_plan(plan)
    b=check(bundle,"case_sha256")
    if b["plan_sha256"]!=plan["plan_sha256"]:raise ValueError("Wrong plan")
    unit,target,level=b["case"]
    preds=b["predictions"]
    p=preds["sdk"]
    canonical=freeze_case(plan,unit=unit,target_start=target,level=level,issued_at=p["issued_at"],
        captured_at=p["captured_at"],forecast_mw=p["forecast_mw"],capacity_mw=p["capacity_mw"],
        forecast_source_sha256=b["forecast_source_sha256"],outputs={name:{k:preds[name][k] for k in ("probability_shortfall","expected_shortfall_mwh")} for name in METHODS})
    if canonical!=bundle:raise ValueError("Invalid paired prediction bundle")
    if utc(observation["received_at"])>utc(plan["observation_deadline"]):raise ValueError("Outcome after registered deadline")
    scores={}
    for name in METHODS:
        o=attach_observation(preds[name],**observation)
        scores[name]={"normalized_expected_deficit_mse":o["expected_deficit_squared_error_mwh2"]/(p["capacity_mw"]*.5)**2,
                      "brier":o["brier"]}
    return scores

def evaluate_panel(plan,bundles,observations):
    verify_plan(plan)
    expected={tuple(c) for c in plan["cases"]}
    by_case={};inputs_by_target={}
    for b in bundles:
        check(b,"case_sha256")
        key=tuple(b["case"])
        if key not in expected or key in by_case or b["plan_sha256"]!=plan["plan_sha256"]:
            raise ValueError("Unexpected or duplicate prediction case")
        p=b["predictions"]["sdk"]
        identity=(b["forecast_source_sha256"],p["issued_at"],p["captured_at"],p["forecast_mw"],p["capacity_mw"])
        if key[:2] in inputs_by_target and inputs_by_target[key[:2]]!=identity:
            raise ValueError("All commitment levels require the same captured forecast")
        inputs_by_target[key[:2]]=identity
        by_case[key]=b
    by_target={}
    planned_targets={(u,t) for u,t,q in expected}
    for o in observations:
        start=utc(o["target_end"])-dt.timedelta(minutes=30)
        key=(o["unit"],start.isoformat())
        if key not in planned_targets or key in by_target:raise ValueError("Unexpected or duplicate observation")
        by_target[key]=o
    scored={}
    for key,b in by_case.items():
        if key[:2] in by_target:scored[key]=score_case(plan,b,by_target[key[:2]])
    missing_pred=expected-set(by_case)
    missing_obs={k for k in expected if k[:2] not in by_target}
    result={"status":"complete" if len(scored)==len(expected) else "incomplete",
            "planned_cases":len(expected),"scored_cases":len(scored),
            "missing_prediction_cases":len(missing_pred),"missing_observation_cases":len(missing_obs),
            "scores":None,"production_authorized":False}
    if result["status"]!="complete":return result
    # Equal weight per delivery date; separate levels prevent hidden mix changes.
    out={}
    for level in sorted({k[2] for k in expected}):
        daily={}
        for (u,t,q),s in scored.items():
            if q==level:daily.setdefault(utc(t).astimezone(UK).date().isoformat(),[]).append(s)
        out[str(level)]={"dates":len(daily),"methods":{}}
        for name in METHODS:
            out[str(level)]["methods"][name]={m:math.fsum(math.fsum(row[name][m] for row in values)/len(values) for values in daily.values())/len(daily) for m in ("normalized_expected_deficit_mse","brier")}
    result["scores"]=out
    return result
