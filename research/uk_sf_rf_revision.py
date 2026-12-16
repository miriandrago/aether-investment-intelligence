"""Paired SF/RF settlement-vintage compatibility on fixed historical dates.

Compare same unit/slot with both revisions, independent of publication
availability. Missing revisions are reported, never replaced by another run.
No raw records or identifiers emitted.
"""
import collections,json,math
from pathlib import Path
import numpy as np
from uk_source_audit import get_json,NESO,ELEXON,RESOURCE,start_time
from uk_expanded_portfolio import schedule
from uk_retrospective_pilot import join
from uk_prospective_observation import settlement_end

LEVELS=(.25,.375,.5,.625,.75)

def audit_schedule():
    slots=schedule()
    return [slot for month in range(1,11)
            for slot in (lambda a:(a[0],a[-1]))([x for x in slots if int(x[0][5:7])==month])]

def quantities(rows,date,period,run,units):
    end=start_time(date,period)
    import datetime as dt
    end+=dt.timedelta(minutes=30)
    grouped=collections.defaultdict(list)
    for r in rows:
        u=r.get("nationalGridBmUnitId")
        if u not in units or r.get("settlementRunType")!=run:continue
        grouped[u].append(r)
    out={}
    for u,rr in grouped.items():
        if len(rr)!=1:continue
        r=rr[0]
        try:
            if r.get("settlementDate")!=date or type(r.get("settlementPeriod")) is not int or r["settlementPeriod"]!=period:continue
            if settlement_end(r,date,period,True)[0]!=end:continue
            if isinstance(r["quantity"],bool):continue
            y=float(r["quantity"])
            if math.isfinite(y):out[u]=y
        except (KeyError,ValueError,TypeError,AttributeError,OverflowError):continue
    return out

def paired_rows(forecast,rf,sf,date,period):
    joined,_=join(forecast,rf,date,period)
    units={r["unit"] for r in joined if r["forecast"]>=0 and r["issue_lead_h"]>0}
    r=quantities(rf,date,period,"RF",units)
    s=quantities(sf,date,period,"SF",units)
    capacities={x["unit"]:x["capacity"]*.5 for x in joined}
    pairs=[(capacities[u],r[u],s[u]) for u in sorted(r.keys()&s.keys())]
    return pairs,{"forecast_rf_units":len(units),"validated_rf_units":len(r),"validated_sf_units":len(s),"paired_units":len(pairs)}

def metrics(pairs):
    if not pairs:return None
    c,r,s=np.asarray(pairs,float).T
    if not np.isfinite([c,r,s]).all() or np.any(c<=0):raise ValueError("Invalid pair")
    a=np.abs(s-r)
    out={"pairs":len(c),"mean_absolute_revision_mwh":float(a.mean()),
         "median_absolute_revision_mwh":float(np.median(a)),"p95_absolute_revision_mwh":float(np.quantile(a,.95)),
         "mean_signed_revision_mwh":float(np.mean(s-r)),"exact_match_fraction":float(np.mean(a==0)),
         "mean_absolute_capacity_normalized_revision":float(np.mean(a/c)),"levels":{}}
    for q in LEVELS:
        rd=np.maximum(q*c-r,0);sd=np.maximum(q*c-s,0)
        out["levels"][str(q)]={"event_disagreement_fraction":float(np.mean((rd>0)!=(sd>0))),
            "mean_absolute_normalized_deficit_revision":float(np.mean(np.abs(rd-sd)/c))}
    return out

def main():
    samples=[];all_pairs=[]
    for date,period in audit_schedule():
        item={"date":date,"period":period}
        try:
            f=get_json(NESO,{"resource_id":RESOURCE,"filters":json.dumps({"Date":date,"Settlement_Period":period}),"limit":1000})
            if not f.get("success") or f["result"]["total"]!=len(f["result"]["records"]):raise ValueError("Incomplete forecast response")
            rows={}
            for run in ("SF","RF"):
                rows[run]=get_json(ELEXON,{"settlementDate":date,"settlementPeriod":period,"settlementRunType":run,"format":"json"})["data"]
                item[run+"_source_rows"]=len(rows[run])
            pairs,diag=paired_rows(f["result"]["records"],rows["RF"],rows["SF"],date,period)
            all_pairs.extend(pairs)
            item.update(diag);item["revision_metrics"]=metrics(pairs)
        except Exception as exc:item["error"]=str(exc)
        samples.append(item)
        print("UK_REVISION_SLOT="+json.dumps(item,separators=(",",":"),allow_nan=False),flush=True)
    good=[s for s in samples if "error" not in s]
    report={"status":"retrospective_settlement_revision_feasibility","planned_slots":len(samples),"successful_slots":len(good),
        "paired_slots":sum(x["paired_units"]>0 for x in good),"forecast_rf_units_total":sum(x["forecast_rf_units"] for x in good),
        "paired_units_total":len(all_pairs),"pooled_pair_metrics":metrics(all_pairs),"samples":samples,
        "limitations":["Fixed first/last slot of each month Jan-Oct 2025; already inspected dates; no independent performance evidence.",
        "Missing archived SF/RF runs do not prove historical nonavailability; conditional overlap may be selected.",
        "No historical publication-time claim; measures numerical revisions only, not model accuracy.",
        "Pooled unit-slot diagnostics are descriptive, not independent statistical samples. No metering equivalence or commercial clearance."]}
    Path("uk-sf-rf-revision.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_SF_RF_REVISION="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if len(good)!=len(samples):raise SystemExit("Incomplete revision requests")
if __name__=="__main__":main()
