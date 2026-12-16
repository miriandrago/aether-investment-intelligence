"""Strict observation-vintage gate for future operational backtests.

Latest revised records may be retrospective labels but are never assumed
available historically. No inference of publication times from run types.
"""
from datetime import datetime, timezone
import math

def utc(value):
    if not isinstance(value,str):
        raise ValueError("Explicit offset-aware timestamp required")
    dt=datetime.fromisoformat(value.replace("Z","+00:00"))
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Explicit timezone required")
    return dt.astimezone(timezone.utc)

def available_observations(rows, cutoff):
    """Latest eligible unique observation per unit and half-hour end.

    Records without a publication time are excluded, not backfilled.
    Conflicting simultaneous eligible revisions fail closed. Input may contain
    mixed settlement run types, but an older revision cannot overwrite a
    later one. Retain signed metered MWh without clipping.
    """
    decision=utc(cutoff)
    chosen={};seen={}
    diagnostics={"missing_publish_time":0,"after_cutoff":0,"invalid":0,"eligible_rows":0}
    for row in rows:
        if not row.get("publishTime"):
            diagnostics["missing_publish_time"]+=1
            continue
        try:
            published=utc(row["publishTime"])
            end=utc(row["halfHourEndTime"])
            unit=row["nationalGridBmUnitId"]
            quantity=float(row["quantity"])
            if not isinstance(unit,str) or not unit.strip() or not math.isfinite(quantity) or published<end:
                raise ValueError("Invalid observation")
        except (TypeError,ValueError,KeyError,OverflowError):
            diagnostics["invalid"]+=1
            continue
        if published>decision or end>decision:
            diagnostics["after_cutoff"]+=1
            continue
        diagnostics["eligible_rows"]+=1
        key=(unit,end)
        revision=(unit,end,published)
        if revision in seen and seen[revision]!=quantity:
            raise ValueError("Conflicting simultaneous observation revisions")
        seen[revision]=quantity
        if key not in chosen or published>chosen[key][0]:
            chosen[key]=(published,quantity)
    diagnostics["unique_observations"]=len(chosen)
    return chosen,diagnostics
