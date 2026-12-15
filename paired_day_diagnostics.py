"""Paired day-level robustness diagnostics for sparse retrospective pilots.

These are descriptive sensitivity summaries, not confidence intervals.
The six planned Q4 dates cannot establish operational significance.
"""
import numpy as np

def paired_day_diagnostics(days, baseline_loss, candidate_loss):
    dates=np.asarray(days)
    a=np.asarray(baseline_loss,dtype=float)
    b=np.asarray(candidate_loss,dtype=float)
    if dates.ndim!=1 or a.ndim!=1 or b.ndim!=1 or not len(a) or len(dates)!=len(a) or a.shape!=b.shape:
        raise ValueError("Expected nonempty aligned vectors")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(a<0) or np.any(b<0):
        raise ValueError("Losses must be finite and nonnegative")
    records=[]
    for day in sorted(set(dates)):
        mask=dates==day
        base=float(a[mask].mean()); cand=float(b[mask].mean())
        records.append({"date":str(day),"rows":int(mask.sum()),"baseline_loss":base,"candidate_loss":cand,"gain":base-cand})
    gains=np.array([r["gain"] for r in records])
    loo=[float(np.delete(gains,i).mean()) for i in range(len(gains))] if len(gains)>1 else []
    return {"dates":len(records),"days_improved":int(np.sum(gains>0)),
            "days_tied":int(np.sum(gains==0)),"equal_day_mean_gain":float(gains.mean()),
            "row_weighted_mean_gain":float((a-b).mean()),
            "leave_one_day_out_gain_range":[min(loo),max(loo)] if loo else None,
            "daily":records,"interpretation":"Descriptive only; shared weather, small sample and serial dependence preclude significance claims."}
