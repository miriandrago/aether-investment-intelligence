"""Conservative deterministic squared-error sensitivity to revised labels.

For fixed forecasts a,b and normalized deficit y, the paired squared loss
gain g=E[(b-y)^2-(a-y)^2] changes by -2E[(b-a)e] after label change e.
With equal-date weights, Cauchy-Schwarz bounds the absolute change by
2*RMSE(e)*RMSE(b-a). Daily marginal MSEs provide an upper bound on the
last factor via the triangle inequality. No row-level predictions needed.
"""
import json,math
from pathlib import Path

LEVELS=("0.25","0.375","0.5","0.625","0.75")
BASES=("empirical_direct","linear_direct")

def bound(rows):
    if not rows or len({r["date"] for r in rows})!=len(rows):raise ValueError("Require unique dates")
    a=[float(r["candidate_loss"]) for r in rows];b=[float(r["baseline_loss"]) for r in rows]
    if any(not math.isfinite(x) or x<0 for x in a+b):raise ValueError("Invalid daily MSE")
    n=len(rows)
    gain=math.fsum(y-x for x,y in zip(a,b))/n
    upper=math.sqrt(math.fsum((math.sqrt(x)+math.sqrt(y))**2 for x,y in zip(a,b))/n)
    return {"equal_date_gain":gain,"prediction_difference_rmse_upper":upper,
            "strict_positive_gain_if_revision_rmse_below":max(0.,gain)/(2*upper) if upper>0 else None}

def evaluate(report):
    levels={}
    for q in LEVELS:
        levels[q]={}
        for base in BASES:
            rows=report["evaluation"][q]["paired"][base]["shortfall_mse"]["daily"]
            if len(rows)<2:raise ValueError("Require at least two dates")
            full=bound(rows)
            loo=[{"removed_date":r["date"],**bound(rows[:i]+rows[i+1:])} for i,r in enumerate(rows)]
            k="strict_positive_gain_if_revision_rmse_below"
            worst=min(loo,key=lambda x:x[k] if x[k] is not None else 0.)
            levels[q][base]={"full":full,"worst_leave_one_date_out":worst}
    return {"status":"deterministic_label_sensitivity_bound","input_sha256":report["input_sha256"],
        "levels":levels,
        "limitations":["Sufficient bound only; exceeding it does not imply loss of advantage.",
         "Perturbation is RMSE of normalized deficit with equal-date weights, separately on each retained subset; not a bound on individual records.",
         "Fixed forecasts, cohort, capacities and dates. No retraining, sample shift, probability or financial guarantee.",
         "Uses previously inspected retrospective scores, not independent statistical significance or an estimate of actual SF/RF revisions.",
         "Normalized generation revision RMSE upper bounds deficit revision RMSE by the 1-Lipschitz positive-part map."]}

if __name__=="__main__":
    ref=json.loads(Path("data/uk_sdk_lead_ablation_case.json").read_text())
    result=evaluate(ref)
    Path("uk-label-sensitivity.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("UK_LABEL_SENSITIVITY="+json.dumps(result,separators=(",",":"),allow_nan=False))
