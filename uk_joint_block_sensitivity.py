"""Joint date-block sensitivity of all matched comparisons.

Resample entire date vectors, preserving cross-level and cross-method
dependence. Circular contiguous blocks in sampled-date order; no inference
of significance from these previously inspected data.
"""
import json,math
from pathlib import Path

LEVELS=("0.25","0.375","0.5","0.625","0.75")
BASES=("empirical_direct","linear_direct")
METRICS=("shortfall_mse","brier")
BLOCKS=(1,2,3,6)
REPS=10000
SEED=20261216

def vectors(report,metric):
    dates=None;cols=[]
    for q in LEVELS:
        for base in BASES:
            rows=report["evaluation"][q]["paired"][base][metric]["daily"]
            d=[r["date"] for r in rows]
            if d!=sorted(set(d)) or len(d)<max(BLOCKS)*2:raise ValueError("Require ordered unique dates")
            if dates is None:dates=d
            if d!=dates:raise ValueError("Unmatched comparison dates")
            c=[(float(r["baseline_loss"]),float(r["candidate_loss"])) for r in rows]
            if any(not math.isfinite(x) or x<0 for pair in c for x in pair):raise ValueError("Invalid losses")
            cols.append(c)
    return dates,list(zip(*cols))

def minimum_gain(rows,indices):
    n=len(rows[0]);b=[0.]*n;a=[0.]*n
    for i in indices:
        for j,(x,y) in enumerate(rows[i]):b[j]+=x;a[j]+=y
    if any(x<=0 for x in b):raise ValueError("Nonpositive aggregate baseline")
    return min((x-y)/x for x,y in zip(b,a))

def bootstrap(rows,length,reps=REPS,seed=SEED):
    n=len(rows);state=seed;mins=[]
    for _ in range(reps):
        ix=[]
        while len(ix)<n:
            state=(1664525*state+1013904223)%4294967296
            start=(state*n)//4294967296
            ix.extend((start+k)%n for k in range(length))
        mins.append(minimum_gain(rows,ix[:n]))
    mins.sort()
    return {"all_comparisons_positive_fraction":sum(x>0 for x in mins)/reps,
            "minimum_relative_gain_percentile_2_5":mins[math.floor(.025*(reps-1))],
            "minimum_relative_gain_median":mins[math.floor(.5*(reps-1))],
            "minimum_relative_gain_percentile_97_5":mins[math.floor(.975*(reps-1))]}

def evaluate(report):
    out={}
    for metric in METRICS:
        dates,rows=vectors(report,metric)
        out[metric]={"dates":len(dates),"comparisons":len(rows[0]),
            "observed_minimum_relative_gain":minimum_gain(rows,range(len(rows))),
            "circular_blocks":{str(k):bootstrap(rows,k) for k in BLOCKS},
            "contiguous_deletion":{str(k):min(minimum_gain(rows,[i for i in range(len(rows)) if not start<=i<start+k])
                for start in range(len(rows)-k+1)) for k in BLOCKS}}
    return {"status":"exploratory_joint_date_block_sensitivity","input_sha256":report["input_sha256"],
            "replicates_per_block":REPS,"seed":SEED,"results":out,
            "limitations":["Minimum relative gain across ten comparisons computed jointly per resample.",
             "Blocks follow sampled dates (not consecutive calendar days), wrap end to beginning; stationarity not established.",
             "Previously inspected fixed predictions, no model refitting or independent confirmation.",
             "Resampling fractions and percentile ranges are descriptive sensitivity diagnostics, not probabilities of future success or confidence guarantees."]}

if __name__=="__main__":
    r=evaluate(json.loads(Path("data/uk_sdk_lead_ablation_case.json").read_text()))
    Path("uk-joint-block-sensitivity.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("UK_JOINT_BLOCK_SENSITIVITY="+json.dumps(r,separators=(",",":"),allow_nan=False))
