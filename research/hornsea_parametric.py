"""Worked parametric-cover illustration using the pinned HEFTcom24 archive.

Trigger: prior-day forecast wind index, not observed wind or a real policy.
Loss proxy: observed generation below a fixed output commitment.
No actual insured losses, no policy pricing or customer claims.
"""
import hashlib,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from heft_audit import acquire,RECORD
from heft_wind import load,TRAIN_END,TEST_START,END

WIND_TRIGGER=6.0
COMMITMENT_MW=480.
PAYOUT_GBP=1000.
FEE_GBP_PER_MWH=50.

def calculate(wind_mps,generation_mw):
    w,y=np.asarray(wind_mps,float),np.asarray(generation_mw,float)
    if w.ndim!=1 or w.shape!=y.shape or not len(w) or not np.isfinite([w,y]).all() or np.any(w<0) or np.any(y<0):
        raise ValueError("Invalid aligned wind/generation observations")
    trigger=w<WIND_TRIGGER
    deficit=np.maximum(COMMITMENT_MW-y,0)*.5
    loss=deficit>0
    payout=PAYOUT_GBP*trigger
    proxy=FEE_GBP_PER_MWH*deficit
    n=len(w)
    return {"intervals":n,"trigger_count":int(trigger.sum()),"trigger_frequency":float(trigger.mean()),
        "loss_proxy_count":int(loss.sum()),"loss_proxy_frequency":float(loss.mean()),
        "expected_generation_deficit_mwh_empirical":float(deficit.mean()),
        "mean_hypothetical_payout_gbp":float(payout.mean()),
        "mean_hypothetical_loss_proxy_gbp":float(proxy.mean()),
        "payout_without_loss_proxy":int((trigger&~loss).sum()),
        "loss_proxy_without_payout":int((~trigger&loss).sum()),
        "both":int((trigger&loss).sum()),"neither":int((~trigger&~loss).sum()),
        "payout_without_loss_proxy_given_trigger":float((trigger&~loss).sum()/trigger.sum()) if trigger.any() else None,
        "loss_proxy_without_payout_given_loss_proxy":float((~trigger&loss).sum()/loss.sum()) if loss.any() else None,
        "mean_absolute_payout_loss_proxy_gap_gbp":float(np.mean(abs(payout-proxy)))}

def evaluate(df):
    train=df[df.dtm<TRAIN_END];test=df[(df.dtm>=TEST_START)&(df.dtm<END)]
    if len(train)<3000 or len(test)<3500 or train.dtm.max()>=test.dtm.min():
        raise ValueError("Insufficient or overlapping matched archive")
    a,b=[calculate(d.x1,d.Wind_MW) for d in (train,test)]
    return {"status":"historical_worked_parametric_trigger_example","source":RECORD,
        "contract_assumptions":{"index":"prior-day 00 UTC DWD ICON-EU forecast spatial mean wind at 100m",
            "trigger_mps_strictly_below":WIND_TRIGGER,"output_commitment_mw":COMMITMENT_MW,
            "fixed_payout_per_half_hour_gbp":PAYOUT_GBP,"hypothetical_deficit_fee_gbp_per_mwh":FEE_GBP_PER_MWH},
        "historical_estimate":a,"retrospective_test":b,
        "test_days":int(test.dtm.dt.normalize().nunique()),
        "test_period":[str(test.dtm.min()),str(test.dtm.max())],
        "limitations":["Actual Hornsea 1 generation and archived forecast index; no observed insured losses or existing contract.",
          "Thresholds, payout and deficit fee hypothetical, not optimized or quoted premiums.",
          "Training empirical frequencies estimate historical trigger risk; no conditional forecasting superiority claim.",
          "Loss proxy is missed fixed energy commitment, not independently observed financial loss. Basis-risk rates refer only to this proxy.",
          "Forecast publication timing unverified; half-hours and days correlated; previously inspected archive, not prospective.",
          "Dataset-specific reuse terms must be confirmed before commercial use; no raw records published."]}

def main():
    with tempfile.TemporaryDirectory() as tmp:
        df=load(acquire(Path(tmp)))
        report=evaluate(df)
        report["input_sha256"]=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    Path("hornsea-parametric-result.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("HORNSEA_PARAMETRIC="+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()
