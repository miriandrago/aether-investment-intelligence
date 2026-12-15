"""Synthetic integration smoke only; never evidence of real forecast accuracy."""
import json
import numpy as np
from aether import timestamp
from weather_risk import START,END,HOUR,benchmark
rng=np.random.default_rng(42)
rows=[]
for i,t in enumerate(range(timestamp(START),timestamp(END),HOUR)):
    x=rng.uniform(2,15,8)
    x[6]=np.sin(i/24*2*np.pi); x[7]=np.cos(i/24*2*np.pi)
    actual=float(100*np.mean(x[:6]**2)+rng.uniform(0,100))
    rows.append((t,x.tolist(),actual,actual+float(rng.uniform(0,300))))
r=benchmark(rows,24,("hist_gradient_boosting","lightgbm","xgboost"),hybrid=True)
assert len(r["candidate_validation"])==3
assert len(r["hybrid_experimental"]["candidate_validation"])==3
assert np.isfinite(r["hybrid_experimental"]["p20_cost_eur"])
assert r["selected_model"]==min(r["candidate_validation"],key=lambda k:r["candidate_validation"][k]["validation_pinball_loss_mwh"])
assert r["counts"]["test"]>0
assert all(np.isfinite(v) for m in r["candidate_validation"].values() for v in m.values())
print("SYNTHETIC_INTEGRATION_ONLY="+json.dumps({"selected_model":r["selected_model"],"models":list(r["candidate_validation"]),"counts":r["counts"]}))
