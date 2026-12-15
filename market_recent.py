"""Price-model upgrade: separate label availability for DA and final reBAP.

Development hypothesis: DA observations can be used sooner than final reBAP.
Use a conservative nominal D-2 cutoff for DA labels, rolling 90 delivery days.
Exact historical vintage is unverified. Keep spread predictions unchanged.
"""
import numpy as np
from market_risk import DAY,Q,LEVELS

def recent_da_rows(rows,origin,days=90):
    if origin%DAY or days<30:raise ValueError("Invalid training origin/window")
    cutoff=origin-DAY
    start=cutoff-days*DAY
    eligible=[r for r in rows if start<=r[0]<cutoff]
    if len(eligible)<20*96:raise ValueError("Insufficient recent DA labels")
    if any(b[0]<=a[0] for a,b in zip(eligible,eligible[1:])):raise ValueError("Unordered rows")
    return eligible

def da_quantiles(train,test,method):
    x=np.array([r[1] for r in train]);xt=np.array([r[1] for r in test])
    y=np.array([r[2][0] for r in train]);lag=x[:,5];lag_test=xt[:,5]
    if method=="seasonal_residual":
        e=y-lag
        slots=np.array([(r[0]%DAY)//Q for r in train])
        table=np.array([np.quantile(e[slots==i],LEVELS) if np.sum(slots==i)>=12 else np.quantile(e,LEVELS) for i in range(96)])
        pred=np.array([table[(r[0]%DAY)//Q] for r in test])+lag_test[:,None]
    elif method in ("direct","residual"):
        from xgboost import XGBRegressor
        residual=method=="residual"
        target=y-lag if residual else y
        p=[]
        for q in LEVELS:
            model=XGBRegressor(objective="reg:quantileerror",quantile_alpha=float(q),n_estimators=100,max_depth=3,min_child_weight=30,learning_rate=.05,reg_lambda=2.,random_state=42,n_jobs=2,tree_method="hist")
            model.fit(x,target);p.append(model.predict(xt))
        pred=np.column_stack(p)
        if residual:pred+=lag_test[:,None]
    else:raise ValueError("Unknown DA model")
    if not np.isfinite(pred).all():raise ValueError("Nonfinite DA forecasts")
    return np.sort(pred,axis=1)

def replace_da(original,updated):
    a=np.asarray(original,float).copy();b=np.asarray(updated,float)
    if a.ndim!=3 or a.shape[1:]!=(3,3) or b.shape!=(len(a),3) or not np.isfinite(b).all() or np.any(np.diff(b,axis=1)<0):
        raise ValueError("Invalid DA replacement")
    a[:,0,:]=b
    return a


def build_da_rows(da,wind,start,end):
    """Build DA-only training labels without requiring any reBAP file.

    UTC daily profiles and target DA label match market_risk.build_rows
    for overlapping valid quarters. No current-day observed wind feature.
    """
    from market_risk import market_features
    if start%DAY or end%DAY or end<=start:raise ValueError("Require whole UTC days")
    rows=[]
    for day in range(start,end,DAY):
        keys2=[day-2*DAY+i*Q for i in range(96)]
        keys7=[day-7*DAY+i*Q for i in range(96)]
        if not all(k in da and k in wind for k in keys2+keys7):continue
        x=market_features(day,[da[k] for k in keys2],[da[k] for k in keys7],
                          [wind[k] for k in keys2],[wind[k] for k in keys7])
        for i,t in enumerate(range(day,day+DAY,Q)):
            if t not in da:continue
            label=float(da[t])
            if not np.isfinite(label):raise ValueError("Nonfinite DA label")
            rows.append((t,x[i],[label]))
    return rows
