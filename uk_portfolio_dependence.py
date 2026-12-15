"""Retrospective synthetic portfolio dependence experiment.

Freeze cohort from fit/calibration only. Compare synchronized residual
scenarios with independent permutations of the very same marginals.
Only 12 calibration slots: no reliable extreme-tail or financial claim.
"""
import numpy as np
import pandas as pd
from paired_day_diagnostics import paired_day_diagnostics

def scenario_totals(residuals,location,capacity,repeats=100,seed=42):
    r,m,c=[np.asarray(v,float) for v in (residuals,location,capacity)]
    if r.ndim!=2 or not r.size or m.shape!=(r.shape[1],) or c.shape!=m.shape or not all(np.isfinite(v).all() for v in (r,m,c)) or np.any(c<=0) or repeats<1:
        raise ValueError("Invalid aligned scenario inputs")
    x=np.tile((r+m)*c,(repeats,1))
    rng=np.random.default_rng(seed)
    independent=np.column_stack([rng.permutation(x[:,j]) for j in range(x.shape[1])])
    return x.sum(axis=1),independent.sum(axis=1)

def crps(samples,actual):
    x=np.sort(np.asarray(samples,float))
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or not np.isfinite(actual):raise ValueError("Invalid CRPS input")
    n=len(x)
    return float(np.mean(abs(x-actual))-np.dot(2*np.arange(1,n+1)-n-1,x)/n**2)

def portfolio_cohort(train,cal,n=20):
    counts=[]
    for frame in (train,cal):
        if frame.duplicated(["date","period","unit"]).any():raise ValueError("Duplicate keys")
        total=frame[["date","period"]].drop_duplicates().shape[0]
        k=frame.groupby("unit").size()
        counts.append(set(k[k==total].index))
    eligible=counts[0]&counts[1]
    ranking=train[train.unit.isin(eligible)].groupby("unit").capacity.median().sort_index().sort_values(ascending=False,kind="stable")
    if len(ranking)<n:raise ValueError("Insufficient complete historical cohort")
    return ranking.index[:n].tolist()

def evaluate_portfolio(train,cal,test,mixture=False,linear=False):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from uk_fixed_position_risk import FEATURES
    units=portfolio_cohort(train,cal)
    def matrix(frame,column):
        x=frame[frame.unit.isin(units)].pivot(index=["date","period"],columns="unit",values=column).reindex(columns=units)
        expected=frame[["date","period"]].drop_duplicates().shape[0]
        if len(x)!=expected or x.isna().any().any():raise ValueError("Incomplete frozen portfolio; no test-based substitutions")
        return x
    model=HistGradientBoostingRegressor(loss="quantile",quantile=.5,max_iter=100,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=1.,early_stopping=False,random_state=42)
    model.fit(train[FEATURES],train.actual/train.capacity-train.ratio)
    if linear:
        from sklearn.linear_model import QuantileRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        linear_model=make_pipeline(StandardScaler(),QuantileRegressor(quantile=.5,alpha=.001,solver="highs"))
        linear_model.fit(train[FEATURES],train.actual/train.capacity-train.ratio)
    ca=cal.copy();te=test.copy()
    for f in (ca,te):
        f["hybrid"]=f.ratio+model.predict(f[FEATURES])
        f["normalized"]=f.actual/f.capacity
        if linear:f["linear"]=f.ratio+linear_model.predict(f[FEATURES])
    cap=matrix(te,"capacity");actual=matrix(te,"actual").sum(axis=1)
    observed=actual.to_numpy()
    days=np.array([d for d,p in cap.index])
    scores={};losses={};mixture_selection={}
    methods=[("official","ratio"),("hybrid","hybrid")]
    if linear:methods.append(("linear","linear"))
    for name,loc in methods:
        residual=(matrix(ca,"normalized")-matrix(ca,loc)).to_numpy()
        locations=matrix(te,loc)
        distributions={"synchronized":[],"independent":[]}
        if mixture:
            from portfolio_mixture import calibrate_weight,mixed_samples
            cm=matrix(ca,loc);cc=matrix(ca,"capacity");cy=matrix(ca,"actual").sum(axis=1)
            w,cv=calibrate_weight(residual,cm.to_numpy(),cc.to_numpy(),cy.to_numpy(),[d for d,p in cm.index])
            mixture_selection[name]={"selected_weight":w,"calibration_crps":cv}
            distributions["mixture"]=[]
        for i in range(len(cap)):
            a,b=scenario_totals(residual,locations.iloc[i].to_numpy(),cap.iloc[i].to_numpy(),seed=42+i)
            distributions["synchronized"].append(a);distributions["independent"].append(b)
            if mixture:distributions["mixture"].append(mixed_samples(a,b,w))
        for dependence,scenarios in distributions.items():
            x=np.stack(scenarios)
            key=name+"_"+dependence
            loss=np.array([crps(row,y) for row,y in zip(x,observed)])
            losses[key]={"crps":loss}
            result={"crps_mw":float(loss.mean()),"mean_scenario_std_mw":float(x.std(axis=1).mean()),"contracts":{}}
            for threshold in (.25,.5,.75):
                contract=threshold*cap.sum(axis=1).to_numpy()
                event=observed<contract
                realized=np.maximum(contract-observed,0)*.5
                gap=contract[:,None]-x
                p=(gap>0).mean(axis=1);s=np.maximum(gap,0).mean(axis=1)*.5
                brier=(p-event)**2;mse=(s-realized)**2
                losses[key][str(threshold)+"_brier"]=brier
                losses[key][str(threshold)+"_mse"]=mse
                result["contracts"][str(threshold)]={"brier":float(brier.mean()),"expected_deficit_mse_mwh2":float(mse.mean()),"mean_probability":float(p.mean()),"event_rate":float(event.mean()),"mean_expected_deficit_mwh":float(s.mean()),"mean_observed_deficit_mwh":float(realized.mean())}
            scores[key]=result
    pairs={}
    for base,candidate in (("official_independent","official_synchronized"),("hybrid_independent","hybrid_synchronized"),("official_synchronized","hybrid_synchronized")):
        pairs[candidate+"_vs_"+base]={k:paired_day_diagnostics(days,losses[base][k],losses[candidate][k]) for k in losses[base]}
    if mixture:
        for base,candidate in (("official_mixture","hybrid_mixture"),("hybrid_independent","hybrid_mixture"),("hybrid_synchronized","hybrid_mixture")):
            pairs[candidate+"_vs_"+base]={k:paired_day_diagnostics(days,losses[base][k],losses[candidate][k]) for k in losses[base]}
    if linear:
        for dependence in (("independent","synchronized","mixture") if mixture else ("independent","synchronized")):
            base="linear_"+dependence;candidate="hybrid_"+dependence
            pairs[candidate+"_vs_"+base]={k:paired_day_diagnostics(days,losses[base][k],losses[candidate][k]) for k in losses[base]}
    return {"mixture_selection":mixture_selection,"status":"synthetic_portfolio_development","units":len(units),"calibration_slots":len(residual),"test_slots":len(cap),"test_dates":len(set(days)),"scores":scores,"paired":pairs,
       "limitations":["Synthetic portfolio of top 20 historical median capacity units with complete fit/calibration records; not a real participant.",
       "Synchronized residual slots preserve empirical cross-unit dependence; independent permutations preserve exactly the same marginal values, not a fitted copula.",
       f"{len(residual)} calibration slots, repeated samples do not create independent information. No VaR/CVaR or tail accuracy claim.",
       "Sparse retrospective revised RF labels; no operational, financial or independent validation."]}
