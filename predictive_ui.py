"""Recorded public-data forecast evaluation; never fabricate missing observations."""
import json
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

def render():
    st.subheader("Interactive 24-hour financial stress lab")
    st.caption("Recorded real-model output · synthetic weather and price inputs · no live API calls")
    ip=Path(__file__).resolve().parent/"data/integrated_stress_case.json"
    if ip.exists():
        from recorded_stress import reprice
        case=json.loads(ip.read_text(encoding="utf-8"))
        st.write("Explore how a fixed delivery contract and signed prices affect cash flow under three generation paths and three commitments.")
        a,b=st.columns(2)
        mw=a.number_input("Fixed delivery (MW)",0.,30.,10.,1.,key="recorded_mw")
        ppa=b.number_input("PPA (EUR/MWh)",-500.,2000.,80.,10.,key="recorded_ppa")
        da=a.number_input("Day-ahead (EUR/MWh)",-500.,2000.,80.,10.,key="recorded_da")
        imb=b.number_input("Imbalance (EUR/MWh)",-500.,2000.,200.,10.,key="recorded_imb")
        rows=pd.DataFrame(reprice(case,mw,ppa,da,imb))
        st.dataframe(rows.pivot(index="Generation path",columns="Commitment",values="Cash flow (EUR)").round(2),use_container_width=True)
        with st.expander("Cash-flow components and energy quantities"):
            st.dataframe(rows.round(2),hide_index=True)
        st.caption("Constant price assumptions across 24 hours; fixed recorded nominations and generation paths. P10/P50/P90 are simultaneous marginal stress paths, not probabilities of daily outcomes. No recommendation, trading, live forecast, costs or real asset data.")
        st.markdown("[Real-model integration test]("+case["workflow"]+")")
    else:
        st.info("Recorded integration evidence unavailable.")
    st.divider()
    st.subheader("Predictive wind intelligence")
    st.caption("FORECAST CALIBRATION / CHRONOLOGICAL HOLDOUT")
    st.write("A statistical learning model calibrates published wind generation forecasts and estimates an empirical range of plausible hourly production.")
    st.caption("Training: October 2024 · Residual calibration: November 2024 · Held-out evaluation: 1–15 December 2024 (UTC)")
    path=Path(__file__).resolve().parent/"data/wind_calibration_case.json"
    if not path.exists():
        st.info("The public-data evaluation has not yet been recorded. No simulated data are substituted for observations.")
        return
    case=json.loads(path.read_text(encoding="utf-8"))
    m=case["metrics"]; r=m["calibrated_ridge"]; b=m["raw_forecast_with_residual_calibration"]
    a,c,d=st.columns(3)
    a.metric("Held-out hours",f"{m['test_n']:,}")
    c.metric("Raw forecast MAE",f"{m['raw_point_mae_mwh']:,.0f} MWh")
    d.metric("Calibrated median MAE",f"{r['mae_mwh']:,.0f} MWh")
    if r["mean_pinball_loss_mwh"]>=b["mean_pinball_loss_mwh"]:
        st.warning("The experimental ridge model did not outperform the raw forecast with empirical residual calibration on this holdout. No accuracy improvement is claimed.")
    st.caption(f"Observed interval coverage: {r['coverage_p10_p90']:.1%} (nominal 80%). Coverage is measured on this holdout, not guaranteed for future periods.")
    st.markdown("#### Forecast and observed generation · 12 December 2024")
    df=pd.DataFrame(case["reference_day"])
    df["Time (UTC)"]=pd.to_datetime(df["timestamp"],utc=True)
    x=alt.X("Time (UTC):T",title="Hour (UTC)",axis=alt.Axis(format="%H:%M",grid=False))
    area=alt.Chart(df).mark_area(color="#62d3c6",opacity=.15).encode(x=x,y=alt.Y("p10:Q",title="National onshore generation (MWh/hour)"),y2="p90:Q")
    lines=df.melt(id_vars=["Time (UTC)"],value_vars=["published_forecast_mwh","actual_mwh","p50"],var_name="Series",value_name="Generation")
    lines["Series"]=lines["Series"].map({"published_forecast_mwh":"Published forecast","actual_mwh":"Observed","p50":"Calibrated median"})
    line=alt.Chart(lines).mark_line(strokeWidth=2).encode(x=x,y=alt.Y("Generation:Q",title="National onshore generation (MWh/hour)"),color=alt.Color("Series:N",scale=alt.Scale(domain=["Observed","Published forecast","Calibrated median"],range=["#e8eaf0","#8193a9","#62d3c6"])),tooltip=[alt.Tooltip("Time (UTC):T"),"Series",alt.Tooltip("Generation:Q",format=",.0f")])
    st.altair_chart(alt.layer(area,line).properties(height=285).configure_view(stroke=None).configure_legend(orient="bottom"),use_container_width=True)
    st.caption("Shaded band: empirical P10–P90. National wind generation, not actual portfolio production.")
    st.markdown("#### Illustrative financial exposure · experimental ridge scenarios")
    st.caption("Assumed exposure: 0.1% of German onshore generation; fixed delivery 25 MW; PPA/day-ahead €80, intraday €180, imbalance €250 per MWh. Not a specific wind farm or actual settlement.")
    fin=case["illustrative_financial_scenarios"]
    a,b,c=st.columns(3)
    for col,label,value in zip((a,b,c),("P10 cash flow","P50 cash flow","P90 cash flow"),fin["cash_flow_p10_p50_p90_eur"]):
        col.metric(label,f"€{value:,.0f}")
    st.caption(f"{fin['scenario_count']} historical residual-day scenarios. {fin['assumptions']}")
    with st.expander("Model evaluation and provenance"):
        st.dataframe(pd.DataFrame([{"Model":"Ridge calibration",**r},{"Model":"Raw forecast + empirical residuals",**m["raw_forecast_with_residual_calibration"]}]),hide_index=True)
        for item in case["limitations"]: st.write("• "+item)
        st.caption("Input SHA-256: "+case["input_sha256"])
        st.markdown("[Reproduce in GitHub Actions]("+case["workflow"]+") · [SMARD](https://www.smard.de/en)")

    st.divider()
    st.subheader("Weather-to-financial risk · 24-hour pilot")
    wp=Path(__file__).resolve().parent/"data/weather_risk_case.json"
    if not wp.exists():
        st.info("Weather benchmark not yet recorded.")
        return
    w=json.loads(wp.read_text(encoding="utf-8"))
    st.caption("Recorded public-data experiment · ICON-EU archived winds at three German proxy locations · SMARD national onshore generation.")
    a,b,c=st.columns(3)
    a.metric("Held-out hours",f"{w['counts']['test']:,}")
    b.metric("Weather-only MAE",f"{w['weather_ml']['mae_mwh']:,.0f} MWh")
    c.metric("Published forecast MAE",f"{w['operator_raw']['mae_mwh']:,.0f} MWh")
    st.warning("Weather-only ML did not outperform the published operator forecast. The benchmark is a research result, not an improved operational forecast.")
    labels={"weather_ml":"Weather-only ML","operator_raw":"Published forecast","operator_calibrated":"Published + residual calibration"}
    table=pd.DataFrame([{"Model":label,"MAE (MWh)":round(w[k]["mae_mwh"],2),
        "Low generation recall":f"{w[k]['low_generation_recall']:.1%}",
        "P10–P90 coverage":f"{w[k]['coverage_p10_p90']:.1%}" if "coverage_p10_p90" in w[k] else "Not applicable"} for k,label in labels.items()])
    st.dataframe(table,hide_index=True,use_container_width=True)
    st.markdown("#### Illustrative cost of forecast deviations")
    ec=w["economic_scenario"]
    a,b,c=st.columns(3)
    a.metric("Weather-only P20",f"€{ec['weather_p20_cost_eur']:,.0f}")
    b.metric("Published point forecast",f"€{ec['operator_raw_cost_eur']:,.0f}")
    c.metric("Published + calibrated P20",f"€{ec['operator_p20_cost_eur']:,.0f}")
    st.caption("Assumed penalties: €120/MWh shortfall, €30/MWh surplus, hypothetical 0.1% national exposure. No actual reBAP or realized savings. The comparison also differs by commitment quantile.")
    with st.expander("Weather benchmark method and evidence"):
        st.write("Training: October 2024–April 2025; validation: May–June 2025; test: July–September 2025, with 48-hour embargoes.")
        for item in w["limitations"]: st.write("• "+item)
        st.markdown("[Verified public-data experiment]("+w["workflow"]+")")
        st.caption("Input SHA-256: "+w["input_sha256"])

    hp=Path(__file__).resolve().parent/"data/hybrid_weather_case.json"
    if hp.exists():
        h=json.loads(hp.read_text(encoding="utf-8"))
        st.markdown("#### Conditional forecast-error model · development comparison")
        model=h["hybrid_experimental"]; base=h["operator_calibrated"]
        a,b,c=st.columns(3)
        a.metric("Selected model",model["selected_model"].upper())
        b.metric("Pinball loss reduction",f"{(1-model['mean_pinball_loss_mwh']/base['mean_pinball_loss_mwh']):.2%}")
        c.metric("Illustrative penalty reduction",f"{(1-model['p20_cost_eur']/h['economic_scenario']['operator_p20_cost_eur']):.2%}")
        st.caption("Compared with published forecast + residual calibration. Same previously inspected July–September 2025 period; not independent confirmation.")
        st.dataframe(pd.DataFrame([{"Model":label,"Median MAE (MWh)":round(m["mae_mwh"],2),
             "Pinball loss":round(m["mean_pinball_loss_mwh"],2),"Recall":f"{m['low_generation_recall']:.1%}",
             "Coverage":f"{m['coverage_p10_p90']:.1%}"} for label,m in [("Conventional residual calibration",base),("Conditional ML",model)]]),hide_index=True)
        st.caption("Point accuracy and recall deteriorated. Operator issue time is unverified; hypothetical asymmetric penalties are not observed cash savings.")
        st.markdown("[Experiment and reproducibility artifacts]("+h["workflow"]+")")


    cp=Path(__file__).resolve().parent/"data/confirmatory_weather_case.json"
    if cp.exists():
        c=json.loads(cp.read_text(encoding="utf-8"))
        model=c["hybrid_experimental"]; base=c["operator_calibrated"]
        st.markdown("#### New temporal holdout · October–December 2025")
        a,b,d=st.columns(3)
        a.metric("Pinball loss reduction",f"{1-model['mean_pinball_loss_mwh']/base['mean_pinball_loss_mwh']:.2%}")
        b.metric("Illustrative penalty reduction",f"{1-model['p20_cost_eur']/c['economic_scenario']['operator_p20_cost_eur']:.2%}")
        d.metric("Held-out coverage",f"{model['coverage_p10_p90']:.1%}")
        st.dataframe(pd.DataFrame([{"Model":label,"MAE (MWh)":round(m["mae_mwh"],2),"Pinball loss":round(m["mean_pinball_loss_mwh"],2),"Recall":f"{m['low_generation_recall']:.1%}","Coverage":f"{m['coverage_p10_p90']:.1%}"} for label,m in [("Conventional residual calibration",base),("Conditional XGBoost",model)]]),hide_index=True)
        uncertainty=c["paired_cost_uncertainty"]
        lo,hi=uncertainty["bootstrap_95pct_eur"]
        st.write(f"Paired simulated penalty difference: €{uncertainty['total_difference_eur']:,.0f}; 95% block-bootstrap interval €{lo:,.0f} to €{hi:,.0f}.")
        st.warning("The interval includes zero. Economic advantage is not statistically conclusive; forecast issuance vintage is unverified and penalties are hypothetical.")
        st.markdown("[New temporal holdout and evidence]("+c["workflow"]+")")

    gp=Path(__file__).resolve().parent/"data/german_settlement_case.json"
    if gp.exists():
        g=json.loads(gp.read_text(encoding="utf-8"))
        st.divider()
        st.subheader("German historical-price settlement")
        st.caption("October–December 2025 · 91 complete UTC days · hypothetical 0.1% national share · observed quarter-hour prices and generation.")
        a,b,c=st.columns(3)
        a.metric("Settled quarters",f"{g['settled_quarters']:,}")
        b.metric("Hybrid simulated cash flow",f"€{g['strategies']['hybrid_p20']['cash_flow_eur']:,.0f}")
        c.metric("Hybrid vs calibrated baseline",f"€{g['hybrid_minus_calibrated_eur']:,.0f}")
        labels={"raw":"Published point forecast","calibrated_p20":"Conventional P20","hybrid_p20":"Conditional XGBoost P20","perfect_generation_reference":"Perfect generation reference"}
        st.dataframe(pd.DataFrame([{"Strategy":label,"Simulated cash flow (EUR)":round(g["strategies"][k]["cash_flow_eur"],2),"Daily P05 cash flow (EUR)":round(g["strategies"][k]["daily_cash_flow_p05_eur"],2),"Lower-tail mean (EUR)":round(g["strategies"][k]["lower_tail_mean_daily_cash_flow_eur"],2)} for k,label in labels.items()]),hide_index=True)
        st.warning("The hybrid model did not outperform conventional calibration under observed settlement prices. The earlier hypothetical penalty improvement is not evidence of actual revenue gains.")
        with st.expander("Settlement methodology and limitations"):
            for item in g["limitations"]: st.write("• "+item)
            st.markdown("[Verified experiment]("+g["workflow"]+")")

    tp=Path(__file__).resolve().parent/"data/temporal_risk_case.json"
    if tp.exists():
        t=json.loads(tp.read_text(encoding="utf-8"))
        with st.expander("Temporal scenario research · development"):
            st.caption(f"{t['calibration_days']} calibration-day blocks; 92 previously inspected test days.")
            labels={"conventional_unscaled_blocks":"Conventional","conditional_unscaled_blocks":"XGBoost, unscaled blocks","conditional_scaled_blocks":"XGBoost, scaled blocks"}
            st.dataframe(pd.DataFrame([{"Method":label,"Daily energy CRPS":round(t[k]["daily_energy_crps_mwh"],2),"Energy score":round(t[k]["trajectory_energy_score"],2),"Daily coverage":f"{t[k]['daily_energy_coverage']:.1%}","Ramp CRPS":round(t[k]["ramp_crps_mwh"],2)} for k,label in labels.items()]),hide_index=True)
            st.caption("Scaled residual blocks improve daily energy CRPS but remain below nominal 80% coverage and worsen ramp CRPS versus conventional blocks. No forward financial VaR claim.")
            st.markdown("[Verified experiment]("+t["workflow"]+")")
    fp=Path(__file__).resolve().parent/"data/financial_policy_case.json"
    if fp.exists():
        p=json.loads(fp.read_text(encoding="utf-8"))
        with st.expander("Adaptive commitment research · development"):
            st.caption(f"{p['days']} common days · hypothetical 0.1% national share · historical prices.")
            labels={"raw":"Published point forecast","conventional_fixed_p20":"Conventional fixed P20","conventional_adaptive":"Conventional adaptive","hybrid_fixed_p20":"XGBoost fixed P20","hybrid_adaptive":"XGBoost adaptive"}
            st.dataframe(pd.DataFrame([{"Policy":label,"Simulated cash flow (EUR)":round(p["strategies"][k]["total_cash_flow_eur"],2),"Worst 10% mean daily cash flow (EUR)":round(p["strategies"][k]["daily_lower_tail_mean_10pct_eur"],2)} for k,label in labels.items()]),hide_index=True)
            st.warning("Adaptive XGBoost improved its own fixed policy but underperformed adaptive conventional calibration. Neither adaptive policy improved the original forecast's lower-tail mean. Historical price availability is unverified.")
            st.markdown("[Verified experiment]("+p["workflow"]+")")

    qp=Path(__file__).resolve().parent/"data/q1_policy_case.json"
    if qp.exists():
        q=json.loads(qp.read_text(encoding="utf-8"))
        st.divider()
        st.subheader("Q1 2026 · frozen temporal financial evaluation")
        st.caption(f"{q['days']} common complete UTC days · hypothetical national share · conservative 45-day month-end availability assumption.")
        m=q["strategies"];h=m["hybrid_adaptive"];b=m["conventional_adaptive"]
        a,c=st.columns(2)
        a.metric("Hybrid vs conventional cash flow",f"€{h['total_cash_flow_eur']-b['total_cash_flow_eur']:,.0f}")
        c.metric("Worst-decile daily mean difference",f"€{h['daily_lower_tail_mean_10pct_eur']-b['daily_lower_tail_mean_10pct_eur']:,.0f}")
        st.dataframe(pd.DataFrame([{"Policy":label,"Simulated cash flow (EUR)":round(m[k]["total_cash_flow_eur"],2),"Worst 10% daily mean (EUR)":round(m[k]["daily_lower_tail_mean_10pct_eur"],2)} for k,label in [("raw","Published point forecast"),("conventional_adaptive","Conventional adaptive"),("hybrid_adaptive","XGBoost adaptive")]]),hide_index=True)
        st.warning("Hybrid underperformed conventional adaptation in total cash flow. Its worst-decile mean was higher, but it selected P10 on all 89 days; adaptive value is not established. These are historical simulations, not commercial savings or validated forward risk estimates.")
        with st.expander("Q1 method and limitations"):
            for item in q["limitations"]: st.write("• "+item)
            st.markdown("[Verified evaluation]("+q["workflow"]+")")

    ukp=Path(__file__).resolve().parent/"data/heft_wind_case.json"
    if ukp.exists():
        uk=json.loads(ukp.read_text(encoding="utf-8"))
        st.divider()
        st.subheader("UK offshore wind · historical-price research")
        st.caption("Hornsea 1 · 20 February–19 May 2024 · 4,224 half-hourly test observations.")
        ml=uk["strategy"]["weather_ml"]; baseline=uk["strategy"]["climatology"]
        a,b,c=st.columns(3)
        a.metric("ML MAE",f"{uk['weather_ml']['mae_mw']:,.1f} MW")
        b.metric("Simulated ML revenue",f"£{ml['total_revenue_gbp']/1e6:.2f}M")
        c.metric("Relative to climatology",f"{(ml['total_revenue_gbp']/baseline['total_revenue_gbp']-1):+.1%}")
        st.dataframe(pd.DataFrame([{"Strategy":label,"Simulated revenue (GBP)":round(m["total_revenue_gbp"],2),"Mean absolute imbalance (MWh)":round(m["mean_abs_imbalance_mwh"],2)} for label,m in [("Climatology",baseline),("Weather median",uk["strategy"]["weather_median"]),("Weather quantile",ml),("Perfect generation reference",uk["strategy"]["perfect_generation_reference"])] ]),hide_index=True,use_container_width=True)
        st.warning(f"ML P10–P90 coverage: {uk['weather_ml']['coverage']:.1%}, below nominal 80%. Climatology is a simple baseline. This is a retrospective simulation, not earned revenue or an official competition result.")
        with st.expander("UK method and provenance"):
            for item in uk["limitations"]: st.write("• "+item)
            st.markdown("[Public dataset]("+uk["source"]+") · [Verified experiment]("+uk["workflow"]+")")
