"""Public, synthetic PPA and imbalance research laboratory."""
import altair as alt
import pandas as pd
import streamlit as st
from financial_risk import synthetic_intervals,evaluate,SOURCES,LIMITATION

def render():
    st.subheader("Contract & imbalance exposure")
    st.caption("ENERGY RISK INTELLIGENCE / 15-MINUTE SETTLEMENT SIMULATOR")
    st.write("Compare how a renewable producer's cash flow changes when generation falls below forecast and market positions need to be adjusted.")
    with st.expander("Scenario inputs",expanded=True):
        a,b,c=st.columns(3)
        hours=a.selectbox("Contract horizon (hours)",[4,24,72,168],index=1,key="risk_hours")
        forecast=b.number_input("Day-ahead generation forecast (MW)",0.,85.,25.,step=1.,key="risk_forecast")
        actual=c.number_input("Actual generation (MW)",0.,85.,16.25,step=.25,key="risk_actual")
        a,b,c=st.columns(3)
        updated=a.number_input("Updated intraday forecast (MW)",0.,85.,18.,step=.25,key="risk_updated")
        fixed=b.number_input("Fixed PPA delivery (MW)",0.,85.,25.,step=1.,key="risk_fixed")
        ppa=c.number_input("PPA price (€/MWh)",-100.,500.,80.,step=5.,key="risk_ppa")
        a,b,c=st.columns(3)
        da=a.number_input("Day-ahead price (€/MWh)",-500.,2000.,80.,step=5.,key="risk_da")
        intraday=b.number_input("Intraday price (€/MWh)",-500.,2000.,180.,step=5.,key="risk_id")
        imbalance=c.number_input("Assumed imbalance price (€/MWh)",-500.,2000.,250.,step=5.,key="risk_imb")
        fraction=st.slider("Intraday adjustment of forecast error",0.,1.,1.,step=.05,key="risk_hedge",format="%.2f")
        st.caption("1.00 = adjust the full updated forecast difference; 0.00 = no intraday adjustment. All assumptions are hypothetical, constant across the horizon.")
    intervals=synthetic_intervals(hours,forecast,updated,actual,fixed,ppa,da,intraday,imbalance)
    results={key:evaluate(intervals,key,fraction) for key in ("baseload","pay_as_produced","merchant")}
    labels={"baseload":"Fixed-volume PPA","pay_as_produced":"Pay-as-produced PPA","merchant":"Merchant"}
    chosen=st.radio("Contract to investigate",list(labels),format_func=labels.get,horizontal=True,key="risk_contract")
    result=results[chosen]; t=result["totals"]
    a,b,c=st.columns(3)
    a.metric("Net settlement cash flow",f"€{t['net_settlement_eur']:,.0f}")
    b.metric("Residual shortfall",f"{t['shortfall_mwh']:,.2f} MWh")
    c.metric("Intraday adjustment effect",f"€{result['intraday_adjustment_effect_eur']:,.0f}")
    st.caption("Net settlement cash flow is before operating costs, fees and taxes. A positive imbalance cash flow is a credit; a negative value is a charge.")
    if chosen=="pay_as_produced":
        st.info("Under this illustrative contract the buyer assumes balancing responsibility. The seller is paid for actual delivered generation, with no simulated market or imbalance legs.")
    elif t["shortfall_mwh"]>0:
        st.write(f"After the intraday adjustment, **{t['shortfall_mwh']:,.2f} MWh** of delivery shortfall remains. It is valued at the assumed imbalance price, not at the day-ahead price.")
    elif t["surplus_mwh"]>0:
        st.write(f"After adjustment, the portfolio has **{t['surplus_mwh']:,.2f} MWh** of surplus to settle.")
    else:
        st.write("The assumed forecast adjustment eliminates residual imbalances.")
    st.markdown("#### Where the cash flow comes from")
    legs=pd.DataFrame([{"Component":label,"Cash flow (€)":t[key]} for label,key in [
        ("Contract revenue","contract_eur"),("Day-ahead trades","day_ahead_eur"),("Intraday trades","intraday_eur"),("Imbalance settlement","imbalance_eur")]])
    chart=alt.Chart(legs).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Cash flow (€):Q",axis=alt.Axis(format="~s",grid=True)),
        y=alt.Y("Component:N",sort=legs["Component"].tolist(),title=None),
        color=alt.condition("datum['Cash flow (€)'] >= 0",alt.value("#62d3c6"),alt.value("#e79494")),
        tooltip=["Component",alt.Tooltip("Cash flow (€):Q",format=",.2f")]).properties(height=170)
    st.altair_chart(chart.configure_view(stroke=None),use_container_width=True)
    st.markdown("#### Contract comparison")
    table=pd.DataFrame([{"Contract":labels[k],"Net cash flow (€)":round(v["totals"]["net_settlement_eur"],2),
        "Residual shortfall (MWh)":round(v["totals"]["shortfall_mwh"],2),
        "Intraday effect (€)":round(v["intraday_adjustment_effect_eur"],2)} for k,v in results.items()])
    st.dataframe(table,hide_index=True,use_container_width=True)
    st.caption("This is a scenario comparison using identical assumed PPA prices, not a fair-value comparison of market contract offers. Actual PPA prices and balancing responsibility differ by product.")
    with st.expander("Quarter-hour calculation and methodology"):
        st.dataframe(pd.DataFrame(result["rows"]),hide_index=True,use_container_width=True)
        st.code("Day-ahead sale = initial forecast − fixed contract\nIntraday sale = adjustment fraction × (updated forecast − initial forecast)\nResidual imbalance = actual generation − contract − day-ahead sale − intraday sale\nCash flow = contract + day-ahead + intraday + imbalance cash flows",language="text")
        st.write(LIMITATION)
        st.markdown("[Official German imbalance price methodology]("+SOURCES["imbalance"]+") · [Quarter-hour billing]("+SOURCES["interval"]+") · [PPA structures]("+SOURCES["ppa"]+")")
    st.caption("Illustrative analytical module, separate from the approved research report. No live reBAP prices, forecasts, trading or recommendations.")
