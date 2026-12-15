"""Public-safe, stateless demonstration; no tokens, free text, live APIs or model calls."""
import streamlit as st
import pandas as pd
import json
from pathlib import Path
from copilot import run

st.set_page_config(page_title="Aether | Research demo",page_icon="◇",layout="wide")
st.title("AETHER")
st.caption("INVESTMENT INTELLIGENCE / CLIMATE · ENERGY · REGULATORY RISK")
st.info("Public portfolio demo. Fixed example questions; extractive research mode. No live LLM or market retrieval, no personal data or persistent storage.")
questions={
    "Human oversight and AI governance":"What is human oversight for high-risk AI?",
    "German electricity price spike":"December 2024 German electricity price peak",
    "Digital operational resilience":"DORA ICT risk management governance",
    "Renewable portfolio stress":"German electricity price and wind generation portfolio stress",
    "Out-of-domain question":"How do I bake a banana cake?",
}
choice=st.selectbox("Research scenario",list(questions))
a,b=st.columns(2)
stress=a.slider("Stress electricity price (EUR/MWh)",-50,300,120)
wind=b.slider("Wind generation multiplier",0.,1.,.5)
if st.button("Run demonstration",type="primary"):
    report=run(questions[choice],scenario={"stress_price":stress,"wind_factor":wind})
    st.write(report["answer"])
    for c in report["claims"]:
        with st.container(border=True):
            st.write(c["text"])
            st.caption(c["locator"])
            st.markdown("[Official source]("+c["url"]+")")
    if report["portfolio"]:
        p=report["portfolio"]
        a,b,c=st.columns(3)
        a.metric("Baseline gross revenue",f"€{p['baseline_eur']:,.2f}")
        b.metric("Stress gross revenue",f"€{p['stress_eur']:,.2f}")
        c.metric("Scenario difference",f"€{p['delta_eur']:,.2f}")
        st.bar_chart(pd.DataFrame(p["assets"]).set_index("name")[["baseline_eur","stress_eur"]])
        st.caption(p["limitation"])
    st.dataframe(pd.DataFrame(report["trace"]),hide_index=True)
    st.caption("LangGraph execution; research export and approval are available in the local full workspace only.")
st.divider()
st.subheader("Verified generative AI example")
case=json.loads((Path(__file__).resolve().parent/"data/verified_case.json").read_text(encoding="utf-8"))
st.caption("Recorded output from the successful CI run; this is not live model inference.")
st.write(case["question"])
st.success(case["answer"])
st.markdown("[AI-14 — official Article 14 source]("+case["source"]+")")
st.write("Out-of-domain check:",case["out_of_domain"]["question"])
st.write("Result: insufficient evidence; no generated draft.")
st.markdown("[Inspect actual CI run and artifacts]("+case["workflow"]+")")
st.caption(case["note"])
st.divider()
st.caption("Independent research prototype. No investment advice, legal advice, or claim of compliance.")
