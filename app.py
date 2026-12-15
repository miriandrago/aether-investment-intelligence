"""Aether research workspace. Run with: streamlit run app.py"""
import datetime as dt
import json
import pandas as pd
import streamlit as st
from aether import SMARD, investigate, timestamp

st.set_page_config(page_title="Aether | Energy Investment Intelligence", page_icon="⚡", layout="wide")
st.title("AETHER")
st.caption("ENERGY MARKET INTELLIGENCE / EVIDENCE-FIRST AI INVESTIGATION")
st.write("Investigate unusual German electricity prices, compare market evidence and examine illustrative revenue sensitivity.")
mode = st.sidebar.radio("Workspace", ["Historical reference case", "Run investigation"])
st.sidebar.caption("Research prototype • No trading or investment recommendations")

if mode == "Historical reference case":
    st.subheader("12 December 2024 | German electricity price peak")
    st.info("Published reference facts from the German regulator. These are not results generated or validated by Aether.")
    a,b,c = st.columns(3)
    a.metric("Day-ahead price", "€936.28/MWh")
    b.metric("Wind + solar generation", "1.4 GWh")
    c.metric("Electricity consumption", "66.8 GWh")
    st.caption("17:00–18:00 CET (16:00–17:00 UTC). Source: Bundesnetzagentur, SMARD, Evaluation of last year.")
    st.markdown("[Official historical account](https://www.smard.de/page/en/topic-article/213922/215704/evaluation-of-last-year) · [Regulatory investigation](https://www.smard.de/en/study-of-electricity-price-peaks-completed-218346)")
    st.subheader("Reference asset sensitivity")
    mw = st.slider("Reference capacity (MW)", 1, 100, 10)
    cf = st.slider("Assumed capacity factor (%)", 0, 100, 30)
    energy = mw * cf / 100
    st.metric("Illustrative one-hour gross spot revenue", f"€{energy*936.28:,.2f}")
    st.caption("Hypothetical asset, not observed generation, profit or realized investment returns. Excludes hedges, costs, balancing and contracts.")
    st.write("Choose Run investigation to ask the agent to retrieve historical series and independently examine the event.")
else:
    st.subheader("Investigation workspace")
    with st.form("investigation"):
        a,b = st.columns(2)
        start = a.date_input("Start date (UTC)", dt.date(2024,12,9), max_value=dt.date(2025,9,30))
        end = b.date_input("End date (exclusive, UTC)", dt.date(2024,12,16), max_value=dt.date(2025,10,1))
        mw = st.number_input("Reference capacity (MW)", min_value=0.1, max_value=1000.0, value=10.0)
        model = st.text_input("Optional local Ollama model", help="Leave blank for deterministic planning. A local model must already be installed and running on the server.")
        run = st.form_submit_button("Investigate market event", type="primary")
    if run:
        if not 0 < (end-start).days <= 31:
            st.error("Select an exclusive end date 1–31 days after the start.")
        else:
            try:
                with st.spinner("Retrieving public market data and evaluating tools..."):
                    t0,t1 = timestamp(str(start)),timestamp(str(end))
                    source = SMARD(t0-35*86400000,t1)
                    report = investigate(source,t0,model.strip() or None,mw)
                    prices = source.cache.get("price", {})
                    st.session_state["report"] = report
                    st.session_state["prices"] = {t:v for t,v in prices.items() if t0 <= t < t1}
            except Exception as exc:
                st.session_state.pop("report",None)
                st.session_state.pop("prices",None)
                st.error(f"Investigation could not complete: {exc}. No result was fabricated. Try again or inspect the source service.")
    if "report" in st.session_state:
        report = st.session_state["report"]
        prices = st.session_state["prices"]
        st.caption(f"Result: {report['status']} | event: {report['event_utc'] or 'none'}")
        if prices:
            frame = pd.DataFrame({"time":pd.to_datetime(list(prices),unit="ms",utc=True),"EUR/MWh":list(prices.values())}).set_index("time")
            st.line_chart(frame.sort_index())
        if report["status"] == "investigated":
            st.subheader("Evidence and hypothesis checks")
            st.dataframe(pd.DataFrame([{"hypothesis":k,"assessment":v} for k,v in report["hypotheses"].items()]),hide_index=True)
            st.write(report["conclusion"])
            st.subheader("Tool execution trace")
            st.dataframe(pd.DataFrame(report["trace"]),hide_index=True)
        else:
            st.warning("No event met the configured detection thresholds.")
        with st.expander("Evidence, source URLs and limitations"):
            st.json(report)
        st.download_button("Download audit report (JSON)",json.dumps(report,indent=2),"aether-report.json","application/json")
st.divider()
st.caption("Independent portfolio research prototype. Public data may be incomplete or revised. All attribution claims require human review.")
