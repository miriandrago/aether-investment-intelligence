"""Aether Investment Intelligence — local research workspace."""
import json
import datetime as dt
import pandas as pd
import streamlit as st
from copilot import run, Store, ASSETS
from evaluate import evaluate
from brief import approved_brief

st.set_page_config(page_title="Aether | Investment Intelligence",layout="wide",page_icon="◇")
st.title("AETHER")
st.caption("INVESTMENT INTELLIGENCE / CLIMATE · ENERGY · REGULATORY RISK")
st.info("Research prototype • Public evidence + synthetic portfolio • No trading or investment recommendations")
mode=st.sidebar.radio("Workspace",["Research copilot","Historical case","Evaluation & architecture"])
st.sidebar.caption("Local model optional. No credentials needed for extractive mode.")
if mode=="Historical case":
    st.header("German electricity price spike | 12 December 2024")
    st.caption("Published regulator observations, not independently reproduced by the agent.")
    a,b,c=st.columns(3)
    a.metric("Day-ahead price","€936.28/MWh")
    b.metric("Wind + solar","1.4 GWh")
    c.metric("Consumption","66.8 GWh")
    st.markdown("[SMARD annual review](https://www.smard.de/page/en/topic-article/213922/215704/evaluation-of-last-year)")
    st.write("17:00–18:00 CET. Low generation and high demand are contextual evidence, not sufficient causal proof.")
    st.dataframe(pd.DataFrame(ASSETS),hide_index=True)
elif mode=="Evaluation & architecture":
    st.header("Development evaluation")
    st.caption("Small manually authored development set; lexical retrieval and abstention, not independent LLM performance.")
    if st.button("Run development benchmark"):
        e=evaluate()
        a,b,c=st.columns(3)
        a.metric("Target hit @ 3",f"{e['hit_at_3']:.0%}")
        b.metric("Abstention accuracy",f"{e['abstention_accuracy']:.0%}")
        c.metric("Target ID precision",f"{e['target_id_precision']:.0%}")
        st.dataframe(pd.DataFrame(e["details"]),hide_index=True)
    st.code("Streamlit / REST API → LangGraph bounded planner → evidence + market + scenarios → draft → human review → research export")
    st.write("See the repository for benchmark design, data provenance, and limitations.")
else:
    st.header("Research workspace")
    with st.form("research"):
        q=st.text_area("Research question","How could a wind generation shortfall and higher electricity price affect a renewable portfolio, and what human oversight is required for high-risk AI?")
        live=st.checkbox("Retrieve historical SMARD and weather data (internet required)",False)
        full_text=st.checkbox("Use locally ingested EU regulations (run python ingest.py first)",False)
        retrieval=st.selectbox("Evidence retrieval",["lexical","hybrid"],help="Hybrid uses local BGE embeddings and requires pip install -r requirements-semantic.txt. First use downloads model weights.")
        a,b=st.columns(2)
        start=a.date_input("Start date UTC",dt.date(2024,12,9))
        end=b.date_input("End date exclusive UTC",dt.date(2024,12,16))
        model=st.text_input("Optional local Ollama model",help="Requires an Ollama server on this machine. Empty uses extractive mode.")
        st.subheader("Synthetic portfolio assumptions")
        a,b,c=st.columns(3)
        hours=a.number_input("Hours",1,8760,24)
        base=b.number_input("Baseline price EUR/MWh",value=80.)
        stress=c.number_input("Stress price EUR/MWh",value=120.)
        a,b=st.columns(2)
        wf=a.slider("Wind output multiplier",0.,1.,.5)
        sf=b.slider("Solar output multiplier",0.,1.,.8)
        submit=st.form_submit_button("Run research",type="primary")
    if submit:
        try:
            with st.spinner("Planning and gathering evidence…"):
                r=run(q,live,str(start),str(end),model.strip() or None,dict(hours=hours,base_price=base,stress_price=stress,wind_factor=wf,solar_factor=sf),full_text=full_text,retrieval_mode=retrieval)
                Store().save(r)
                st.session_state["rid"]=r["id"]
        except Exception as exc:
            st.session_state.pop("rid",None)
            st.error(str(exc))
    if "rid" in st.session_state:
        s=Store(); saved=s.read(st.session_state["rid"]); r=saved["report"]
        st.caption(f"Report {r['id']} | {r['orchestration']} | {r['planner']} | {r['generation']} | {r['retrieval_mode']}")
        st.subheader("Investigation results")
        st.write(r["answer"])
        for claim in r["claims"]:
            with st.container(border=True):
                st.write(claim["text"])
                st.caption(claim["locator"])
                st.write("Source excerpt: "+claim["quote"])
                st.markdown("[Open source]("+claim["url"]+")")
        if r.get("llm_draft"):
            st.subheader("Model-generated research draft")
            st.warning("Citation identifiers were checked, but semantic accuracy and applicability require human review.")
            for item in r["llm_draft"]:
                st.write(item["text"])
                st.caption("Evidence IDs: "+", ".join(item["citations"]))
        if r["portfolio"]:
            p=r["portfolio"]; a,b,c=st.columns(3)
            a.metric("Baseline gross revenue",f"€{p['baseline_eur']:,.2f}")
            b.metric("Stress gross revenue",f"€{p['stress_eur']:,.2f}")
            c.metric("Scenario difference",f"€{p['delta_eur']:,.2f}")
            df=pd.DataFrame(p["assets"])
            st.bar_chart(df.set_index("name")[["baseline_eur","stress_eur"]])
            st.dataframe(df,hide_index=True)
            st.caption(p["limitation"])
        if r["market"]:
            with st.expander("Historical investigation details"):
                st.json(r["market"])
        st.subheader("Tool execution and governance")
        st.dataframe(pd.DataFrame(r["trace"]),hide_index=True)
        with st.expander("Governance controls and limitations"):
            st.json(r["governance"])
            for limit in r["limitations"]: st.write(limit)
        st.subheader("Human review")
        st.caption("Demonstration only. Reviewer identity is self-reported; not institutional authorization.")
        if not saved["review"]:
            with st.form("review"):
                reviewer=st.text_input("Reviewer")
                note=st.text_area("Review rationale")
                decision=st.selectbox("Decision",["approved_for_research","rejected"])
                approve=st.form_submit_button("Record decision")
            if approve:
                try:
                    s.review(r["id"],decision,reviewer,note)
                    st.rerun()
                except Exception as exc: st.error(str(exc))
        else:
            st.json(saved["review"])
            if saved["review"]["decision"]=="approved_for_research":
                approved=s.export(r["id"])
                st.download_button("Export approved research report",json.dumps(approved,indent=2,ensure_ascii=False),"aether-research.json","application/json")
                st.download_button("Export investment brief (Markdown)",approved_brief(approved),"aether-brief.md","text/markdown")
        st.caption("SHA-256 report fingerprint: "+saved["report_hash"])
st.divider()
st.caption("Independent portfolio prototype. Not affiliated with any financial institution. No claim of regulatory compliance.")
