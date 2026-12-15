"""Public Aether research workspace. Session-only, fixed prompts, no public LLM costs."""
import json
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st
from public_workspace import SCENARIOS, DEFAULT, research, review, sensitivity, export
from hosted_model import RequestBudget, authorize, synthesize

@st.cache_resource
def shared_budget():
    return RequestBudget(limit=10,window=3600)

def provider_config():
    try:
        return {k:st.secrets.get(k, '') for k in ('AETHER_GROQ_KEY','AETHER_GROQ_MODEL','AETHER_LIVE_CODE')}
    except (FileNotFoundError,KeyError):
        return {}


st.set_page_config(page_title="Aether | Investment Research",page_icon="◇",layout="wide")
st.markdown("""<style>
.block-container {padding-top:2.6rem;max-width:1250px;}
[data-testid="stMetric"] {background:#152338;border:1px solid #263a53;border-radius:12px;padding:15px;}
[data-testid="stMetricLabel"] {color:#a7bbcf;}
[data-testid="stSidebar"] {border-right:1px solid #263a53;}
h1 {letter-spacing:-1.4px;}
.aether-kicker {font-size:.72rem;letter-spacing:.18em;color:#62d3c6;font-weight:700;}
.aether-sub {color:#a7bbcf;font-size:.94rem;}
</style>""",unsafe_allow_html=True)
st.markdown('<div class="aether-kicker">AETHER / RESEARCH TERMINAL</div>',unsafe_allow_html=True)
st.title("Investment intelligence")
st.markdown('<div class="aether-sub">Climate · Energy · Regulatory Risk | Evidence-first decision support</div>',unsafe_allow_html=True)
st.caption("PUBLIC RESEARCH DEMO  ·  Live research tools  ·  AI validation  ·  Session-only review")
config=provider_config()
live_enabled=all(config.get(k) for k in ("AETHER_GROQ_KEY","AETHER_GROQ_MODEL","AETHER_LIVE_CODE")) and len(config.get("AETHER_LIVE_CODE",""))>=12
with st.sidebar:
    st.markdown("### Research configuration")
    choice=st.selectbox("Research scenario",list(SCENARIOS),index=0)
    st.caption(SCENARIOS[choice])
    st.divider()
    st.markdown("**Synthetic asset assumptions**")
    hours=st.selectbox("Scenario horizon (hours)",[1,24,168],index=1)
    base=st.number_input("Baseline electricity price (EUR/MWh)",-100,500,80)
    stress=st.slider("Stress electricity price (EUR/MWh)",-50,500,120)
    wind=st.slider("Wind output retained",0.,1.,.5,step=.05,format="%.2f")
    solar=st.slider("Solar output retained",0.,1.,.8,step=.05,format="%.2f")
    assumptions={"hours":hours,"base_price":base,"stress_price":stress,"wind_factor":wind,"solar_factor":solar}
    start=st.button("Run investigation",type="primary",use_container_width=True)
    st.caption("Changing assumptions does not change an existing report until a new investigation is run.")
    st.divider()
    st.markdown("[Source code](https://github.com/miriandrago/aether-investment-intelligence) · [Validation evidence](https://github.com/miriandrago/aether-investment-intelligence/actions/runs/49526810453)")
if start or "workspace" not in st.session_state:
    with st.spinner("Retrieving evidence and executing research tools..."):
        st.session_state.workspace=research(choice,assumptions)
        st.session_state.signature=(choice,tuple(assumptions.items()))
saved=st.session_state.workspace
r=saved["report"]
p=r.get("portfolio")
active=r["public_demo"]["scenario"]
if st.session_state.signature!=(choice,tuple(assumptions.items())):
    st.warning("Configuration changed. Run a new investigation to apply these assumptions.")
st.subheader(active)
st.write(r["question"])
tabs=st.tabs(["Overview","Evidence & agent trace","Human review","AI validation"])
with tabs[0]:
    if active==DEFAULT:
        st.markdown("#### Historical market context")
        a,b,c=st.columns(3)
        a.metric("Day-ahead price","€936.28/MWh")
        b.metric("Wind + solar","1.4 GWh")
        c.metric("Electricity demand","66.8 GWh")
        st.caption("12 December 2024, 17:00–18:00 CET. Published SMARD observations, not live retrieval or actual asset data. [Official market review](https://www.smard.de/page/en/topic-article/213922/215704/evaluation-of-last-year)")
    if p:
        st.markdown("#### Portfolio stress analysis")
        a,b,c,d=st.columns(4)
        a.metric("Baseline gross revenue",f"€{p['baseline_eur']:,.0f}")
        b.metric("Stressed gross revenue",f"€{p['stress_eur']:,.0f}")
        c.metric("Revenue difference",f"€{p['delta_eur']:,.0f}")
        d.metric("Installed capacity",f"{sum(a['mw'] for a in p['assets']):,.0f} MW")
        frame=pd.DataFrame(p["assets"])
        chart=frame.melt(id_vars=["name"],value_vars=["baseline_eur","stress_eur"],var_name="Scenario",value_name="Gross revenue (EUR)")
        chart["Scenario"]=chart["Scenario"].map({"baseline_eur":"Baseline","stress_eur":"Stress"})
        st.altair_chart(alt.Chart(chart).mark_bar(cornerRadiusEnd=3).encode(x=alt.X("Gross revenue (EUR):Q"),y=alt.Y("name:N",title=None),yOffset="Scenario:N",color=alt.Color("Scenario:N",scale=alt.Scale(domain=["Baseline","Stress"],range=["#7896b8","#27c0ae"])),tooltip=["name","Scenario",alt.Tooltip("Gross revenue (EUR):Q",format=",.2f")]).properties(height=210),use_container_width=True)
        st.markdown("#### Price and wind sensitivity")
        st.caption("How the portfolio's gross revenue changes with electricity price and retained wind output. Other assumptions are fixed.")
        sens=pd.DataFrame(sensitivity(p["inputs"]))
        current=sens[sens["Selected curve"]]
        alternatives=sens[~sens["Selected curve"]]
        point=current[current["Price (EUR/MWh)"]==p["inputs"]["stress_price"]]
        x=alt.X("Price (EUR/MWh):Q",title="Electricity price · EUR/MWh",scale=alt.Scale(domain=[-50,500]),axis=alt.Axis(grid=False,tickCount=7,labelPadding=8))
        y=alt.Y("Revenue difference (EUR):Q",title="Gross revenue difference · EUR",axis=alt.Axis(format="~s",grid=True,tickCount=5,labelPadding=8))
        hover=alt.selection_point(name="price_hover",nearest=True,on="pointerover",fields=["Price (EUR/MWh)"],empty=False,clear="pointerout")
        guides=alt.Chart(alternatives).mark_line(strokeWidth=1.4,opacity=.60,strokeDash=[4,4]).encode(x=x,y=y,color=alt.Color("Wind scenario:N",title="Other wind scenarios",scale=alt.Scale(range=["#657c98","#8ba2bd","#a5b9cd","#59728b","#c5d0dc"])),detail="Wind scenario:N",order="Price (EUR/MWh):Q")
        focus=alt.Chart(current).mark_line(color="#62d3c6",strokeWidth=3.2,strokeCap="round").encode(x=x,y=y,order="Price (EUR/MWh):Q")
        zero=alt.Chart(pd.DataFrame({"zero":[0]})).mark_rule(color="#8b9bad",strokeDash=[3,4],opacity=.7).encode(y="zero:Q")
        marker=alt.Chart(point).mark_point(filled=True,size=140,color="#62d3c6",stroke="#0e1726",strokeWidth=2).encode(x=x,y=y,tooltip=[alt.Tooltip("Price (EUR/MWh):Q",format=",.0f"),alt.Tooltip("Wind output retained (%):Q",format=".0f"),alt.Tooltip("Revenue difference (EUR):Q",format=",.2f")])
        guide=alt.Chart(point).mark_rule(color="#62d3c6",opacity=.35,strokeDash=[3,5]).encode(x=x)
        hover_points=alt.Chart(current).mark_point(opacity=0).encode(x=x,y=y,tooltip=[alt.Tooltip("Price (EUR/MWh):Q",format=",.0f"),alt.Tooltip("Wind output retained (%):Q",format=".0f"),alt.Tooltip("Revenue difference (EUR):Q",format=",.2f")]).add_params(hover)
        hover_rule=alt.Chart(current).mark_rule(color="#a7bbcf",opacity=.45).encode(x=x).transform_filter(hover)
        plot=alt.layer(zero,guides,guide,focus,marker,hover_points,hover_rule).properties(height=290).configure_view(stroke=None).configure_axis(gridColor="#30415a",gridOpacity=.3,domain=False,tickSize=0,labelFontSize=11,titleFontSize=12,titlePadding=14).configure_legend(orient="bottom",titleFontSize=11,labelFontSize=11,symbolType="stroke")
        st.altair_chart(plot,use_container_width=True)
        st.caption(f"Teal line: selected wind output ({p['inputs']['wind_factor']:.0%}). Dot: current scenario at EUR {p['inputs']['stress_price']:,.0f}/MWh. The dashed horizontal line marks unchanged gross revenue. No probabilities assigned.")
        with st.expander("Asset assumptions and detailed calculations"):
            st.dataframe(frame,hide_index=True,use_container_width=True)
            st.json(p["inputs"])
        st.caption(p["limitation"])
    else:
        st.info("This research question does not require a financial stress calculation.")
    st.markdown("#### Research finding")
    if r["claims"]:
        for c in r["claims"]:
            st.write("**"+c["citation"]+"** — "+c["text"])
    else:
        st.warning(r["answer"])
with tabs[1]:
    st.markdown("#### Executed workflow")
    st.caption("Actual LangGraph tool execution for the current report, not an animation or a prewritten trace.")
    st.write("**01 · Plan** — "+r["planner"])
    for i,t in enumerate(r["trace"],2):
        with st.container(border=True):
            st.write(f"**{i:02d} · {t['tool'].replace('_',' ').title()}**")
            st.caption(t["status"])
    st.write("**Final · Human review required**")
    if r.get("llm_draft"):
        st.markdown("#### Live model-generated synthesis")
        st.warning("Citation IDs checked; semantic accuracy and applicability require human review.")
        for statement in r["llm_draft"]:
            st.text(statement["text"])
            st.caption("Evidence: "+", ".join(statement["citations"]))
    st.markdown("#### Retrieved sources")
    for c in r["claims"]:
        with st.container(border=True):
            st.markdown("**"+c["citation"]+"** · "+c["locator"])
            st.write(c["text"])
            st.caption("Source excerpt: "+c["quote"])
            st.markdown("[Open official source]("+c["url"]+")")
    if not r["claims"]:
        st.warning("No supported evidence retrieved. Research export is disabled.")
    st.caption("Report fingerprint: "+saved["report_hash"])
with tabs[2]:
    st.markdown("#### Research approval")
    st.caption("Demonstration of a human-in-the-loop gate, not an institutional approval system. No account, personal data or persistent storage.")
    if not saved["review"]:
        with st.form("review_"+r["id"]):
            checks=[st.checkbox("I reviewed the relevance of the cited evidence"),st.checkbox("I reviewed the synthetic assumptions or confirmed they are not applicable"),st.checkbox("I understand the limitations and that this is not investment or legal advice")]
            decision=st.radio("Decision",["Approve for research","Reject"],horizontal=True)
            submit=st.form_submit_button("Record review",type="primary")
        if submit:
            try:
                st.session_state.workspace=review(saved,"approved_for_research" if decision=="Approve for research" else "rejected",checks)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        st.caption("Export locked until an eligible report is approved.")
    elif saved["review"]["decision"]=="approved_for_research":
        st.success("Approved for research only")
        st.write(saved["review"]["time"])
        a,b=st.columns(2)
        a.download_button("Download research brief",export(saved),"aether-investment-brief.md","text/markdown")
        b.download_button("Download audit JSON",json.dumps(saved,indent=2,ensure_ascii=False),"aether-audit.json","application/json")
    else:
        st.error("Rejected — export remains locked.")
    st.caption("Run a new investigation to create a new pending-review report.")
with tabs[3]:
    st.markdown("#### Live synthesis (controlled access)")
    if live_enabled:
        st.caption("One bounded API request using only the current fixed scenario and public source excerpts. No private research inputs. Provider charges or quotas may apply.")
        if not saved["review"] and r["claims"] and not r.get("llm_draft"):
            with st.form("live_generation"):
                code=st.text_input("Authorized access code",type="password")
                generate=st.form_submit_button("Generate live cited synthesis")
            if generate:
                if not authorize(code,config["AETHER_LIVE_CODE"]):
                    st.error("Access not authorized.")
                else:
                    try:
                        st.session_state.workspace=synthesize(saved,config["AETHER_GROQ_KEY"],config["AETHER_GROQ_MODEL"],shared_budget())
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
        elif r.get("llm_draft"):
            st.success("Live synthesis generated. See Evidence & agent trace and review before export.")
        else:
            st.caption("Run a new supported investigation before requesting synthesis.")
    else:
        st.caption("Live cloud synthesis is disabled until the owner configures credentials and an access code. The public research tools remain available without a key.")
    st.markdown("#### Verified generative AI example")
    case=json.loads((Path(__file__).resolve().parent/"data/verified_case.json").read_text(encoding="utf-8"))
    st.info("Recorded output from actual CI inference, not a live LLM response in this hosted application.")
    st.write(case["question"])
    st.write(case["answer"])
    st.markdown("[AI-14 — Article 14 source]("+case["source"]+")")
    st.write("**Abstention test:** "+case["out_of_domain"]["question"])
    st.write("Insufficient evidence; no generated draft.")
    st.markdown("[Inspect model test and artifacts]("+case["workflow"]+")")
    st.caption(case["note"])
    st.write("**Full local version:** optional Qwen/Ollama generation, BGE hybrid retrieval, full legal ingestion and historical live market tools. The public default uses curated evidence and scenario tools without external inference. Optional controlled cloud synthesis requires owner configuration.")
st.divider()
st.caption("Independent research prototype · Synthetic asset scenarios · No investment advice, legal advice, or compliance certification.")
