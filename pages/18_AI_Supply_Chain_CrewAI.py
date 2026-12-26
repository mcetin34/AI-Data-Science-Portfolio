import asyncio
from pathlib import Path
import streamlit as st

st.set_page_config(page_title="AI Supply Chain Analyst", page_icon="🤖", layout="wide")
st.title("AI Supply Chain Analyst with CrewAI")
st.caption("Data analysis · Risk assessment · Business recommendations")
data_dir = Path(__file__).resolve().parents[1] / "data"
summary = (data_dir / "crewai_analysis_summary.txt").read_text(encoding="utf-8")
report = (data_dir / "crewai_original_report.md").read_text(encoding="utf-8")
a,b,c = st.columns(3)
a.metric("Sample records", 100)
b.metric("Sequential agents", 3)
c.metric("Units sold", "46,099")
cols = st.columns(3)
for col, title, desc in zip(cols, ["1. Data Analyst", "2. Risk Analyst", "3. Business Consultant"], ["Interprets Pandas summaries", "Identifies potential risks", "Proposes actions"]):
    with col:
        st.subheader(title)
        st.write(desc)
with st.expander("Source evidence", expanded=False):
    st.code(summary, language="text")
st.subheader("Verified findings")
st.markdown("- SKU68 has zero stock.\n- Skincare leads revenue and sales.\n- Supplier 1 has the lowest average lead time (14.78) and defect rate (1.80).\n- 36 inspection records failed; 41 are pending.\n- Road is the fastest mode on average (4.72); Sea has the lowest average shipping cost (4.97).")
saved, live = st.tabs(["Original Colab report", "Run agents"])
with saved:
    st.warning("Archived AI output: incomplete and contains factual errors (cost units, lead time, fastest transport, estimated defects). Do not use for operational decisions.")
    st.markdown(report)
with live:
    st.info("Optional live run. Requires CrewAI and your OpenRouter key. Only the sample aggregates above are sent to OpenRouter; the free router consumes your quota. Output requires verification.")
    key = st.text_input("OpenRouter API key", type="password", key="crew18_key")
    consent = st.checkbox("Send sample evidence to OpenRouter and use my API quota")
    if st.button("Run three agents", disabled=not (key and consent)):
        st.session_state.pop("crew18_report", None)
        try:
            from agent_workflows.supply_chain_crew import run_crew
            with st.spinner("Running agents sequentially..."):
                st.session_state["crew18_report"] = asyncio.run(run_crew(key, summary))
        except ImportError:
            st.error("CrewAI is not installed. Install the optional requirements file.")
        except Exception:
            st.error("Agent execution failed. Check key access, free quota and model availability. No detailed exception is displayed.")
    if "crew18_report" in st.session_state:
        st.warning("AI-generated report — verify against the source evidence.")
        st.markdown(st.session_state["crew18_report"])
        st.download_button("Download report", st.session_state["crew18_report"], "supply_chain_ai_report.md")
