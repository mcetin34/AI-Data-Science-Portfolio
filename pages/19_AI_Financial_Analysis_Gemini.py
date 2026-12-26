from pathlib import Path
import streamlit as st

st.set_page_config(page_title="AI Financial Analysis with Gemini", page_icon="🤖", layout="wide")
st.title("AI Financial Analysis with Gemini")
st.caption("Historical data: 2013–2018 · Sequential Python LLM workflow")
st.warning("Educational historical analysis only. No investment recommendations. AI reports require human review.")
data_dir = Path(__file__).resolve().parents[1] / "data"
summary = (data_dir / "gemini_financial_summary.txt").read_text(encoding="utf-8")
a,b,c=st.columns(3)
a.metric("Selected stocks", 3)
b.metric("Historical records", "3,777")
c.metric("Expert roles", 3)
for col,title,desc in zip(st.columns(3),["1. Financial Analyst","2. Risk Analyst","3. Financial Report Analyst"],["Interprets historical price returns","Assesses volatility and correlations","Consolidates and cross-checks both reports"]):
    with col:
        st.subheader(title)
        st.write(desc)
with st.expander("Pandas source evidence"):
    st.code(summary,language="text")
archive, live=st.tabs(["Original Colab reports","Run workflow"])
with archive:
    st.info("Saved model outputs from the original successful run; no API key required.")
    for label,key in [("Financial analysis","financial"),("Risk analysis","risk"),("Final report","final")]:
        with st.expander(label,expanded=key=="final"):
            st.markdown((data_dir/f"gemini_{key}_report.md").read_text(encoding="utf-8"))
with live:
    st.info("Optional live run: three sequential Gemini calls using only the historical aggregates; your personal API quota is used.")
    key=st.text_input("Gemini API key",type="password",key="gemini19_key")
    consent=st.checkbox("Send sample aggregates to Gemini and use my API quota")
    if st.button("Run three roles",disabled=not(key and consent)):
        st.session_state.pop("gemini19_reports",None)
        try:
            from google import genai
            from agent_workflows.gemini_finance import run_workflow
            with st.spinner("Running the three roles sequentially..."):
                with genai.Client(api_key=key) as client:
                    st.session_state["gemini19_reports"]=run_workflow(client,summary)
        except ImportError:
            st.error("Install google-genai from the optional requirements file.")
        except Exception:
            st.error("Workflow failed. Check model access, key and quota. Detailed errors are not displayed.")
    if "gemini19_reports" in st.session_state:
        st.warning("Generated results — verify against the source evidence.")
        reports=st.session_state["gemini19_reports"]
        for label,key in [("Financial analysis","financial"),("Risk analysis","risk"),("Final report","final")]:
            with st.expander(label,expanded=key=="final"):
                st.markdown(reports[key])
        st.download_button("Download final report",reports["final"],"gemini_financial_report.md")
