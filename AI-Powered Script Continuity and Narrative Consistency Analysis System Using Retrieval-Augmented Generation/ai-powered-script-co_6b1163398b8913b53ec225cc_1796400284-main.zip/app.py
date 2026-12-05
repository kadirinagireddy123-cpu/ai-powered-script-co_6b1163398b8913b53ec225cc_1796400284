"""Main entry point for Script Consistency Checker AI."""

import streamlit as st

st.set_page_config(
    page_title="Script Consistency Checker AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

from components.state import init_session_state
from components.styles import inject_global_css

inject_global_css()
init_session_state()

home_page = st.Page("pages/home.py", title="Home", icon="🏠", default=True)
analyze_page = st.Page("pages/analyze.py", title="Analyze", icon="🔍")
explorer_page = st.Page("pages/explorer.py", title="Script Metadata Explorer", icon="📑")
analytics_page = st.Page("pages/analytics.py", title="Analytics", icon="📊")
settings_page = st.Page("pages/settings.py", title="Settings", icon="⚙️")

nav_param = st.query_params.get("nav")
if nav_param == "analyze":
    st.query_params.clear()
    st.switch_page(analyze_page)
elif nav_param == "explore":
    st.query_params.clear()
    st.switch_page(explorer_page)

with st.sidebar:
    st.markdown("## 🎬 Script Checker AI")
    st.caption(f"Active: `{st.session_state.get('script_name', 'sample_script.json')}`")

pg = st.navigation([home_page, analyze_page, explorer_page, analytics_page, settings_page])
pg.run()
