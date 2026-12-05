"""Analytics page: Plotly charts of contradictions by severity, type, and episode."""

from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st

from components.state import init_session_state

init_session_state()

st.markdown("## Continuity Analytics")
st.caption("Visual breakdown of detected contradictions across your analysis session.")

history = st.session_state.get("query_history", [])
all_contradictions = []
for entry in history:
    for item in entry["report"].contradictions:
        all_contradictions.append(item)

if not all_contradictions:
    st.info(
        "No contradictions have been logged in this session yet. "
        "Run queries on the **Analyze** page to populate the charts."
    )
    if st.button("Go to Analyze", type="primary"):
        st.switch_page("pages/analyze.py")
else:
    sev_counts = Counter(c.severity for c in all_contradictions)
    type_counts = Counter(c.type for c in all_contradictions)
    ep_counts = Counter(
        ref.episode for c in all_contradictions for ref in c.related_scenes
    )

    c1, c2 = st.columns(2)

    with c1:
        sev_df = pd.DataFrame(
            [
                {"Severity": k.capitalize(), "Count": sev_counts.get(k, 0)}
                for k in ["low", "medium", "high"]
            ]
        )
        fig_sev = px.bar(
            sev_df,
            x="Severity",
            y="Count",
            color="Severity",
            title="Contradictions by Severity",
            color_discrete_map={"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"},
            template="plotly_dark",
        )
        fig_sev.update_layout(
            paper_bgcolor="rgba(19,27,51,0.5)",
            plot_bgcolor="rgba(11,16,32,0.4)",
            showlegend=False,
        )
        st.plotly_chart(fig_sev, use_container_width=True)

    with c2:
        type_df = pd.DataFrame(
            [{"Type": k.capitalize(), "Count": v} for k, v in type_counts.items()]
        )
        fig_type = px.pie(
            type_df,
            names="Type",
            values="Count",
            title="Contradictions by Type",
            hole=0.45,
            color_discrete_sequence=["#6366F1", "#22D3EE", "#F59E0B", "#EF4444", "#10B981"],
            template="plotly_dark",
        )
        fig_type.update_layout(paper_bgcolor="rgba(19,27,51,0.5)")
        st.plotly_chart(fig_type, use_container_width=True)

    if ep_counts:
        ep_df = pd.DataFrame(
            [{"Episode": f"Episode {ep}", "Mentions": cnt} for ep, cnt in sorted(ep_counts.items())]
        )
        fig_ep = px.bar(
            ep_df,
            x="Episode",
            y="Mentions",
            title="Contradiction Scene Citations by Episode",
            color_discrete_sequence=["#6366F1"],
            template="plotly_dark",
        )
        fig_ep.update_layout(
            paper_bgcolor="rgba(19,27,51,0.5)",
            plot_bgcolor="rgba(11,16,32,0.4)",
        )
        st.plotly_chart(fig_ep, use_container_width=True)
