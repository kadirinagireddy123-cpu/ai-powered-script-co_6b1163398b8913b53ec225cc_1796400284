"""Analyze page: query input, example chips, contradiction cards, retrieved scenes, and history."""

import html
import json
import time
from datetime import datetime

import streamlit as st

from components.state import get_or_create_vector_index, init_session_state
from components.styles import SEVERITY_COLORS
from rag_engine.logger import get_logger

logger = get_logger(__name__)
init_session_state()

EXAMPLE_QUERIES = [
    "Any contradictions involving Rahul?",
    "Check timeline inconsistencies",
    "Any object continuity errors with the pocket watch or flash drive?",
    "Check Maya's dialogue for contradictions",
    "Any location or travel inconsistencies involving Vikram?",
]

st.markdown("## Analyze Script Continuity")
st.caption("Ask a question in plain English. The RAG engine retrieves the top 5 scenes and audits them with Gemini 2.5 Flash.")

if "analyze_query_input" not in st.session_state:
    st.session_state["analyze_query_input"] = ""

st.markdown("**Try an example query:**")
chip_cols = st.columns(len(EXAMPLE_QUERIES))
for idx, example in enumerate(EXAMPLE_QUERIES):
    if chip_cols[idx].button(example, key=f"chip_{idx}", use_container_width=True):
        st.session_state["analyze_query_input"] = example

with st.form("analyze_form", clear_on_submit=False):
    query_text = st.text_input(
        "Continuity Question",
        key="analyze_query_input",
        placeholder="e.g., Check timeline inconsistencies or Any contradictions involving Rahul?",
    )
    submitted = st.form_submit_button("Analyze", type="primary", use_container_width=False)

if submitted:
    if not query_text or not query_text.strip():
        st.warning("Please enter a question before clicking Analyze.")
    else:
        with st.spinner("Retrieving top 5 scenes and analyzing continuity with Gemini 2.5 Flash..."):
            try:
                from rag_engine.query_engine import QueryEngineError, analyze_consistency

                t0 = time.perf_counter()
                vector_index = get_or_create_vector_index()
                report, retrieved_scenes = analyze_consistency(
                    index=vector_index,
                    query=query_text.strip(),
                    top_k=5,
                )
                elapsed = round(time.perf_counter() - t0, 2)
                entry = {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "elapsed_seconds": elapsed,
                    "query": query_text.strip(),
                    "report": report,
                    "retrieved_scenes": retrieved_scenes,
                }
                st.session_state["last_result"] = entry
                st.session_state["query_history"].insert(0, entry)
            except Exception as exc:
                if exc.__class__.__name__ == "QueryEngineError":
                    st.error(str(exc))
                else:
                    logger.exception("Unexpected error during consistency analysis: %s", exc)
                    st.error(f"An unexpected error occurred: {exc}")

result = st.session_state.get("last_result")
if result:
    report = result["report"]
    retrieved_scenes = result["retrieved_scenes"]

    header_col1, header_col2 = st.columns([3, 1])
    with header_col1:
        elapsed_label = f" ({result['elapsed_seconds']}s)" if "elapsed_seconds" in result else ""
        if report.contradiction_found and report.contradictions:
            st.markdown(
                f"### Found {len(report.contradictions)} Contradiction(s){elapsed_label}"
            )
        else:
            st.success(f"No contradictions detected in the retrieved scenes for this query.{elapsed_label}")

    with header_col2:
        st.download_button(
            label="Download JSON",
            data=json.dumps(report.model_dump(), indent=2),
            file_name="consistency_report.json",
            mime="application/json",
            use_container_width=True,
        )

    for idx, item in enumerate(report.contradictions, start=1):
        sev = SEVERITY_COLORS.get(item.severity, SEVERITY_COLORS["medium"])
        conf_pct = int(round(item.confidence_score * 100))
        scene_chips_html = "".join(
            f'<span class="scene-chip">Ep {ref.episode} · Sc {ref.scene}</span>'
            for ref in item.related_scenes
        )
        explanation_safe = html.escape(item.explanation)
        fix_safe = html.escape(item.suggested_fix)
        type_safe = html.escape(item.type)

        st.markdown(
            f"""
            <div class="glass-card">
                <div class="badge-row">
                    <span class="type-tag">{type_safe}</span>
                    <span class="severity-badge" style="background:{sev['bg']}; border:1px solid {sev['border']}; color:{sev['text']};">
                        {sev['label']} Severity
                    </span>
                    <span style="margin-left:auto; font-size:12px; color:#94A3B8; font-weight:600;">
                        Confidence: {conf_pct}%
                    </span>
                </div>
                <div style="font-size:15px; color:#F1F5F9; line-height:1.6; margin-bottom:10px;">
                    {explanation_safe}
                </div>
                <div style="margin-bottom:8px;">
                    <span style="font-size:12px; color:#94A3B8; font-weight:600; margin-right:6px;">Related Scenes:</span>
                    {scene_chips_html}
                </div>
                <div class="fix-box">
                    <strong>Suggested Fix:</strong> {fix_safe}
                </div>
                <div class="confidence-track">
                    <div class="confidence-fill" style="width:{conf_pct}%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander(f"Retrieved Scenes (Top {len(retrieved_scenes)})", expanded=False):
        if not retrieved_scenes:
            st.info("No scenes were retrieved.")
        for s in retrieved_scenes:
            chars = ", ".join(s.characters) if s.characters else "None"
            st.markdown(
                f"**Episode {s.episode}, Scene {s.scene}** | Timeline Day {s.timeline_day} | "
                f"`{s.location}` | Similarity: `{s.score:.3f}`"
            )
            st.markdown(f"- **Characters:** {chars}")
            st.markdown(f"- **Description:** {s.description}")
            st.markdown(f"- **Dialogue:** {s.dialogue}")
            st.divider()

history = st.session_state.get("query_history", [])
if history:
    with st.expander(f"Query History ({len(history)})", expanded=False):
        for i, h in enumerate(history):
            rep = h["report"]
            count = len(rep.contradictions)
            st.markdown(
                f"**[{h['timestamp']}]** `{h['query']}` — **{count}** contradiction(s) found"
            )
            if st.button("Load this report", key=f"hist_{i}"):
                st.session_state["last_result"] = h
                st.rerun()
