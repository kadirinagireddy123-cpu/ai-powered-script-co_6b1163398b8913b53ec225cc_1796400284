"""Home page: 3D Hero, script statistics, and 4-step workflow strip."""

import streamlit as st

from components.hero_3d import render_hero_3d
from components.state import init_session_state

init_session_state()

render_hero_3d(height=560)

cta1, cta2, cta3, _ = st.columns([1.3, 1.3, 1.3, 2.1])
with cta1:
    if st.button("Analyze a script", type="primary", use_container_width=True):
        st.switch_page("pages/analyze.py")
with cta2:
    if st.button("Explore scenes", use_container_width=True):
        st.switch_page("pages/explorer.py")
with cta3:
    if st.button("Upload Script", use_container_width=True):
        st.switch_page("pages/settings.py")

scenes = st.session_state["scenes"]
unique_episodes = len({s.episode for s in scenes})
unique_characters = len({c for s in scenes for c in s.characters})
unique_locations = len({s.location for s in scenes})

st.markdown("### Active Script Overview")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">Total Scenes</div>
            <div class="stat-value">{len(scenes)}</div>
            <div class="stat-sub">Indexed in Qdrant</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">Characters</div>
            <div class="stat-value">{unique_characters}</div>
            <div class="stat-sub">Tracked across scenes</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">Episodes</div>
            <div class="stat-value">{unique_episodes}</div>
            <div class="stat-sub">Active: {st.session_state['script_name']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col4:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">Locations</div>
            <div class="stat-value">{unique_locations}</div>
            <div class="stat-sub">Unique settings</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("### How It Works")
s1, s2, s3, s4 = st.columns(4)

steps = [
    ("1", "Validate & Load", "Upload any script JSON. Each scene is schema-validated with Pydantic before indexing."),
    ("2", "Embed & Index", "Scenes are embedded with BAAI/bge-small-en-v1.5 (384-dim) and persisted locally in Qdrant."),
    ("3", "Retrieve Top 5", "Your plain-English question retrieves the 5 most relevant scenes via LlamaIndex."),
    ("4", "Detect Conflicts", "Gemini 2.5 Flash audits ONLY retrieved scenes and returns structured, cited JSON."),
]

for col, (num, title, desc) in zip([s1, s2, s3, s4], steps):
    with col:
        st.markdown(
            f"""
            <div class="step-card">
                <div class="step-num">{num}</div>
                <div class="step-title">{title}</div>
                <div class="step-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
