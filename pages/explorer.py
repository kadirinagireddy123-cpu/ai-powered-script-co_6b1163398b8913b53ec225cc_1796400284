"""Script Metadata Explorer page: filterable table and scene inspector."""

import pandas as pd
import streamlit as st

from components.state import init_session_state

init_session_state()

st.markdown("## Script Metadata Explorer")
st.caption(f"Browse and filter all scenes in `{st.session_state['script_name']}`.")

scenes = st.session_state["scenes"]

episodes = sorted({s.episode for s in scenes})
scene_nums = sorted({s.scene for s in scenes})
timeline_days = sorted({s.timeline_day for s in scenes})
locations = sorted({s.location for s in scenes})
characters = sorted({c for s in scenes for c in s.characters})

f1, f2, f3, f4, f5 = st.columns(5)
with f1:
    sel_episodes = st.multiselect("Episode", options=episodes, default=[])
with f2:
    sel_scenes = st.multiselect("Scene", options=scene_nums, default=[])
with f3:
    sel_characters = st.multiselect("Character", options=characters, default=[])
with f4:
    sel_locations = st.multiselect("Location", options=locations, default=[])
with f5:
    sel_days = st.multiselect("Timeline Day", options=timeline_days, default=[])

filtered = []
for s in scenes:
    if sel_episodes and s.episode not in sel_episodes:
        continue
    if sel_scenes and s.scene not in sel_scenes:
        continue
    if sel_characters and not any(c in s.characters for c in sel_characters):
        continue
    if sel_locations and s.location not in sel_locations:
        continue
    if sel_days and s.timeline_day not in sel_days:
        continue
    filtered.append(s)

st.markdown(f"Showing **{len(filtered)}** of **{len(scenes)}** scenes.")

if filtered:
    df = pd.DataFrame(
        [
            {
                "Episode": s.episode,
                "Scene": s.scene,
                "Timeline Day": s.timeline_day,
                "Location": s.location,
                "Characters": ", ".join(s.characters),
                "Dialogue": s.dialogue,
                "Description": s.description,
            }
            for s in filtered
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)
else:
    st.info("No scenes match the selected filters.")
