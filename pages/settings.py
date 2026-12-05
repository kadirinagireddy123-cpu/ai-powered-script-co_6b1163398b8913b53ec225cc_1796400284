"""Settings page: upload a new script JSON, re-index Qdrant, and check API key status."""

import os

import streamlit as st
from dotenv import load_dotenv

from components.state import SAMPLE_SCRIPT_PATH, _load_scenes_fast, init_session_state, reindex_new_script
from rag_engine.logger import get_logger

logger = get_logger(__name__)
init_session_state()

st.markdown("## Settings & Script Upload")
st.caption("Upload a custom script JSON to validate and re-index into the local Qdrant vector store.")

load_dotenv(override=False)
api_key = os.getenv("GEMINI_API_KEY", "").strip()
multi_keys = [k.strip() for k in os.getenv("GEMINI_API_KEYS", "").split(",") if k.strip()]
total_keys = len({k for k in ([api_key] + multi_keys) if k and k != "your_gemini_api_key_here"})
if total_keys > 0:
    st.success(f"Configured **{total_keys}** Gemini API key(s) in `.env` (with automatic fallback).")
else:
    st.warning("`GEMINI_API_KEY` is missing or still set to placeholder. Add your key to `.env` before running queries.")

st.markdown("### Upload New Script (JSON, PDF, Word, TXT)")
uploaded_file = st.file_uploader(
    "Choose a script file (JSON, PDF, Word .docx, TXT, MD, Fountain)",
    type=None,
    help="Upload a script in JSON, PDF, Word (.docx), or plain text format.",
)

if uploaded_file is not None:
    try:
        from rag_engine.document_parser import parse_uploaded_script

        raw_bytes = uploaded_file.getvalue()
        validated_scenes = parse_uploaded_script(raw_bytes, uploaded_file.name)
        episodes = len({s.episode for s in validated_scenes})
        chars = len({c for s in validated_scenes for c in s.characters})
        st.info(
            f"Validated **{uploaded_file.name}**: {len(validated_scenes)} scenes, "
            f"{episodes} episode(s), {chars} character(s)."
        )
        if st.button("Re-index Uploaded Script", type="primary"):
            with st.spinner("Embedding scenes and re-indexing Qdrant collection..."):
                _, count = reindex_new_script(validated_scenes, uploaded_file.name)
            st.success(f"Successfully indexed {count} scenes from `{uploaded_file.name}`!")
    except ValueError as exc:
        st.error(f"Script validation error: {exc}")
    except Exception as exc:
        logger.exception("Error uploading/reindexing script: %s", exc)
        st.error(f"Failed to process script: {exc}")

st.divider()
st.markdown("### Reset to Sample Script")
if st.button("Load & Re-index Sample Script"):
    with st.spinner("Re-indexing sample_script.json..."):
        sample_scenes = _load_scenes_fast(SAMPLE_SCRIPT_PATH)
        _, count = reindex_new_script(sample_scenes, "sample_script.json")
    st.success(f"Reset and indexed {count} scenes from `sample_script.json`.")
