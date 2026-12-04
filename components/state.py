"""Cached resources and Streamlit session state management."""

import json
from pathlib import Path
from typing import TYPE_CHECKING, List, Tuple

import streamlit as st

from rag_engine.schemas import ScriptScene

if TYPE_CHECKING:
    from llama_index.core import VectorStoreIndex
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from qdrant_client import QdrantClient

SAMPLE_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_script.json"


def _load_scenes_fast(path: Path) -> List[ScriptScene]:
    """Load and validate script JSON without importing heavy ML/RAG libraries."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "scenes" in raw:
        raw = raw["scenes"]
    return [ScriptScene.model_validate(item) for item in raw]


@st.cache_resource(show_spinner="Loading BAAI/bge-small-en-v1.5 embedding model...")
def get_cached_embed_model() -> "HuggingFaceEmbedding":
    """Cache the HuggingFace embedding model across Streamlit reruns."""
    from rag_engine.indexer import get_embedding_model

    return get_embedding_model()


@st.cache_resource(show_spinner="Connecting to local Qdrant vector store...")
def get_cached_qdrant_client() -> "QdrantClient":
    """Cache the persistent local Qdrant client across Streamlit reruns."""
    from rag_engine.indexer import DEFAULT_QDRANT_PATH, get_qdrant_client

    return get_qdrant_client(DEFAULT_QDRANT_PATH)


def init_session_state() -> None:
    """Initialize lightweight session state without blocking initial UI render."""
    if "scenes" not in st.session_state:
        st.session_state["scenes"] = _load_scenes_fast(SAMPLE_SCRIPT_PATH)

    if "script_name" not in st.session_state:
        st.session_state["script_name"] = "sample_script.json"

    if "query_history" not in st.session_state:
        st.session_state["query_history"] = []

    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None


def get_or_create_vector_index() -> "VectorStoreIndex":
    """Lazily load or build the Qdrant VectorStoreIndex when needed for querying."""
    if "vector_index" not in st.session_state:
        from rag_engine.indexer import DEFAULT_COLLECTION_NAME, build_or_load_index

        embed_model = get_cached_embed_model()
        qdrant_client = get_cached_qdrant_client()
        index, _ = build_or_load_index(
            scenes=st.session_state["scenes"],
            client=qdrant_client,
            embed_model=embed_model,
            collection_name=DEFAULT_COLLECTION_NAME,
            force_reindex=False,
        )
        st.session_state["vector_index"] = index
    return st.session_state["vector_index"]


def reindex_new_script(scenes: List[ScriptScene], script_name: str) -> Tuple["VectorStoreIndex", int]:
    """Replace the active script and force re-index into Qdrant."""
    from rag_engine.indexer import DEFAULT_COLLECTION_NAME, build_or_load_index

    embed_model = get_cached_embed_model()
    qdrant_client = get_cached_qdrant_client()
    index, _ = build_or_load_index(
        scenes=scenes,
        client=qdrant_client,
        embed_model=embed_model,
        collection_name=DEFAULT_COLLECTION_NAME,
        force_reindex=True,
    )
    st.session_state["scenes"] = scenes
    st.session_state["script_name"] = script_name
    st.session_state["vector_index"] = index
    st.session_state["last_result"] = None
    return index, len(scenes)
