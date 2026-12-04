"""Script validation, embedding, and Qdrant indexing via LlamaIndex."""

import json
from pathlib import Path
from typing import Any, List, Optional, Tuple

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from pydantic import ValidationError
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from rag_engine.logger import get_logger
from rag_engine.schemas import ScriptScene

logger = get_logger(__name__)

DEFAULT_QDRANT_PATH = str(Path(__file__).resolve().parent.parent / "qdrant_db")
DEFAULT_COLLECTION_NAME = "script_scenes"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384


def load_and_validate_script(script_source: Any) -> List[ScriptScene]:
    """Load script JSON from a file path, JSON string, or parsed list, and validate each scene."""
    try:
        if isinstance(script_source, (str, Path)):
            path = Path(script_source)
            if path.exists() and path.is_file():
                raw_data = json.loads(path.read_text(encoding="utf-8"))
            elif isinstance(script_source, str):
                raw_data = json.loads(script_source)
            else:
                raise FileNotFoundError(f"Script file not found: {script_source}")
        elif isinstance(script_source, bytes):
            raw_data = json.loads(script_source.decode("utf-8"))
        else:
            raw_data = script_source
    except json.JSONDecodeError as exc:
        logger.error("Invalid JSON in script input: %s", exc)
        raise ValueError(f"Invalid JSON format: {exc}") from exc

    if isinstance(raw_data, dict) and "scenes" in raw_data:
        raw_data = raw_data["scenes"]

    if not isinstance(raw_data, list) or len(raw_data) == 0:
        raise ValueError("Script JSON must be a non-empty list of scene objects.")

    validated_scenes: List[ScriptScene] = []
    for idx, item in enumerate(raw_data):
        try:
            scene_obj = ScriptScene.model_validate(item)
            validated_scenes.append(scene_obj)
        except ValidationError as exc:
            logger.error("Scene validation failed at index %d: %s", idx, exc)
            raise ValueError(f"Scene at index {idx} failed validation: {exc}") from exc

    return validated_scenes


def get_embedding_model() -> HuggingFaceEmbedding:
    """Load HuggingFace BAAI/bge-small-en-v1.5 embedding model (384-dim)."""
    logger.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
    try:
        return HuggingFaceEmbedding(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"local_files_only": True},
        )
    except Exception:
        return HuggingFaceEmbedding(model_name=EMBEDDING_MODEL_NAME)


def get_qdrant_client(qdrant_path: str = DEFAULT_QDRANT_PATH) -> QdrantClient:
    """Create a local persistent QdrantClient."""
    Path(qdrant_path).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=qdrant_path)


def collection_exists_and_populated(
    client: QdrantClient, collection_name: str = DEFAULT_COLLECTION_NAME
) -> bool:
    """Return True if the Qdrant collection exists and contains at least one point."""
    try:
        if not client.collection_exists(collection_name):
            return False
        info = client.get_collection(collection_name)
        return (info.points_count or 0) > 0
    except (UnexpectedResponse, Exception) as exc:
        logger.warning("Error checking Qdrant collection '%s': %s", collection_name, exc)
        return False


def scene_to_document(scene: ScriptScene) -> Document:
    """Convert a validated ScriptScene into a LlamaIndex Document with rich metadata."""
    characters_str = ", ".join(scene.characters) if scene.characters else "None"
    text = (
        f"Episode {scene.episode}, Scene {scene.scene} | "
        f"Timeline Day {scene.timeline_day} | "
        f"Location: {scene.location}\n"
        f"Characters: {characters_str}\n"
        f"Description: {scene.description}\n"
        f"Dialogue: {scene.dialogue}"
    )
    metadata = {
        "episode": scene.episode,
        "scene": scene.scene,
        "timeline_day": scene.timeline_day,
        "location": scene.location,
        "characters": scene.characters,
        "dialogue": scene.dialogue,
        "description": scene.description,
    }
    return Document(
        text=text,
        metadata=metadata,
        doc_id=f"ep{scene.episode}_sc{scene.scene}",
    )


def build_or_load_index(
    scenes: Optional[List[ScriptScene]] = None,
    client: Optional[QdrantClient] = None,
    embed_model: Optional[HuggingFaceEmbedding] = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    qdrant_path: str = DEFAULT_QDRANT_PATH,
    force_reindex: bool = False,
) -> Tuple[VectorStoreIndex, bool]:
    """Index validated scenes into Qdrant via LlamaIndex, or load existing collection.

    Returns (VectorStoreIndex, did_reindex).
    """
    qdrant_client = client or get_qdrant_client(qdrant_path)
    hf_embed = embed_model or get_embedding_model()
    vector_store = QdrantVectorStore(client=qdrant_client, collection_name=collection_name)

    already_indexed = collection_exists_and_populated(qdrant_client, collection_name)
    if already_indexed and not force_reindex:
        logger.info("Collection '%s' already exists; skipping re-indexing.", collection_name)
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=hf_embed,
        )
        return index, False

    if not scenes:
        raise ValueError("Cannot build index: no scenes provided and collection does not exist.")

    if force_reindex and qdrant_client.collection_exists(collection_name):
        logger.info("Force re-index requested; deleting collection '%s'.", collection_name)
        qdrant_client.delete_collection(collection_name)
        vector_store = QdrantVectorStore(client=qdrant_client, collection_name=collection_name)

    documents = [scene_to_document(s) for s in scenes]
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    logger.info("Indexing %d scenes into Qdrant collection '%s'.", len(documents), collection_name)
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=hf_embed,
        show_progress=False,
    )
    return index, True
