# Architecture Overview

## RAG Pipeline

1. **Script Ingestion & Validation**: Any uploaded or sample script JSON is validated scene-by-scene using Pydantic (`ScriptScene`).
2. **Embedding & Vector Storage**: Validated scenes are converted into LlamaIndex `Document` objects with structured metadata (`episode`, `scene`, `timeline_day`, `location`, `characters`), embedded using `BAAI/bge-small-en-v1.5` (384-dim), and persisted in a local Qdrant vector store (`qdrant_db/`). Re-indexing is skipped automatically if the collection already exists.
3. **Semantic Retrieval**: Plain-English user queries are embedded and matched against Qdrant via LlamaIndex to retrieve the top 5 most relevant scenes.
4. **Grounded Continuity Analysis**: The top 5 scenes and user query are sent to **Gemini 2.5 Flash** with strict grounding instructions to cite only retrieved scenes and return structured JSON, validated by Pydantic (`ConsistencyReport`) with automatic single-retry on malformed output.

```mermaid
flowchart LR
    A[Script JSON] --> B[Pydantic Validator]
    B --> C[LlamaIndex Documents]
    C --> D[BAAI/bge-small-en-v1.5 384-dim]
    D --> E[(Qdrant Local Persistent DB)]

    F[Writer Query] --> D
    D --> G[Top-5 Scene Retriever]
    E --> G
    G --> H[Gemini 2.5 Flash]
    H --> I[Pydantic JSON Parser + Retry]
    I --> J[Streamlit UI & Analytics]
```
