# Script Consistency Checker AI – AI-Powered Script Continuity & Narrative Consistency Analysis System

## Project Description

Script Consistency Checker AI is a web-based AI-powered script continuity and narrative consistency analysis system built using Retrieval-Augmented Generation (RAG). Designed for writers, script supervisors, and production teams, it transforms structured script JSON files into a searchable semantic index and detects continuity errors before production begins. Users can upload any script in JSON format, ask continuity questions in plain English (such as *"Check timeline inconsistencies"* or *"Any contradictions involving Rahul?"*), and receive structured, scene-cited contradiction reports.

The system is built using **Python** and **Streamlit** for the interactive web application, **LlamaIndex** for RAG orchestration, **Qdrant** (in local persistent mode) as the vector database, **HuggingFace `BAAI/bge-small-en-v1.5`** (384-dim) for semantic scene embeddings, and **Google Gemini** (`gemini-2.5-flash-lite` / `gemini-2.5-flash` with automatic key and model fallback) for grounded contradiction detection. All inputs and AI outputs are strictly validated using **Pydantic v2**, with markdown-fence stripping, single-retry recovery on malformed JSON, and file-based error logging.

The application includes five dedicated pages: a **Home** page with an interactive Three.js 3D film-reel hero and script statistics, an **Analyze** page with example query chips, severity-badged contradiction cards, confidence bars, retrieved-scene expanders, query history, and JSON export, a **Script Metadata Explorer** with multi-column filtering, an **Analytics** page powered by **Plotly** charts, and a **Settings** page for uploading and re-indexing custom scripts.

---

## Scenarios

- **Scenario 1: Script Upload & Schema Validation**  
  A writer opens the **Settings** page and uploads a script JSON file (either a list of scenes with `episode`, `scene`, `timeline_day`, `location`, `characters`, `dialogue`, and `description`, or a wrapped `{"series": ..., "scenes": [...]}` format). The system validates every scene using Pydantic, embeds each scene with `BAAI/bge-small-en-v1.5`, and persists the vectors and metadata in the local Qdrant collection.

- **Scenario 2: Detecting Character, Object, Dialogue & Timeline Contradictions**  
  A script supervisor opens the **Analyze** page, clicks an example query chip or types a plain-English question (e.g., *"Any contradictions involving Rahul's silver pocket watch?"*), and clicks **Analyze**. LlamaIndex retrieves the top 5 most relevant scenes from Qdrant in story order, and Gemini analyzes ONLY those retrieved scenes to return a structured JSON report citing exact episode and scene numbers, severity (`low`, `medium`, `high`), explanation, suggested fix, and confidence score.

- **Scenario 3: Inspecting Grounded Evidence & Exporting Reports**  
  After analysis completes, the writer reviews each contradiction card, expands **Retrieved Scenes (Top 5)** to verify the exact source dialogue and descriptions used by the AI, revisits earlier queries from **Query History**, and clicks **Download JSON** to export the validated report.

- **Scenario 4: Filtering Scenes in Script Metadata Explorer**  
  A continuity editor opens **Script Metadata Explorer** and filters the indexed scenes by **Episode**, **Scene**, **Character**, **Location**, and **Timeline Day** to inspect character appearances and timeline progression across the series.

- **Scenario 5: Visualizing Continuity Metrics in Analytics**  
  A producer opens the **Analytics** page to view interactive **Plotly** charts breaking down detected contradictions by **Severity** (Low, Medium, High), **Type** (Character, Object, Dialogue, Timeline, Storyline), and **Episode** citations.

---

## Technical Architecture

```mermaid
flowchart LR
    U[Writer / Script Supervisor] -->|Upload Script JSON| V[Pydantic Scene Validator]
    V -->|LlamaIndex Documents + Metadata| E[HuggingFace BAAI/bge-small-en-v1.5]
    E -->|384-dim Vectors| Q[(Qdrant Local Persistent Store)]

    U -->|Plain-English Query| R[LlamaIndex Top-5 Retriever]
    Q --> R
    R -->|Top 5 Scenes in Story Order| G[Gemini LLM + Strict Grounded Prompt]
    G -->|JSON Only| P[Pydantic Validator + 1x Retry]
    P --> UI[Streamlit Contradiction Cards & Plotly Analytics]
```

The Script Consistency Checker AI platform leverages a modular RAG architecture. **Streamlit** provides the multi-page dark-themed dashboard and hosts an interactive **Three.js r128** 3D hero component (with an animated CSS gradient fallback). **LlamaIndex** orchestrates document creation and top-5 semantic retrieval over **Qdrant** (local persistent mode), powered by 384-dimensional **HuggingFace `BAAI/bge-small-en-v1.5`** embeddings. **Google Gemini** evaluates only the retrieved scenes under strict citation rules and returns structured JSON validated by **Pydantic v2**, while **Plotly** renders session-wide continuity analytics.

---

## Pre-requisites

- **Python Programming Proficiency:** https://docs.python.org/3/
- **Streamlit Web Framework:** https://docs.streamlit.io/
- **LlamaIndex RAG Framework:** https://docs.llamaindex.ai/
- **Qdrant Vector Database:** https://qdrant.tech/documentation/
- **HuggingFace Sentence Transformers (`BAAI/bge-small-en-v1.5`):** https://huggingface.co/BAAI/bge-small-en-v1.5
- **Google Gemini API (`google-genai`):** https://ai.google.dev/gemini-api/docs
- **Pydantic v2 Data Validation:** https://docs.pydantic.dev/latest/
- **Version Control with Git:** https://git-scm.com/docs/git

---

## Project Workflow

### Activity 1: Requirement Analysis and Architecture
- **Activity 1.1:** Identify script continuity checking requirements and define the project scope, including script JSON ingestion, semantic retrieval, grounded contradiction detection, metadata exploration, and analytics.
- **Activity 1.2:** Research and select the mandatory technology stack: Python, Streamlit, LlamaIndex, Qdrant (local persistent mode), HuggingFace `BAAI/bge-small-en-v1.5` (384-dim), Google Gemini, Pydantic v2, and Plotly.
- **Activity 1.3:** Design the RAG pipeline and system architecture connecting the Streamlit UI, LlamaIndex retriever, Qdrant vector store, and Gemini LLM with strict JSON schema contracts.
- **Activity 1.4:** Set up the development environment, `.streamlit/config.toml` dark theme, `requirements.txt`, `.env.example`, `.gitignore`, and file-based logging (`logs/app.log`).

### Activity 2: Script Dataset Processing and Indexing
- **Activity 2.1:** Create `data/sample_script.json` (3 episodes, 25 scenes, 6 deliberately planted contradictions across character knowledge, object continuity, dialogue, and timeline) and `rag_engine/schemas.py` for Pydantic scene validation.
- **Activity 2.2:** Implement `rag_engine/indexer.py` to validate scenes, embed them with `BAAI/bge-small-en-v1.5`, and persist vectors + metadata (`episode`, `scene`, `timeline_day`, `location`, `characters`) in local Qdrant without re-indexing existing collections unless requested.

### Activity 3: AI-Powered Narrative Consistency Engine
- **Activity 3.1:** Implement `rag_engine/prompts.py` and `rag_engine/query_engine.py` to retrieve the top 5 scenes in story order, prompt Gemini to cite only retrieved scenes, strip markdown fences, validate with Pydantic, retry once on malformed JSON, and handle missing keys, quota errors, and empty results gracefully.

### Activity 4: Interactive Streamlit Web Application & 3D Hero
- **Activity 4.1:** Design and build the dark glassmorphism UI (`components/styles.py`, `components/state.py`, `app.py`) with lazy model loading, `@st.cache_resource` caching, and sidebar navigation across all 5 pages (`Home`, `Analyze`, `Script Metadata Explorer`, `Analytics`, `Settings`).
- **Activity 4.2:** Build `components/hero_3d.py` with Three.js r128 (rotating metallic film reel, 24 floating translucent scene cards, cyan connections, pulsing red contradiction lines, mouse parallax, particles, and CSS gradient fallback) and integrate Plotly charts on `pages/analytics.py`.

### Activity 5: Integration, Testing, and Deployment
- **Activity 5.1:** Write unit tests (`tests/test_unit.py`, `tests/test_merged_features.py`) covering JSON validation, Pydantic schema parsing, malformed LLM output retry/failure, and missing API key handling.
- **Activity 5.2:** Write integration tests (`tests/test_integration.py`) that index `sample_script.json` into Qdrant, verify skip-reindex behavior, and confirm 5 queries retrieve the planted contradictions.
- **Activity 5.3:** Verify end-to-end execution with `pytest -v` (20 passing tests) and `streamlit run app.py`, document setup and architecture in `README.md`, and push all 5 milestone deliverables to GitHub.
