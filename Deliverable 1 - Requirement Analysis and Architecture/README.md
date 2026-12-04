# Script Consistency Checker AI

An AI-powered **Script Continuity and Narrative Consistency Analysis System** built with **Retrieval-Augmented Generation (RAG)**. Writers upload any script in JSON format, ask continuity questions in plain English, and receive a structured, scene-cited contradiction report.

## Tech Stack

- **UI**: Streamlit (dark glassmorphism theme + interactive Three.js r128 3D hero)
- **RAG Orchestration**: LlamaIndex
- **Vector Store**: Qdrant (local persistent mode)
- **Embeddings**: HuggingFace `BAAI/bge-small-en-v1.5` (384-dim)
- **LLM**: Google Gemini 2.5 Flash (`google-genai`)
- **Validation & Charts**: Pydantic v2, Plotly

## Architecture

```mermaid
flowchart LR
    U[Writer / Script Supervisor] -->|Upload Script JSON| V[Pydantic Scene Validator]
    V -->|LlamaIndex Documents + Metadata| E[HuggingFace BAAI/bge-small-en-v1.5]
    E -->|384-dim Vectors| Q[(Qdrant Local Persistent Store)]

    U -->|Plain-English Query| R[LlamaIndex Top-5 Retriever]
    Q --> R
    R -->|Top 5 Scenes + Strict Prompt| G[Gemini 2.5 Flash]
    G -->|JSON Only| P[Pydantic Validator + 1x Retry]
    P --> UI[Streamlit Contradiction Cards & Plotly Analytics]
```

## Installation & Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure your Gemini API key**:
   Copy `.env.example` to `.env` and add your key from Google AI Studio:
   ```bash
   cp .env.example .env
   ```
   Edit `.env`:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

4. **Run tests**:
   ```bash
   pytest -v
   ```

## Script JSON Format

Any script uploaded via the **Settings** page must be a JSON array of scene objects:

```json
[
  {
    "episode": 1,
    "scene": 1,
    "timeline_day": 1,
    "location": "INT. MERIDIAN ARCHIVE OFFICE - MORNING",
    "characters": ["Rahul", "Vikram"],
    "dialogue": "RAHUL: The cipher ledger is missing three pages.",
    "description": "Rahul examines an old leather-bound ledger under a desk lamp."
  }
]
```

## Sample Script (`data/sample_script.json`)

Includes 3 episodes (25 scenes) with 6 deliberately planted contradictions:
1. **Character Knowledge**: Rahul knows about the confidential burner phone in Ep 2 Sc 4 even though only Detective Mira and Vikram knew in Ep 1 Sc 3.
2. **Object Continuity (Pocket Watch)**: Rahul's silver pocket watch is smashed in Ep 1 Sc 5, yet he checks an unbroken watch in Ep 2 Sc 7.
3. **Object Continuity (Flash Drive)**: Elena locks the red flash drive in the hotel safe and gives the sole key to Vikram in Ep 2 Sc 2, yet pulls it from her coat pocket in Ep 3 Sc 1.
4. **Dialogue Conflict**: Maya claims she has never set foot in Mumbai in Ep 1 Sc 2, then reminisces about living in Mumbai for three years in Ep 3 Sc 4.
5. **Timeline Conflict (Blackout)**: Sector 9 blackout occurs on Day 2 (Ep 2 Sc 1), yet the forensics report (Ep 2 Sc 8) dates the break-in to Day 1 while blaming the Day 2 blackout.
6. **Timeline / Location Conflict (Vikram)**: Vikram flies to London overnight (Ep 1 Sc 8) and lands in London on Day 2 morning (Ep 2 Sc 3), while simultaneously meeting Rahul in a Delhi cafe on Day 2 morning (Ep 2 Sc 5).

## Project Structure

```text
├── app.py                      # Streamlit entry point & navigation
├── .streamlit/config.toml      # Dark theme configuration
├── components/
│   ├── hero_3d.py              # Three.js r128 3D film reel hero + CSS fallback
│   ├── state.py                # st.cache_resource & session state helpers
│   └── styles.py               # Glassmorphism CSS & severity badge styles
├── pages/
│   ├── home.py                 # 3D Hero, script stats, 4-step workflow
│   ├── analyze.py              # Query UI, contradiction cards, history, JSON export
│   ├── explorer.py             # Filterable Script Metadata Explorer
│   ├── analytics.py            # Plotly charts (severity, type, episode)
│   └── settings.py             # Upload & re-index custom script JSON
├── rag_engine/
│   ├── schemas.py              # Pydantic models for scenes & reports
│   ├── prompts.py              # Grounded Gemini 2.5 Flash prompts
│   ├── indexer.py              # Qdrant + LlamaIndex + BAAI/bge-small-en-v1.5
│   ├── query_engine.py         # Retrieval, Gemini call, JSON fence strip & retry
│   └── logger.py               # File logger (logs/app.log)
├── data/sample_script.json     # 3-episode, 25-scene sample script
├── tests/                      # Unit & integration pytest suite
├── docs/architecture.md        # Pipeline architecture documentation
├── requirements.txt
└── .env.example
```
