"""Full-featured FastAPI entrypoint for Vercel matching the Streamlit Script Consistency Checker AI UI."""

import io
import json
import os
import re
from pathlib import Path
from typing import Any, List, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

load_dotenv(override=False)

app = FastAPI(title="Script Consistency Checker AI")

SAMPLE_PATH = Path(__file__).resolve().parent / "sample_script.json"
DEFAULT_SCENES: List[dict] = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
ACTIVE_SCENES: List[dict] = list(DEFAULT_SCENES)
ACTIVE_SCRIPT_NAME: str = "sample_script.json"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
FALLBACK_MODELS = [GEMINI_MODEL, "gemini-flash-lite-latest", "gemini-3.1-flash-lite"]

SYSTEM_INSTRUCTION = """You are an expert Script Supervisor and Narrative Continuity Analyst.
Your job is to analyze retrieved scenes from a script and detect genuine contradictions.

STRICT RULES:
1. Use ONLY the retrieved scenes provided in the prompt. Never invent facts, scenes, or off-screen events.
2. Always cite exact episode and scene numbers in your explanations and in `related_scenes`.
3. Only report real, verifiable contradictions across or within the provided scenes.
4. If the retrieved scenes do NOT contain any contradiction, set `"contradiction_found": false` and `"contradictions": []`.
5. Output valid JSON ONLY. Do NOT include markdown code fences or extra text.

REQUIRED JSON SCHEMA:
{
  "query": "<the user's original query>",
  "contradiction_found": true,
  "contradictions": [
    {
      "type": "character|object|dialogue|timeline|storyline",
      "severity": "low|medium|high",
      "explanation": "<clear explanation citing Episode X, Scene Y>",
      "related_scenes": [{"episode": 1, "scene": 2}],
      "suggested_fix": "<concrete rewrite suggestion>",
      "confidence_score": 0.95
    }
  ]
}
"""


class AnalyzeRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=10)


class SceneReference(BaseModel):
    episode: int = Field(..., ge=0)
    scene: int = Field(..., ge=0)


class ContradictionItem(BaseModel):
    type: Literal["character", "object", "dialogue", "timeline", "storyline"]
    severity: Literal["low", "medium", "high"]
    explanation: str = Field(..., min_length=1)
    related_scenes: List[SceneReference] = Field(default_factory=list)
    suggested_fix: str = Field(..., min_length=1)
    confidence_score: float = Field(..., ge=0.0, le=1.0)


class ConsistencyReport(BaseModel):
    query: str
    contradiction_found: bool
    contradictions: List[ContradictionItem] = Field(default_factory=list)


def _get_api_keys() -> List[str]:
    raw_multi = os.getenv("GEMINI_API_KEYS", "")
    raw_single = os.getenv("GEMINI_API_KEY", "")
    keys: List[str] = []
    for item in [raw_single] + raw_multi.split(","):
        k = item.strip()
        if k and k != "your_gemini_api_key_here" and k not in keys:
            keys.append(k)
    return keys


def _score_scene(query_tokens: set, scene: dict) -> float:
    blob = " ".join(
        [
            str(scene.get("location", "")),
            " ".join(scene.get("characters", [])),
            str(scene.get("description", scene.get("text", ""))),
            str(scene.get("dialogue", "")),
            f"episode {scene.get('episode', '')} scene {scene.get('scene', '')} day {scene.get('timeline_day', '')}",
        ]
    ).lower()
    scene_tokens = set(re.findall(r"[a-z0-9]+", blob))
    if not query_tokens:
        return 0.0
    overlap = len(query_tokens & scene_tokens)
    return overlap / max(len(query_tokens), 1)


def _retrieve_top_scenes(query: str, scenes: List[dict], top_k: int = 5) -> List[dict]:
    tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = sorted(scenes, key=lambda s: _score_scene(tokens, s), reverse=True)[:top_k]
    scored.sort(key=lambda s: (int(s.get("episode", 0)), int(s.get("scene", 0))))
    return scored


def _parse_report(raw_text: str, query: str) -> ConsistencyReport:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = raw_text.find("{"), raw_text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("Malformed JSON from Gemini.")
        data = json.loads(raw_text[start : end + 1])
    if isinstance(data, dict) and not data.get("query"):
        data["query"] = query
    return ConsistencyReport.model_validate(data)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "scenes": len(ACTIVE_SCENES),
        "script_name": ACTIVE_SCRIPT_NAME,
        "api_configured": len(_get_api_keys()) > 0,
    }


@app.get("/api/scenes")
def get_scenes() -> dict:
    return {"scenes": ACTIVE_SCENES, "script_name": ACTIVE_SCRIPT_NAME}


@app.post("/api/upload")
def upload_script(payload: Any) -> dict:
    global ACTIVE_SCENES, ACTIVE_SCRIPT_NAME
    script_name = "uploaded_script.json"
    if isinstance(payload, dict) and "scenes" in payload:
        items = payload["scenes"]
        script_name = str(payload.get("script_name") or script_name)
    else:
        items = payload
    if not isinstance(items, list) or not items:
        raise HTTPException(status_code=400, detail="Script JSON must be a non-empty list of scenes.")
    ACTIVE_SCENES = items
    ACTIVE_SCRIPT_NAME = script_name
    return {"status": "ok", "count": len(ACTIVE_SCENES), "script_name": ACTIVE_SCRIPT_NAME}


def _parse_any_file_to_scenes(raw_bytes: bytes, filename: str) -> List[dict]:
    ext = Path(filename).suffix.lower()
    if ext == ".json":
        parsed = json.loads(raw_bytes.decode("utf-8"))
        items = parsed["scenes"] if isinstance(parsed, dict) and "scenes" in parsed else parsed
        if not isinstance(items, list) or not items:
            raise ValueError("Script JSON must be a non-empty list of scenes.")
        return items

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        raw_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    elif ext == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(raw_bytes))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        raw_text = "\n".join(parts)
    else:
        raw_text = raw_bytes.decode("utf-8", errors="replace")

    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Uploaded document contains no readable text.")

    heading_re = re.compile(r"^(?:(?:INT\.|EXT\.|INT\./EXT\.|I/E\.)[^\n]*|SCENE\s+\d+[^\n]*)$", re.IGNORECASE | re.MULTILINE)
    ep_re = re.compile(r"\bEPISODE\s+(\d+)\b", re.IGNORECASE)
    day_re = re.compile(r"\bDAY\s+(\d+)\b", re.IGNORECASE)
    speaker_re = re.compile(r"^([A-Z][A-Z0-9 ._-]{1,28}):\s*(.+)$")

    matches = list(heading_re.finditer(cleaned))
    chunks = []
    if matches:
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
            heading = m.group(0).strip()
            body = cleaned[m.end():end].strip() or heading
            chunks.append((heading, body))
    else:
        paras = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
        buf, buf_len, sec = [], 0, 1
        for p in paras:
            buf.append(p)
            buf_len += len(p)
            if buf_len >= 1200:
                chunks.append((f"DOCUMENT SECTION {sec}", "\n".join(buf)))
                sec += 1
                buf, buf_len = [], 0
        if buf:
            chunks.append((f"DOCUMENT SECTION {sec}", "\n".join(buf)))

    scenes: List[dict] = []
    cur_ep, sc_num = 1, 0
    for heading, body in chunks:
        ep_m = ep_re.search(heading) or ep_re.search(body[:200])
        if ep_m:
            new_ep = max(1, int(ep_m.group(1)))
            if new_ep != cur_ep:
                cur_ep, sc_num = new_ep, 0
        sc_num += 1
        day_m = day_re.search(heading) or day_re.search(body[:200])
        day = max(1, int(day_m.group(1))) if day_m else 1
        chars, dlg, desc = [], [], []
        for line in body.splitlines():
            s = line.strip()
            if not s:
                continue
            sp = speaker_re.match(s)
            if sp:
                cname = sp.group(1).strip().title()
                if cname not in chars:
                    chars.append(cname)
                dlg.append(s)
            else:
                desc.append(s)
        scenes.append({
            "episode": cur_ep,
            "scene": sc_num,
            "timeline_day": day,
            "location": heading[:200],
            "characters": chars,
            "dialogue": " ".join(dlg).strip(),
            "description": " ".join(desc).strip() or body[:500].strip(),
        })
    return scenes


@app.post("/api/upload-file")
async def upload_script_file(file: UploadFile = File(...)) -> dict:
    global ACTIVE_SCENES, ACTIVE_SCRIPT_NAME
    try:
        raw_bytes = await file.read()
        items = _parse_any_file_to_scenes(raw_bytes, file.filename or "uploaded.txt")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {exc}") from exc
    ACTIVE_SCENES = items
    ACTIVE_SCRIPT_NAME = file.filename or "uploaded_script"
    return {"status": "ok", "count": len(ACTIVE_SCENES), "script_name": ACTIVE_SCRIPT_NAME}


@app.post("/api/reset")
def reset_script() -> dict:
    global ACTIVE_SCENES, ACTIVE_SCRIPT_NAME
    ACTIVE_SCENES = list(DEFAULT_SCENES)
    ACTIVE_SCRIPT_NAME = "sample_script.json"
    return {"status": "ok", "count": len(ACTIVE_SCENES), "script_name": ACTIVE_SCRIPT_NAME}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    api_keys = _get_api_keys()
    if not api_keys:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not configured in Vercel Environment Variables.",
        )

    retrieved = _retrieve_top_scenes(req.query, ACTIVE_SCENES, req.top_k)
    context = "\n\n".join(
        f"--- EPISODE {s['episode']}, SCENE {s['scene']} (Timeline Day: {s['timeline_day']}) ---\n"
        f"Location: {s['location']}\n"
        f"Characters: {', '.join(s.get('characters', []))}\n"
        f"Description: {s.get('description', s.get('text', ''))}\n"
        f"Dialogue: {s.get('dialogue', '')}"
        for s in retrieved
    )
    prompt = (
        f"USER QUERY: {req.query}\n\n"
        f"RETRIEVED SCENES (analyze ONLY these scenes):\n\n{context}\n\n"
        f"Return ONLY the JSON object matching the required schema."
    )

    last_err: Optional[str] = None
    for model_name in dict.fromkeys(FALLBACK_MODELS):
        for key in api_keys:
            try:
                client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=25_000))
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.1,
                        response_mime_type="application/json",
                    ),
                )
                report = _parse_report(resp.text or "", req.query)
                return {"report": report.model_dump(), "retrieved_scenes": retrieved}
            except (ValidationError, ValueError, json.JSONDecodeError) as parse_err:
                last_err = str(parse_err)
                break
            except Exception as exc:
                last_err = str(exc)
                lower = last_err.lower()
                if "429" in lower or "quota" in lower or "401" in lower or "403" in lower:
                    continue
                break

    raise HTTPException(status_code=502, detail=f"Gemini analysis failed: {last_err}")


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Script Consistency Checker AI</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: #0B1020; color: #F1F5F9; min-height: 100vh; display: flex;
  }
  /* Sidebar */
  .sidebar {
    width: 250px; flex-shrink: 0; padding: 24px 16px;
    background: linear-gradient(180deg, #0D1326 0%, #090E1C 100%);
    border-right: 1px solid rgba(99, 102, 241, 0.2);
    display: flex; flex-direction: column; gap: 6px;
  }
  .brand { font-size: 18px; font-weight: 800; margin-bottom: 4px; }
  .brand-sub { font-size: 12px; color: #94A3B8; margin-bottom: 18px; }
  .nav-btn {
    width: 100%; text-align: left; padding: 10px 14px; border-radius: 10px;
    border: none; background: transparent; color: #CBD5E1; font-size: 14px; font-weight: 500;
    cursor: pointer; display: flex; align-items: center; gap: 10px; transition: background 0.15s;
  }
  .nav-btn:hover { background: rgba(99, 102, 241, 0.14); color: #fff; }
  .nav-btn.active { background: rgba(99, 102, 241, 0.24); color: #fff; font-weight: 700; border: 1px solid rgba(99,102,241,0.35); }

  /* Main content */
  .main { flex: 1; padding: 26px 34px; overflow-y: auto; max-width: 1280px; }
  .page { display: none; }
  .page.active { display: block; }

  /* 3D Hero */
  .hero-wrapper {
    position: relative; width: 100%; height: 480px; border-radius: 20px; overflow: hidden;
    border: 1px solid rgba(99, 102, 241, 0.25); box-shadow: 0 24px 60px rgba(0,0,0,0.55);
    margin-bottom: 18px;
  }
  .css-fallback {
    position: absolute; inset: 0; z-index: 0;
    background: radial-gradient(circle at 25% 30%, rgba(99,102,241,0.35), transparent 45%),
                radial-gradient(circle at 75% 70%, rgba(34,211,238,0.22), transparent 45%),
                linear-gradient(135deg, #0B1020 0%, #131B3A 50%, #1E1B4B 100%);
  }
  #webgl-canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; z-index: 1; }
  .hero-overlay {
    position: relative; z-index: 2; height: 100%; display: flex; flex-direction: column;
    justify-content: center; align-items: flex-start; padding: 42px 48px;
    background: linear-gradient(90deg, rgba(11,16,32,0.86) 0%, rgba(11,16,32,0.5) 55%, rgba(11,16,32,0.16) 100%);
    pointer-events: none;
  }
  .badges-row { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 18px; }
  .tech-badge {
    display: inline-flex; align-items: center; gap: 6px; padding: 6px 13px; border-radius: 999px;
    font-size: 12px; font-weight: 600; background: rgba(19,27,51,0.72);
    border: 1px solid rgba(99,102,241,0.42); color: #C7D2FE;
  }
  .tech-badge .dot { width: 7px; height: 7px; border-radius: 50%; background: #22D3EE; box-shadow: 0 0 8px #22D3EE; }
  .hero-title {
    max-width: 640px; font-size: clamp(26px, 3.6vw, 42px); font-weight: 800; line-height: 1.14;
    margin-bottom: 14px; background: linear-gradient(135deg, #FFFFFF 0%, #C7D2FE 60%, #67E8F9 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .hero-subline { max-width: 540px; font-size: 15px; line-height: 1.55; color: #CBD5E1; }

  /* CTA Row */
  .cta-row { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 28px; }
  .btn-primary {
    padding: 10px 22px; border-radius: 10px; border: none; cursor: pointer;
    font-size: 14px; font-weight: 600; color: #fff; background: #6366F1;
  }
  .btn-secondary {
    padding: 10px 22px; border-radius: 10px; cursor: pointer; font-size: 14px; font-weight: 600;
    color: #E2E8F0; background: #131B33; border: 1px solid rgba(148,163,184,0.3);
  }
  .btn-primary:hover { background: #4F46E5; }
  .btn-secondary:hover { border-color: #22D3EE; }

  /* Stat & Step grids */
  h3 { font-size: 20px; font-weight: 700; margin: 18px 0 14px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin-bottom: 22px; }
  .stat-card {
    background: linear-gradient(145deg, rgba(24,34,66,0.78), rgba(15,22,43,0.85));
    border: 1px solid rgba(99,102,241,0.3); border-radius: 16px; padding: 20px 22px;
  }
  .stat-label { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #94A3B8; margin-bottom: 6px; }
  .stat-value { font-size: 32px; font-weight: 800; color: #F8FAFC; }
  .stat-sub { font-size: 12px; color: #818CF8; margin-top: 6px; }

  .step-card {
    background: rgba(19,27,51,0.55); border: 1px solid rgba(34,211,238,0.22);
    border-radius: 14px; padding: 18px;
  }
  .step-num {
    display: inline-flex; align-items: center; justify-content: center; width: 28px; height: 28px;
    border-radius: 8px; background: rgba(99,102,241,0.25); border: 1px solid #6366F1;
    color: #C7D2FE; font-weight: 700; font-size: 13px; margin-bottom: 10px;
  }
  .step-title { font-size: 15px; font-weight: 700; margin-bottom: 6px; }
  .step-desc { font-size: 13px; color: #94A3B8; line-height: 1.5; }

  /* Glass cards, inputs, tables */
  .glass-card {
    background: rgba(19,27,51,0.65); border: 1px solid rgba(99,102,241,0.25);
    border-radius: 16px; padding: 20px 22px; margin-bottom: 16px;
  }
  .chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0; }
  .chip {
    padding: 7px 12px; border-radius: 8px; background: #131B33; border: 1px solid rgba(99,102,241,0.35);
    color: #C7D2FE; font-size: 12px; cursor: pointer;
  }
  .input-row { display: flex; gap: 10px; margin-bottom: 16px; }
  input[type=text], select {
    flex: 1; padding: 11px 14px; border-radius: 10px; border: 1px solid rgba(148,163,184,0.3);
    background: #0B1020; color: #F1F5F9; font-size: 14px;
  }
  .badge-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 10px; }
  .type-tag {
    padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 700;
    text-transform: uppercase; background: rgba(99,102,241,0.22); border: 1px solid rgba(129,140,248,0.5); color: #C7D2FE;
  }
  .sev-low { background: rgba(16,185,129,0.16); border: 1px solid #10B981; color: #34D399; padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 700; }
  .sev-medium { background: rgba(245,158,11,0.16); border: 1px solid #F59E0B; color: #FBBF24; padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 700; }
  .sev-high { background: rgba(239,68,68,0.16); border: 1px solid #EF4444; color: #F87171; padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 700; }
  .scene-chip {
    display: inline-block; padding: 4px 10px; margin: 3px 6px 3px 0; border-radius: 8px; font-size: 12px; font-weight: 600;
    background: rgba(34,211,238,0.12); border: 1px solid rgba(34,211,238,0.35); color: #67E8F9;
  }
  .fix-box {
    margin-top: 10px; padding: 12px 14px; border-radius: 10px;
    background: rgba(16,185,129,0.08); border-left: 3px solid #10B981; font-size: 14px;
  }
  .conf-track { width: 100%; height: 8px; background: rgba(148,163,184,0.2); border-radius: 999px; overflow: hidden; margin-top: 10px; }
  .conf-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #6366F1, #22D3EE); }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid rgba(148,163,184,0.15); vertical-align: top; }
  th { color: #94A3B8; font-weight: 700; text-transform: uppercase; font-size: 11px; }

  @media (max-width: 900px) {
    body { flex-direction: column; }
    .sidebar { width: 100%; flex-direction: row; flex-wrap: wrap; align-items: center; }
    .grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
</style>
</head>
<body>
  <aside class="sidebar">
    <div class="brand">🎬 Script Checker AI</div>
    <div class="brand-sub" id="active-script-label">Active: sample_script.json</div>
    <button class="nav-btn active" onclick="showPage('home', this)">🏠 Home</button>
    <button class="nav-btn" onclick="showPage('analyze', this)">🔍 Analyze</button>
    <button class="nav-btn" onclick="showPage('explorer', this)">📑 Script Metadata Explorer</button>
    <button class="nav-btn" onclick="showPage('analytics', this)">📊 Analytics</button>
    <button class="nav-btn" onclick="showPage('settings', this)">⚙️ Settings</button>
  </aside>

  <main class="main">
    <!-- HOME -->
    <section id="page-home" class="page active">
      <div class="hero-wrapper">
        <div class="css-fallback"></div>
        <canvas id="webgl-canvas"></canvas>
        <div class="hero-overlay">
          <div class="badges-row">
            <span class="tech-badge"><span class="dot"></span>LlamaIndex</span>
            <span class="tech-badge"><span class="dot"></span>Qdrant</span>
            <span class="tech-badge"><span class="dot"></span>Gemini 2.5 Flash</span>
          </div>
          <h1 class="hero-title">Catch story contradictions before production does</h1>
          <p class="hero-subline">AI-powered script continuity checking with Retrieval-Augmented Generation</p>
        </div>
      </div>

      <div class="cta-row">
        <button class="btn-primary" onclick="navByName('analyze')">Analyze a script</button>
        <button class="btn-secondary" onclick="navByName('explorer')">Explore scenes</button>
        <button class="btn-secondary" onclick="navByName('settings')">Upload Script</button>
      </div>

      <h3>Active Script Overview</h3>
      <div class="grid-4">
        <div class="stat-card"><div class="stat-label">Total Scenes</div><div class="stat-value" id="stat-scenes">-</div><div class="stat-sub">Indexed in Qdrant</div></div>
        <div class="stat-card"><div class="stat-label">Characters</div><div class="stat-value" id="stat-chars">-</div><div class="stat-sub">Tracked across scenes</div></div>
        <div class="stat-card"><div class="stat-label">Episodes</div><div class="stat-value" id="stat-eps">-</div><div class="stat-sub" id="stat-ep-sub">Active: sample_script.json</div></div>
        <div class="stat-card"><div class="stat-label">Locations</div><div class="stat-value" id="stat-locs">-</div><div class="stat-sub">Unique settings</div></div>
      </div>

      <h3>How It Works</h3>
      <div class="grid-4">
        <div class="step-card"><div class="step-num">1</div><div class="step-title">Validate & Load</div><div class="step-desc">Upload any script JSON. Each scene is schema-validated with Pydantic before indexing.</div></div>
        <div class="step-card"><div class="step-num">2</div><div class="step-title">Embed & Index</div><div class="step-desc">Scenes are embedded and indexed for fast semantic retrieval across episodes.</div></div>
        <div class="step-card"><div class="step-num">3</div><div class="step-title">Retrieve Top 5</div><div class="step-desc">Your plain-English question retrieves the 5 most relevant scenes in story order.</div></div>
        <div class="step-card"><div class="step-num">4</div><div class="step-title">Detect Conflicts</div><div class="step-desc">Gemini audits ONLY retrieved scenes and returns structured, cited JSON.</div></div>
      </div>
    </section>

    <!-- ANALYZE -->
    <section id="page-analyze" class="page">
      <h3>Analyze Script Continuity</h3>
      <p style="color:#94A3B8;margin-bottom:12px;">Ask a question in plain English. The RAG engine retrieves the top 5 scenes and audits them with Gemini.</p>
      <div class="chip-row">
        <button class="chip" onclick="setQuery('Any contradictions involving Rahul?')">Any contradictions involving Rahul?</button>
        <button class="chip" onclick="setQuery('Check timeline inconsistencies')">Check timeline inconsistencies</button>
        <button class="chip" onclick="setQuery('Any object continuity errors with the pocket watch or flash drive?')">Object continuity errors</button>
        <button class="chip" onclick="setQuery('Check Maya\\'s dialogue for contradictions')">Check Maya's dialogue</button>
        <button class="chip" onclick="setQuery('Any location or travel inconsistencies involving Vikram?')">Vikram travel inconsistencies</button>
      </div>
      <div class="input-row">
        <input id="query-input" type="text" placeholder="e.g., Check timeline inconsistencies or Any contradictions involving Rahul?" />
        <button class="btn-primary" onclick="runAnalyze()">Analyze</button>
      </div>
      <div id="analyze-output"></div>
    </section>

    <!-- EXPLORER -->
    <section id="page-explorer" class="page">
      <h3>Script Metadata Explorer</h3>
      <div class="glass-card">
        <div class="input-row" style="margin-bottom:10px;">
          <select id="filter-ep" onchange="renderExplorer()"><option value="">All Episodes</option></select>
          <select id="filter-char" onchange="renderExplorer()"><option value="">All Characters</option></select>
          <select id="filter-day" onchange="renderExplorer()"><option value="">All Timeline Days</option></select>
          <input id="filter-search" type="text" placeholder="Search location or text..." oninput="renderExplorer()" />
        </div>
        <div id="explorer-count" style="color:#94A3B8;font-size:13px;margin-bottom:10px;"></div>
        <div style="overflow-x:auto;">
          <table>
            <thead><tr><th>Ep</th><th>Sc</th><th>Day</th><th>Location</th><th>Characters</th><th>Dialogue</th><th>Description</th></tr></thead>
            <tbody id="explorer-body"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- ANALYTICS -->
    <section id="page-analytics" class="page">
      <h3>Continuity Analytics</h3>
      <div id="analytics-empty" class="glass-card" style="color:#94A3B8;">Run one or more queries on the <strong>Analyze</strong> page to populate the Plotly charts.</div>
      <div id="analytics-charts" style="display:none;">
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px;">
          <div class="glass-card"><div id="chart-severity"></div></div>
          <div class="glass-card"><div id="chart-type"></div></div>
        </div>
        <div class="glass-card"><div id="chart-episode"></div></div>
      </div>
    </section>

    <!-- SETTINGS -->
    <section id="page-settings" class="page">
      <h3>Settings & Script Upload</h3>
      <div class="glass-card">
        <div id="api-status-box" style="margin-bottom:14px;"></div>
        <p style="margin-bottom:10px;font-weight:600;">Upload New Script (JSON, PDF, Word, TXT, or any text file)</p>
        <input id="script-file" type="file" style="margin-bottom:12px;display:block;" />
        <button class="btn-primary" onclick="uploadScript()">Upload & Index Script</button>
        <button class="btn-secondary" style="margin-left:10px;" onclick="resetScript()">Reset to Sample Script</button>
        <div id="upload-status" style="margin-top:12px;"></div>
      </div>
    </section>
  </main>

<script>
  let ALL_SCENES = [];
  let SESSION_HISTORY = [];

  function showPage(name, btn) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    document.getElementById('page-' + name).classList.add('active');
    if (btn) btn.classList.add('active');
    if (name === 'analytics') renderAnalytics();
  }

  function navByName(name) {
    const btns = Array.from(document.querySelectorAll('.nav-btn'));
    const match = btns.find(b => b.getAttribute('onclick').includes("'" + name + "'"));
    showPage(name, match);
  }

  function setQuery(q) { document.getElementById('query-input').value = q; }

  async function loadInitialData() {
    const [scRes, hRes] = await Promise.all([fetch('/api/scenes'), fetch('/api/health')]);
    const scData = await scRes.json();
    const hData = await hRes.json();
    ALL_SCENES = scData.scenes || [];
    const scriptName = scData.script_name || 'sample_script.json';

    const eps = new Set(ALL_SCENES.map(s => s.episode));
    const chars = new Set(ALL_SCENES.flatMap(s => s.characters || []));
    const locs = new Set(ALL_SCENES.map(s => s.location));
    const days = new Set(ALL_SCENES.map(s => s.timeline_day));

    document.getElementById('stat-scenes').textContent = ALL_SCENES.length;
    document.getElementById('stat-chars').textContent = chars.size;
    document.getElementById('stat-eps').textContent = eps.size;
    document.getElementById('stat-locs').textContent = locs.size;
    document.getElementById('stat-ep-sub').textContent = 'Active: ' + scriptName;
    document.getElementById('active-script-label').textContent = 'Active: ' + scriptName;

    const epSel = document.getElementById('filter-ep');
    epSel.innerHTML = '<option value="">All Episodes</option>' + [...eps].sort((a,b)=>a-b).map(e => `<option value="${e}">Episode ${e}</option>`).join('');
    const chSel = document.getElementById('filter-char');
    chSel.innerHTML = '<option value="">All Characters</option>' + [...chars].sort().map(c => `<option value="${c}">${c}</option>`).join('');
    const dSel = document.getElementById('filter-day');
    dSel.innerHTML = '<option value="">All Timeline Days</option>' + [...days].sort((a,b)=>a-b).map(d => `<option value="${d}">Day ${d}</option>`).join('');

    document.getElementById('api-status-box').innerHTML = hData.api_configured
      ? '<span style="color:#34D399;font-weight:600;">GEMINI_API_KEY is configured on Vercel.</span>'
      : '<span style="color:#FBBF24;font-weight:600;">GEMINI_API_KEY is not set in Vercel Environment Variables.</span>';

    renderExplorer();
  }

  function renderExplorer() {
    const ep = document.getElementById('filter-ep').value;
    const ch = document.getElementById('filter-char').value;
    const dy = document.getElementById('filter-day').value;
    const q = document.getElementById('filter-search').value.trim().toLowerCase();

    const filtered = ALL_SCENES.filter(s => {
      if (ep && String(s.episode) !== ep) return false;
      if (ch && !(s.characters || []).includes(ch)) return false;
      if (dy && String(s.timeline_day) !== dy) return false;
      if (q) {
        const blob = `${s.location} ${s.dialogue || ''} ${s.description || s.text || ''}`.toLowerCase();
        if (!blob.includes(q)) return false;
      }
      return true;
    });

    document.getElementById('explorer-count').textContent = `Showing ${filtered.length} of ${ALL_SCENES.length} scenes.`;
    document.getElementById('explorer-body').innerHTML = filtered.map(s => `
      <tr>
        <td>${s.episode}</td>
        <td>${s.scene}</td>
        <td>${s.timeline_day}</td>
        <td>${s.location}</td>
        <td>${(s.characters || []).join(', ')}</td>
        <td>${s.dialogue || ''}</td>
        <td>${s.description || s.text || ''}</td>
      </tr>
    `).join('');
  }

  async function runAnalyze() {
    const q = document.getElementById('query-input').value.trim();
    const out = document.getElementById('analyze-output');
    if (!q) { out.innerHTML = '<div class="glass-card" style="color:#FBBF24;">Please enter a question.</div>'; return; }
    out.innerHTML = '<div class="glass-card" style="color:#94A3B8;">Retrieving top 5 scenes and analyzing continuity with Gemini...</div>';

    try {
      const res = await fetch('/api/analyze', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, top_k: 5 })
      });
      const data = await res.json();
      if (!res.ok) { out.innerHTML = `<div class="glass-card" style="color:#F87171;">${data.detail || 'Error'}</div>`; return; }

      const rep = data.report;
      SESSION_HISTORY.unshift(rep);
      const items = rep.contradictions || [];
      let html = `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
        <strong>Found ${items.length} Contradiction(s)</strong>
        <button class="btn-secondary" onclick='downloadReport(${JSON.stringify(rep).replace(/'/g, "&#39;")})'>Download JSON</button>
      </div>`;

      if (!items.length) {
        html += '<div class="glass-card" style="color:#34D399;">No contradictions detected in the retrieved scenes.</div>';
      } else {
        html += items.map(c => {
          const pct = Math.round((c.confidence_score || 0) * 100);
          const chips = (c.related_scenes || []).map(r => `<span class="scene-chip">Ep ${r.episode} · Sc ${r.scene}</span>`).join('');
          return `<div class="glass-card">
            <div class="badge-row">
              <span class="type-tag">${c.type}</span>
              <span class="sev-${c.severity}">${c.severity} Severity</span>
              <span style="margin-left:auto;font-size:12px;color:#94A3B8;">Confidence: ${pct}%</span>
            </div>
            <div style="margin-bottom:10px;line-height:1.55;">${c.explanation}</div>
            <div>${chips}</div>
            <div class="fix-box"><strong>Suggested Fix:</strong> ${c.suggested_fix}</div>
            <div class="conf-track"><div class="conf-fill" style="width:${pct}%;"></div></div>
          </div>`;
        }).join('');
      }

      html += `<details class="glass-card"><summary style="cursor:pointer;font-weight:600;">Retrieved Scenes (Top ${(data.retrieved_scenes||[]).length})</summary>
        <div style="margin-top:12px;">${(data.retrieved_scenes||[]).map(s => `<p style="margin-bottom:10px;font-size:13px;color:#CBD5E1;"><strong>Ep ${s.episode}, Sc ${s.scene} (Day ${s.timeline_day})</strong> | ${s.location}<br/>${s.description || s.text || ''}<br/><em>${s.dialogue || ''}</em></p>`).join('')}</div>
      </details>`;
      out.innerHTML = html;
    } catch (e) {
      out.innerHTML = `<div class="glass-card" style="color:#F87171;">Request failed: ${e.message}</div>`;
    }
  }

  function downloadReport(rep) {
    const blob = new Blob([JSON.stringify(rep, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'consistency_report.json';
    a.click();
  }

  function renderAnalytics() {
    const all = SESSION_HISTORY.flatMap(r => r.contradictions || []);
    if (!all.length) {
      document.getElementById('analytics-empty').style.display = 'block';
      document.getElementById('analytics-charts').style.display = 'none';
      return;
    }
    document.getElementById('analytics-empty').style.display = 'none';
    document.getElementById('analytics-charts').style.display = 'block';

    const sevCounts = { low: 0, medium: 0, high: 0 };
    const typeCounts = {};
    const epCounts = {};
    all.forEach(c => {
      sevCounts[c.severity] = (sevCounts[c.severity] || 0) + 1;
      typeCounts[c.type] = (typeCounts[c.type] || 0) + 1;
      (c.related_scenes || []).forEach(r => { epCounts['Episode ' + r.episode] = (epCounts['Episode ' + r.episode] || 0) + 1; });
    });

    const layoutBase = { paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { color: '#F1F5F9' }, margin: { t: 40, l: 40, r: 20, b: 40 } };
    Plotly.newPlot('chart-severity', [{ x: ['Low', 'Medium', 'High'], y: [sevCounts.low, sevCounts.medium, sevCounts.high], type: 'bar', marker: { color: ['#10B981', '#F59E0B', '#EF4444'] } }], { ...layoutBase, title: 'Contradictions by Severity' });
    Plotly.newPlot('chart-type', [{ labels: Object.keys(typeCounts), values: Object.values(typeCounts), type: 'pie', hole: 0.45 }], { ...layoutBase, title: 'Contradictions by Type' });
    Plotly.newPlot('chart-episode', [{ x: Object.keys(epCounts), y: Object.values(epCounts), type: 'bar', marker: { color: '#6366F1' } }], { ...layoutBase, title: 'Scene Citations by Episode' });
  }

  async function uploadScript() {
    const f = document.getElementById('script-file').files[0];
    const st = document.getElementById('upload-status');
    if (!f) { st.innerHTML = '<span style="color:#FBBF24;">Choose a file first.</span>'; return; }
    st.innerHTML = '<span style="color:#94A3B8;">Parsing and indexing uploaded file...</span>';
    try {
      const form = new FormData();
      form.append('file', f);
      const res = await fetch('/api/upload-file', { method: 'POST', body: form });
      const data = await res.json();
      if (!res.ok) { st.innerHTML = `<span style="color:#F87171;">${data.detail}</span>`; return; }
      st.innerHTML = `<span style="color:#34D399;">Indexed ${data.count} scenes from ${data.script_name}.</span>`;
      loadInitialData();
    } catch (e) {
      st.innerHTML = `<span style="color:#F87171;">Upload failed: ${e.message}</span>`;
    }
  }

  async function resetScript() {
    await fetch('/api/reset', { method: 'POST' });
    document.getElementById('upload-status').innerHTML = '<span style="color:#34D399;">Reset to sample_script.json.</span>';
    loadInitialData();
  }

  // Three.js r128 3D Film Reel Hero
  (function initHero3D() {
    const canvas = document.getElementById('webgl-canvas');
    if (typeof THREE === 'undefined') { canvas.style.display = 'none'; return; }
    let renderer;
    try { renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true }); } catch (e) { canvas.style.display = 'none'; return; }
    const wrapper = document.querySelector('.hero-wrapper');
    const w = wrapper.clientWidth || 960, h = wrapper.clientHeight || 480;
    renderer.setSize(w, h);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(48, w / h, 0.1, 100);
    camera.position.set(1.2, 0.4, 9.5);
    scene.add(new THREE.AmbientLight(0x94a3b8, 0.9));
    const kl = new THREE.PointLight(0x6366f1, 2.2, 30); kl.position.set(5, 5, 7); scene.add(kl);
    const rl = new THREE.PointLight(0x22d3ee, 1.8, 30); rl.position.set(-6, -3, 5); scene.add(rl);

    const rootGroup = new THREE.Group(); rootGroup.position.x = 2.1; scene.add(rootGroup);
    const reelGroup = new THREE.Group();
    const metalMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.85, roughness: 0.25 });
    const darkMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.7, roughness: 0.4 });
    reelGroup.add(new THREE.Mesh(new THREE.TorusGeometry(1.35, 0.09, 16, 48), metalMat));
    reelGroup.add(new THREE.Mesh(new THREE.TorusGeometry(0.45, 0.06, 12, 32), metalMat));
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.22, 24), darkMat); hub.rotation.x = Math.PI / 2; reelGroup.add(hub);
    for (let i = 0; i < 6; i++) {
      const a = (i / 6) * Math.PI * 2;
      const spoke = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.95, 0.06), metalMat);
      spoke.position.set(Math.cos(a) * 0.88, Math.sin(a) * 0.88, 0); spoke.rotation.z = a + Math.PI / 2; reelGroup.add(spoke);
    }
    reelGroup.add(new THREE.Mesh(new THREE.TorusGeometry(0.95, 0.14, 12, 36), new THREE.MeshStandardMaterial({ color: 0x312e81, transparent: true, opacity: 0.78 })));
    rootGroup.add(reelGroup);

    const cards = [], cardGeo = new THREE.PlaneGeometry(0.56, 0.38);
    const cardMat = new THREE.MeshBasicMaterial({ color: 0x6366f1, transparent: true, opacity: 0.28, side: THREE.DoubleSide });
    const edgeMat = new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.45 });
    for (let i = 0; i < 24; i++) {
      const phi = Math.acos(1 - (2 * (i + 0.5)) / 24), theta = Math.PI * (1 + Math.sqrt(5)) * i, r = 2.6 + (i % 3) * 0.65;
      const card = new THREE.Mesh(cardGeo, cardMat.clone());
      card.position.set(r * Math.sin(phi) * Math.cos(theta), r * Math.cos(phi) * 0.85, r * Math.sin(phi) * Math.sin(theta));
      card.lookAt(0, 0, 0); card.add(new THREE.LineSegments(new THREE.EdgesGeometry(cardGeo), edgeMat));
      card.userData = { base: card.position.clone(), phase: i * 0.55, speed: 0.6 + (i % 4) * 0.15 };
      cards.push(card); rootGroup.add(card);
    }
    const cyanMat = new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.35 }), redLines = [];
    for (let i = 0; i < 24; i++) {
      const geom = new THREE.BufferGeometry().setFromPoints([cards[i].position.clone(), cards[(i + 3) % 24].position.clone()]);
      if (i === 2 || i === 9 || i === 16 || i === 21) {
        const rm = new THREE.LineBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.9 });
        const l = new THREE.Line(geom, rm); l.userData = { mat: rm }; redLines.push(l); rootGroup.add(l);
      } else { rootGroup.add(new THREE.Line(geom, cyanMat)); }
    }
    const pPos = new Float32Array(160 * 3);
    for (let i = 0; i < 160; i++) { pPos[i*3]=(Math.random()-0.5)*22; pPos[i*3+1]=(Math.random()-0.5)*14; pPos[i*3+2]=(Math.random()-0.5)*14-3; }
    const pGeom = new THREE.BufferGeometry(); pGeom.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    const particles = new THREE.Points(pGeom, new THREE.PointsMaterial({ color: 0x818cf8, size: 0.06, transparent: true, opacity: 0.6 }));
    scene.add(particles);

    let mx = 0, my = 0;
    window.addEventListener('mousemove', e => { const r = wrapper.getBoundingClientRect(); mx = ((e.clientX - r.left) / r.width - 0.5) * 2; my = ((e.clientY - r.top) / r.height - 0.5) * 2; });
    const clock = new THREE.Clock();
    (function animate() {
      requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      reelGroup.rotation.z = t * 0.25; reelGroup.rotation.y = Math.sin(t * 0.3) * 0.25;
      cards.forEach(c => { c.position.y = c.userData.base.y + Math.sin(t * c.userData.speed + c.userData.phase) * 0.14; });
      redLines.forEach((l, idx) => { l.userData.mat.opacity = 0.35 + 0.65 * (0.5 + 0.5 * Math.sin(t * 4.2 + idx * 1.3)); });
      rootGroup.rotation.y += (mx * 0.35 - rootGroup.rotation.y) * 0.05;
      rootGroup.rotation.x += (-my * 0.22 - rootGroup.rotation.x) * 0.05;
      particles.rotation.y = t * 0.02;
      renderer.render(scene, camera);
    })();
  })();

  loadInitialData();
</script>
</body>
</html>"""
