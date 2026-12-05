"""Lightweight FastAPI entrypoint for Vercel Python serverless deployment."""

import json
import os
import re
from pathlib import Path
from typing import Any, List, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

load_dotenv(override=False)

app = FastAPI(title="Script Consistency Checker AI")

SAMPLE_PATH = Path(__file__).resolve().parent / "sample_script.json"
ACTIVE_SCENES: List[dict] = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))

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
    return {"status": "ok", "scenes": len(ACTIVE_SCENES)}


@app.get("/api/scenes")
def get_scenes() -> dict:
    return {"scenes": ACTIVE_SCENES}


@app.post("/api/upload")
def upload_script(payload: Any) -> dict:
    global ACTIVE_SCENES
    items = payload.get("scenes") if isinstance(payload, dict) and "scenes" in payload else payload
    if not isinstance(items, list) or not items:
        raise HTTPException(status_code=400, detail="Script JSON must be a non-empty list of scenes.")
    ACTIVE_SCENES = items
    return {"status": "ok", "count": len(ACTIVE_SCENES)}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    api_keys = _get_api_keys()
    if not api_keys:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured in Vercel environment variables.")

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
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: #0B1020; color: #F1F5F9; min-height: 100vh; padding: 24px;
  }
  .container { max-width: 1120px; margin: 0 auto; }
  .hero {
    border-radius: 20px; padding: 48px 40px; margin-bottom: 28px;
    background: radial-gradient(circle at 20% 25%, rgba(99,102,241,0.32), transparent 45%),
                radial-gradient(circle at 80% 75%, rgba(34,211,238,0.18), transparent 45%),
                linear-gradient(135deg, #0B1020 0%, #141B38 50%, #1E1B4B 100%);
    border: 1px solid rgba(99,102,241,0.3);
  }
  .badges { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; }
  .badge {
    padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: rgba(19,27,51,0.75); border: 1px solid rgba(99,102,241,0.45); color: #C7D2FE;
  }
  h1 { font-size: clamp(26px, 3.6vw, 42px); font-weight: 800; margin-bottom: 12px; }
  .sub { color: #CBD5E1; font-size: 16px; max-width: 640px; margin-bottom: 24px; line-height: 1.5; }
  .panel {
    background: rgba(19,27,51,0.68); border: 1px solid rgba(99,102,241,0.25);
    border-radius: 16px; padding: 22px; margin-bottom: 20px;
  }
  .row { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
  input[type=text] {
    flex: 1; min-width: 240px; padding: 12px 14px; border-radius: 10px;
    border: 1px solid rgba(148,163,184,0.3); background: #0B1020; color: #F1F5F9; font-size: 14px;
  }
  button {
    padding: 11px 20px; border-radius: 10px; border: none; cursor: pointer;
    font-weight: 600; font-size: 14px; color: #fff; background: #6366F1;
  }
  button.chip {
    background: rgba(19,27,51,0.9); border: 1px solid rgba(99,102,241,0.35);
    color: #C7D2FE; font-size: 12px; padding: 7px 12px;
  }
  .card {
    background: rgba(11,16,32,0.75); border: 1px solid rgba(99,102,241,0.3);
    border-radius: 12px; padding: 16px; margin-top: 12px;
  }
  .sev-high { color: #F87171; font-weight: 700; }
  .sev-medium { color: #FBBF24; font-weight: 700; }
  .sev-low { color: #34D399; font-weight: 700; }
  pre { white-space: pre-wrap; font-size: 12px; color: #94A3B8; margin-top: 8px; }
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <div class="badges">
      <span class="badge">LlamaIndex / RAG</span>
      <span class="badge">Qdrant Vector Store</span>
      <span class="badge">Gemini Flash</span>
    </div>
    <h1>Catch story contradictions before production does</h1>
    <p class="sub">AI-powered script continuity checking with Retrieval-Augmented Generation.</p>
  </div>

  <div class="panel">
    <h2 style="margin-bottom:12px;">Analyze Script Continuity</h2>
    <div class="row">
      <button class="chip" onclick="setQ('Any contradictions involving Rahul?')">Any contradictions involving Rahul?</button>
      <button class="chip" onclick="setQ('Check timeline inconsistencies')">Check timeline inconsistencies</button>
      <button class="chip" onclick="setQ('Check Maya dialogue for contradictions')">Check Maya dialogue</button>
    </div>
    <div class="row">
      <input id="q" type="text" placeholder="Ask a continuity question..." />
      <button onclick="runAnalyze()">Analyze</button>
    </div>
    <div id="out"></div>
  </div>
</div>
<script>
  function setQ(v) { document.getElementById('q').value = v; }
  async function runAnalyze() {
    const q = document.getElementById('q').value.trim();
    const out = document.getElementById('out');
    if (!q) { out.innerHTML = '<p style="color:#FBBF24;">Please enter a query.</p>'; return; }
    out.innerHTML = '<p style="color:#94A3B8;">Analyzing scenes with Gemini...</p>';
    try {
      const res = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, top_k: 5 })
      });
      const data = await res.json();
      if (!res.ok) { out.innerHTML = '<p style="color:#F87171;">' + (data.detail || 'Error') + '</p>'; return; }
      const items = data.report.contradictions || [];
      if (!items.length) { out.innerHTML = '<p style="color:#34D399;">No contradictions found in retrieved scenes.</p>'; return; }
      out.innerHTML = items.map(c => `
        <div class="card">
          <div><strong>[${c.type.toUpperCase()}]</strong> <span class="sev-${c.severity}">${c.severity.toUpperCase()}</span> (${Math.round(c.confidence_score*100)}%)</div>
          <p style="margin:8px 0;">${c.explanation}</p>
          <p style="color:#34D399;font-size:13px;"><strong>Suggested Fix:</strong> ${c.suggested_fix}</p>
        </div>
      `).join('');
    } catch (e) {
      out.innerHTML = '<p style="color:#F87171;">Request failed: ' + e.message + '</p>';
    }
  }
</script>
</body>
</html>"""
