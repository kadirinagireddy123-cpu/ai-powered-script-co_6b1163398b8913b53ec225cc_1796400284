"""Prompt templates for Gemini 2.5 Flash script consistency analysis."""

from typing import List
from rag_engine.schemas import RetrievedScene

SYSTEM_INSTRUCTION = """You are an expert Script Supervisor and Narrative Continuity Analyst.
Your job is to analyze retrieved scenes from a script and detect genuine contradictions.

STRICT RULES:
1. Use ONLY the retrieved scenes provided in the prompt. Never invent facts, scenes, or off-screen events.
2. Always cite exact episode and scene numbers in your explanations and in `related_scenes`.
3. Only report real, verifiable contradictions across or within the provided scenes (e.g., character knowledge/presence conflicts, object continuity errors, dialogue contradictions, timeline/day mismatches, or storyline impossibilities).
4. If the retrieved scenes do NOT contain any contradiction, set `"contradiction_found": false` and `"contradictions": []`.
5. Output valid JSON ONLY. Do NOT include markdown code fences (```json), commentary, or extra text.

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


def format_scenes_context(scenes: List[RetrievedScene]) -> str:
    """Format retrieved scenes into a structured text block for the LLM."""
    blocks = []
    for s in scenes:
        chars = ", ".join(s.characters) if s.characters else "None"
        blocks.append(
            f"--- EPISODE {s.episode}, SCENE {s.scene} (Timeline Day: {s.timeline_day}) ---\n"
            f"Location: {s.location}\n"
            f"Characters: {chars}\n"
            f"Description: {s.description}\n"
            f"Dialogue: {s.dialogue}"
        )
    return "\n\n".join(blocks)


def build_analysis_prompt(query: str, scenes: List[RetrievedScene]) -> str:
    """Build the user prompt combining the query and retrieved scenes."""
    context = format_scenes_context(scenes)
    return (
        f"USER QUERY: {query}\n\n"
        f"RETRIEVED SCENES (analyze ONLY these scenes):\n\n"
        f"{context}\n\n"
        f"Return ONLY the JSON object matching the required schema."
    )


def build_retry_prompt(query: str, scenes: List[RetrievedScene], error_msg: str) -> str:
    """Build a strict retry prompt when the previous LLM output failed JSON/Pydantic validation."""
    base = build_analysis_prompt(query, scenes)
    return (
        f"{base}\n\n"
        f"IMPORTANT: Your previous response was invalid ({error_msg}). "
        f"Respond with raw, valid JSON only—no markdown fences, no trailing text, "
        f"and ensure all enum fields (`type`: character|object|dialogue|timeline|storyline, "
        f"`severity`: low|medium|high) and `confidence_score` (0.0 to 1.0) strictly match the schema."
    )
