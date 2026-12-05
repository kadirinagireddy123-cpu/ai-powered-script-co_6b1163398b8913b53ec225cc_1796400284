"""Query engine: retrieves top-k scenes from Qdrant via LlamaIndex and analyzes with Gemini 2.5 Flash."""

import json
import os
import re
from typing import Callable, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types
from llama_index.core import VectorStoreIndex
from pydantic import ValidationError

from rag_engine.logger import get_logger
from rag_engine.prompts import (
    SYSTEM_INSTRUCTION,
    build_analysis_prompt,
    build_retry_prompt,
)
from rag_engine.schemas import ConsistencyReport, RetrievedScene

logger = get_logger(__name__)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
FALLBACK_MODELS = [GEMINI_MODEL, "gemini-flash-lite-latest", "gemini-3.1-flash-lite"]


class QueryEngineError(Exception):
    """User-friendly error raised when the query engine fails."""

    def __init__(self, message: str, retryable_key_error: bool = False):
        super().__init__(message)
        self.retryable_key_error = retryable_key_error


def get_gemini_api_key() -> str:
    """Load GEMINI_API_KEY from .env / environment and validate it is present."""
    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        keys = get_gemini_api_keys(require=False)
        if keys:
            return keys[0]
        raise QueryEngineError(
            "Missing GEMINI_API_KEY. Please add a valid GEMINI_API_KEY to your .env file."
        )
    return api_key


def get_gemini_api_keys(require: bool = True) -> List[str]:
    """Load all configured Gemini API keys (GEMINI_API_KEYS + GEMINI_API_KEY) in order."""
    load_dotenv(override=False)
    raw_multi = os.getenv("GEMINI_API_KEYS", "")
    raw_single = os.getenv("GEMINI_API_KEY", "")

    candidates: List[str] = []
    for item in [raw_single] + raw_multi.split(","):
        cleaned = item.strip()
        if cleaned and cleaned != "your_gemini_api_key_here" and cleaned not in candidates:
            candidates.append(cleaned)

    if require and not candidates:
        raise QueryEngineError(
            "Missing GEMINI_API_KEY. Please add a valid GEMINI_API_KEY to your .env file."
        )
    return candidates


def strip_markdown_fences(raw_text: str) -> str:
    """Remove leading/trailing markdown code fences from LLM output."""
    cleaned = raw_text.strip()
    # Remove ```json ... ``` or ``` ... ```
    fence_pattern = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)
    match = fence_pattern.match(cleaned)
    if match:
        return match.group(1).strip()
    # Fallback: strip any leading ```json or trailing ```
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def parse_and_validate_report(raw_text: str, original_query: str) -> ConsistencyReport:
    """Strip markdown fences, parse JSON, and validate against ConsistencyReport schema."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty response received from Gemini.")

    cleaned = strip_markdown_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        # Fallback: extract JSON object between first '{' and last '}' if stray prose surrounds it
        start, end = raw_text.find("{"), raw_text.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(raw_text[start : end + 1])
            except json.JSONDecodeError:
                raise ValueError(f"Malformed JSON: {exc}") from exc
        else:
            raise ValueError(f"Malformed JSON: {exc}") from exc

    if isinstance(data, dict) and not data.get("query"):
        data["query"] = original_query

    try:
        report = ConsistencyReport.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Schema validation failed: {exc}") from exc

    return report


def retrieve_top_scenes(
    index: VectorStoreIndex, query: str, top_k: int = 5
) -> List[RetrievedScene]:
    """Retrieve the top-k most relevant scenes from Qdrant via LlamaIndex."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise QueryEngineError("Query cannot be empty.")

    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(cleaned_query)

    retrieved: List[RetrievedScene] = []
    for node_with_score in nodes:
        meta = node_with_score.node.metadata or {}
        retrieved.append(
            RetrievedScene(
                episode=int(meta.get("episode", 0)),
                scene=int(meta.get("scene", 0)),
                timeline_day=int(meta.get("timeline_day", 0)),
                location=str(meta.get("location", "Unknown")),
                characters=list(meta.get("characters", [])),
                dialogue=str(meta.get("dialogue", "")),
                description=str(meta.get("description", "")),
                score=float(node_with_score.score or 0.0),
            )
        )
    # Sort retrieved scenes in story order so the LLM reads a coherent timeline
    retrieved.sort(key=lambda s: (s.episode, s.scene))
    return retrieved


def _call_gemini(prompt: str, api_key: str, model_name: str = GEMINI_MODEL) -> str:
    """Call Gemini with the given prompt and return raw text."""
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=25_000),
    )
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        return response.text or ""
    except Exception as exc:
        msg = str(exc)
        logger.error("Gemini API error (%s): %s", model_name, msg)
        lower_msg = msg.lower()
        if "429" in lower_msg or "quota" in lower_msg or "resource_exhausted" in lower_msg:
            raise QueryEngineError(
                "Gemini API quota exceeded or rate limit reached. Please wait a moment or check your API quota.",
                retryable_key_error=True,
            ) from exc
        if "api_key" in lower_msg or "permission_denied" in lower_msg or "401" in lower_msg or "403" in lower_msg:
            raise QueryEngineError(
                "Invalid or unauthorized GEMINI_API_KEY. Please verify your key in the .env file.",
                retryable_key_error=True,
            ) from exc
        if "503" in lower_msg or "unavailable" in lower_msg or "404" in lower_msg or "not_found" in lower_msg:
            raise QueryEngineError(
                f"Model {model_name} temporarily unavailable or not found.",
                retryable_key_error=False,
            ) from exc
        raise QueryEngineError(f"Gemini API request failed: {msg}", retryable_key_error=False) from exc


def _call_gemini_with_fallback(prompt: str, api_keys: List[str]) -> str:
    """Try calling Gemini across configured models and API keys with fast fallback."""
    last_error: Optional[QueryEngineError] = None
    seen_models: List[str] = []
    for m in FALLBACK_MODELS:
        if m not in seen_models:
            seen_models.append(m)

    for model_name in seen_models:
        for idx, key in enumerate(api_keys):
            try:
                return _call_gemini(prompt, key, model_name=model_name)
            except QueryEngineError as exc:
                last_error = exc
                if not exc.retryable_key_error:
                    logger.warning("Model %s unavailable (%s); trying fallback model.", model_name, exc)
                    break
                logger.warning("Gemini key #%d failed (%s); trying next key if available.", idx + 1, exc)
    if last_error is not None:
        raise last_error
    raise QueryEngineError("No valid Gemini API keys available.")


def analyze_consistency(
    index: VectorStoreIndex,
    query: str,
    top_k: int = 5,
    llm_caller: Optional[Callable[[str], str]] = None,
) -> Tuple[ConsistencyReport, List[RetrievedScene]]:
    """Retrieve top scenes and run Gemini consistency analysis with 1 retry on bad JSON."""
    retrieved_scenes = retrieve_top_scenes(index, query, top_k=top_k)
    if not retrieved_scenes:
        logger.info("No scenes retrieved for query: %s", query)
        empty_report = ConsistencyReport(
            query=query,
            contradiction_found=False,
            contradictions=[],
        )
        return empty_report, []

    if llm_caller is None:
        api_keys = get_gemini_api_keys(require=True)
        caller = lambda p: _call_gemini_with_fallback(p, api_keys)
    else:
        caller = llm_caller

    prompt = build_analysis_prompt(query, retrieved_scenes)
    raw_output = caller(prompt)

    try:
        report = parse_and_validate_report(raw_output, query)
        return report, retrieved_scenes
    except ValueError as first_err:
        logger.warning("First Gemini JSON parse failed (%s). Retrying once.", first_err)
        retry_prompt = build_retry_prompt(query, retrieved_scenes, str(first_err))
        retry_output = caller(retry_prompt)
        try:
            report = parse_and_validate_report(retry_output, query)
            return report, retrieved_scenes
        except ValueError as second_err:
            logger.error("Retry Gemini JSON parse failed: %s | Raw: %s", second_err, retry_output)
            raise QueryEngineError(
                "The AI returned an invalid response format twice. Please try rephrasing your query."
            ) from second_err
