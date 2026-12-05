"""Unit tests for script validation, Pydantic schema parsing, and bad LLM output handling."""

import json
import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from rag_engine.indexer import load_and_validate_script
from rag_engine.query_engine import (
    QueryEngineError,
    analyze_consistency,
    get_gemini_api_key,
    parse_and_validate_report,
    strip_markdown_fences,
)
from rag_engine.schemas import ConsistencyReport, ScriptScene


class _FakeRetriever:
    def __init__(self, nodes):
        self._nodes = nodes

    def retrieve(self, query: str):
        return self._nodes


class _FakeIndex:
    def __init__(self, nodes):
        self._nodes = nodes

    def as_retriever(self, similarity_top_k: int = 5):
        return _FakeRetriever(self._nodes[:similarity_top_k])


def _make_fake_node(episode: int, scene: int) -> NodeWithScore:
    node = TextNode(
        text=f"Episode {episode}, Scene {scene}",
        metadata={
            "episode": episode,
            "scene": scene,
            "timeline_day": 1,
            "location": "INT. OFFICE",
            "characters": ["Rahul"],
            "dialogue": "RAHUL: Test.",
            "description": "Test scene.",
        },
    )
    return NodeWithScore(node=node, score=0.9)


def test_load_and_validate_script_valid():
    payload = [
        {
            "episode": 1,
            "scene": 1,
            "timeline_day": 1,
            "location": "INT. CAFE",
            "characters": ["Rahul", "Maya"],
            "dialogue": "RAHUL: Hello.",
            "description": "They meet at a cafe.",
        }
    ]
    scenes = load_and_validate_script(json.dumps(payload))
    assert len(scenes) == 1
    assert isinstance(scenes[0], ScriptScene)
    assert scenes[0].episode == 1
    assert scenes[0].characters == ["Rahul", "Maya"]


def test_load_and_validate_script_invalid_json():
    with pytest.raises(ValueError, match="Invalid JSON format"):
        load_and_validate_script("{not valid json")


def test_load_and_validate_script_missing_required_field():
    payload = [{"episode": 1, "scene": 1}]
    with pytest.raises(ValueError, match="failed validation"):
        load_and_validate_script(payload)


def test_load_and_validate_script_empty_list():
    with pytest.raises(ValueError, match="non-empty list"):
        load_and_validate_script([])


def test_strip_markdown_fences():
    fenced = '```json\n{"query": "test", "contradiction_found": false, "contradictions": []}\n```'
    stripped = strip_markdown_fences(fenced)
    assert stripped.startswith("{")
    assert stripped.endswith("}")
    assert "```" not in stripped


def test_parse_and_validate_report_success():
    raw = """```json
    {
      "query": "Check Rahul",
      "contradiction_found": true,
      "contradictions": [
        {
          "type": "object",
          "severity": "high",
          "explanation": "Watch was smashed in Ep 1 Sc 5 but unbroken in Ep 2 Sc 7.",
          "related_scenes": [{"episode": 1, "scene": 5}, {"episode": 2, "scene": 7}],
          "suggested_fix": "Have Rahul buy a replacement watch.",
          "confidence_score": 0.94
        }
      ]
    }
    ```"""
    report = parse_and_validate_report(raw, "Check Rahul")
    assert isinstance(report, ConsistencyReport)
    assert report.contradiction_found is True
    assert len(report.contradictions) == 1
    assert report.contradictions[0].severity == "high"
    assert report.contradictions[0].confidence_score == 0.94


def test_parse_and_validate_report_bad_schema():
    bad_enum = json.dumps(
        {
            "query": "Check Rahul",
            "contradiction_found": True,
            "contradictions": [
                {
                    "type": "unknown_type",
                    "severity": "extreme",
                    "explanation": "Bad enum",
                    "related_scenes": [{"episode": 1, "scene": 1}],
                    "suggested_fix": "Fix it",
                    "confidence_score": 0.5,
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="Schema validation failed"):
        parse_and_validate_report(bad_enum, "Check Rahul")


def test_analyze_consistency_retries_once_on_bad_json():
    fake_index = _FakeIndex([_make_fake_node(1, 5), _make_fake_node(2, 7)])
    valid_json = json.dumps(
        {
            "query": "Check watch",
            "contradiction_found": False,
            "contradictions": [],
        }
    )
    calls = {"count": 0}

    def flaky_llm(prompt: str) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            return "Here is my answer: {broken json"
        return valid_json

    report, scenes = analyze_consistency(fake_index, "Check watch", llm_caller=flaky_llm)
    assert calls["count"] == 2
    assert len(scenes) == 2
    assert report.contradiction_found is False


def test_analyze_consistency_fails_after_second_bad_json():
    fake_index = _FakeIndex([_make_fake_node(1, 1)])

    def always_bad_llm(prompt: str) -> str:
        return "not json at all"

    with pytest.raises(QueryEngineError, match="invalid response format twice"):
        analyze_consistency(fake_index, "Any issues?", llm_caller=always_bad_llm)


def test_analyze_consistency_empty_retrieval():
    fake_index = _FakeIndex([])
    called = {"flag": False}

    def should_not_run(prompt: str) -> str:
        called["flag"] = True
        return "{}"

    report, scenes = analyze_consistency(fake_index, "Anything?", llm_caller=should_not_run)
    assert called["flag"] is False
    assert scenes == []
    assert report.contradiction_found is False
    assert report.contradictions == []


def test_missing_gemini_api_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEYS", "")
    with pytest.raises(QueryEngineError, match="Missing GEMINI_API_KEY"):
        get_gemini_api_key()
