"""Tests for merged features: series/text script format, stray prose JSON extraction, and lighthouse sample."""

import json
from pathlib import Path

from rag_engine.indexer import load_and_validate_script
from rag_engine.query_engine import parse_and_validate_report

LIGHTHOUSE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_script_lighthouse.json"


def test_load_wrapped_series_and_text_format():
    payload = {
        "series": "Test Show",
        "scenes": [
            {
                "episode": 1,
                "scene": 1,
                "timeline_day": 1,
                "location": "INT. LIGHTHOUSE",
                "characters": ["Maya", "Dev"],
                "text": "Dev signs the logbook with his left hand.",
            }
        ],
    }
    scenes = load_and_validate_script(json.dumps(payload))
    assert len(scenes) == 1
    assert scenes[0].description == "Dev signs the logbook with his left hand."
    assert scenes[0].dialogue == ""


def test_load_lighthouse_sample_script():
    scenes = load_and_validate_script(LIGHTHOUSE_PATH)
    assert len(scenes) > 0
    assert all(s.description for s in scenes)


def test_parse_report_with_stray_prose_around_json():
    raw = (
        "Sure! Here is the continuity report:\n"
        '{"query": "test", "contradiction_found": false, "contradictions": []}\n'
        "Hope that helps!"
    )
    report = parse_and_validate_report(raw, "test")
    assert report.contradiction_found is False
    assert report.contradictions == []
