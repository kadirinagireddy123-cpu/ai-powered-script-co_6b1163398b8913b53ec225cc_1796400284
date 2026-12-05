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


def test_parse_uploaded_txt_script():
    from rag_engine.document_parser import parse_uploaded_script

    txt = (
        "EPISODE 1\n"
        "INT. CAFE - DAY 1\n"
        "Rahul sits at the table.\n"
        "RAHUL: Where is the key?\n"
        "MAYA: I left it in Delhi.\n\n"
        "EXT. HARBOR - DAY 2\n"
        "Maya unlocks the boat.\n"
    ).encode("utf-8")
    scenes = parse_uploaded_script(txt, "my_script.txt")
    assert len(scenes) == 2
    assert scenes[0].episode == 1
    assert "Rahul" in scenes[0].characters
    assert "Maya" in scenes[0].characters


def test_parse_uploaded_docx_script():
    import io
    from docx import Document
    from rag_engine.document_parser import parse_uploaded_script

    doc = Document()
    doc.add_paragraph("INT. OFFICE - DAY 1")
    doc.add_paragraph("VIKRAM: The vault is open.")
    buf = io.BytesIO()
    doc.save(buf)

    scenes = parse_uploaded_script(buf.getvalue(), "script.docx")
    assert len(scenes) == 1
    assert "Vikram" in scenes[0].characters

