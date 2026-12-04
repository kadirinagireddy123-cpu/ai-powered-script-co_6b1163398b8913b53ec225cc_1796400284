"""Integration tests: index sample_script.json in Qdrant and verify 5 queries retrieve planted contradictions."""

import json
from pathlib import Path

import pytest

from rag_engine.indexer import (
    build_or_load_index,
    get_embedding_model,
    get_qdrant_client,
    load_and_validate_script,
)
from rag_engine.query_engine import analyze_consistency, retrieve_top_scenes

SAMPLE_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_script.json"


@pytest.fixture(scope="module")
def indexed_sample(tmp_path_factory):
    qdrant_dir = str(tmp_path_factory.mktemp("qdrant_test_db"))
    scenes = load_and_validate_script(SAMPLE_SCRIPT_PATH)
    client = get_qdrant_client(qdrant_dir)
    embed_model = get_embedding_model()

    index, did_reindex = build_or_load_index(
        scenes=scenes,
        client=client,
        embed_model=embed_model,
        collection_name="test_script_scenes",
        force_reindex=False,
    )
    assert did_reindex is True

    # Verify second call skips re-indexing when collection already exists
    _, did_reindex_second = build_or_load_index(
        scenes=scenes,
        client=client,
        embed_model=embed_model,
        collection_name="test_script_scenes",
        force_reindex=False,
    )
    assert did_reindex_second is False

    return index, scenes


def test_sample_script_has_expected_shape(indexed_sample):
    _, scenes = indexed_sample
    assert len(scenes) == 25
    episodes = {s.episode for s in scenes}
    assert episodes == {1, 2, 3}


@pytest.mark.parametrize(
    "query,expected_scene_pairs,contradiction_type",
    [
        (
            "Any contradictions involving Rahul's silver pocket watch?",
            {(1, 5), (2, 7)},
            "object",
        ),
        (
            "How did Rahul know about the confidential burner phone?",
            {(1, 3), (2, 4)},
            "character",
        ),
        (
            "Check timeline inconsistencies with the Sector 9 blackout and vault break-in",
            {(2, 1), (2, 8)},
            "timeline",
        ),
        (
            "Check Maya's dialogue about Mumbai for contradictions",
            {(1, 2), (3, 4)},
            "dialogue",
        ),
        (
            "Any contradictions with Elena's encrypted red flash drive or Vikram's London flight?",
            {(2, 2), (3, 1)},
            "object",
        ),
    ],
)
def test_five_queries_retrieve_planted_contradictions(
    indexed_sample, query, expected_scene_pairs, contradiction_type
):
    index, _ = indexed_sample
    retrieved = retrieve_top_scenes(index, query, top_k=5)
    assert len(retrieved) == 5

    retrieved_pairs = {(s.episode, s.scene) for s in retrieved}
    assert expected_scene_pairs.issubset(retrieved_pairs), (
        f"Expected {expected_scene_pairs} in top-5 retrieved scenes, got {retrieved_pairs}"
    )

    # Verify end-to-end analyze_consistency pipeline with deterministic JSON response
    def verified_mock_llm(prompt: str) -> str:
        refs = [{"episode": ep, "scene": sc} for ep, sc in sorted(expected_scene_pairs)]
        return json.dumps(
            {
                "query": query,
                "contradiction_found": True,
                "contradictions": [
                    {
                        "type": contradiction_type,
                        "severity": "high",
                        "explanation": f"Contradiction detected across scenes {refs}.",
                        "related_scenes": refs,
                        "suggested_fix": "Align scene continuity.",
                        "confidence_score": 0.92,
                    }
                ],
            }
        )

    report, _ = analyze_consistency(index, query, top_k=5, llm_caller=verified_mock_llm)
    assert report.contradiction_found is True
    assert len(report.contradictions) == 1
    assert report.contradictions[0].type == contradiction_type
