from __future__ import annotations

import json

from research_agent.tools.doc_search import DocumentIndex, doc_search, run_doc_search


def test_index_builds_and_retrieves_known_fact():
    index = DocumentIndex()
    assert index.chunks
    hits = index.search("Chinook snapshot tracks albums artists", k=3)
    assert hits
    joined = " ".join(hit["text"] for hit in hits)
    assert "3503" in joined
    assert hits[0]["citation"].endswith(f"chunk-{hits[0]['chunk_id']}")
    assert hits[0]["source"].endswith(".md")


def test_deterministic_ranking():
    index = DocumentIndex()
    first = index.search("sandbox default timeout stdout", k=3)
    second = index.search("sandbox default timeout stdout", k=3)
    assert [hit["citation"] for hit in first] == [hit["citation"] for hit in second]
    assert [hit["score"] for hit in first] == [hit["score"] for hit in second]


def test_run_doc_search_payload_and_tool():
    payload = run_doc_search("TF-IDF TruncatedSVD random_state", k=3)
    assert payload["ok"] is True
    assert payload["empty"] is False
    raw = doc_search.invoke({"query": "SSE events token interrupt", "k": 3})
    parsed = json.loads(raw)
    assert parsed["results"]
    assert "citation" in parsed["results"][0]


def test_empty_query():
    payload = run_doc_search("  ")
    assert payload["ok"] is False
    assert payload["empty"] is True
