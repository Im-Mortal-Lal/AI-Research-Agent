from __future__ import annotations

import importlib
import json

web_mod = importlib.import_module("research_agent.tools.web_search")
from research_agent.tools.web_search import run_web_search, web_search


def test_tavily_used_when_key_present(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    from research_agent.config import reset_settings_cache

    reset_settings_cache()

    def fake_tavily(query, max_results):
        return [{"title": "Tavily Hit", "url": "https://example.com", "content": query}]

    def fake_ddg(query, max_results):
        raise AssertionError("duckduckgo should not be called")

    payload = run_web_search("langgraph", tavily_fn=fake_tavily, ddg_fn=fake_ddg)
    assert payload["ok"] is True
    assert payload["provider"] == "tavily"
    assert payload["results"][0]["title"] == "Tavily Hit"


def test_duckduckgo_fallback(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    from research_agent.config import reset_settings_cache

    reset_settings_cache()

    def fake_ddg(query, max_results):
        return [{"title": "DDG Hit", "href": "https://example.org", "body": "snippet"}]

    payload = run_web_search("sqlite", ddg_fn=fake_ddg)
    assert payload["ok"] is True
    assert payload["provider"] == "duckduckgo"
    assert payload["results"][0]["url"] == "https://example.org"


def test_offline_error_is_structured(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    from research_agent.config import reset_settings_cache

    reset_settings_cache()

    def boom(query, max_results):
        raise RuntimeError("network down")

    payload = run_web_search("anything", ddg_fn=boom)
    assert payload["ok"] is False
    assert payload["empty"] is True
    assert "unavailable" in payload["error"]
    assert "network down" in payload["error"]


def test_tavily_failure_falls_back(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    from research_agent.config import reset_settings_cache

    reset_settings_cache()

    def bad_tavily(query, max_results):
        raise RuntimeError("tavily down")

    def fake_ddg(query, max_results):
        return [{"title": "Fallback", "href": "https://example.net", "body": "ok"}]

    payload = run_web_search("python", tavily_fn=bad_tavily, ddg_fn=fake_ddg)
    assert payload["ok"] is True
    assert payload["provider"] == "duckduckgo"


def test_tool_wrapper(monkeypatch):
    monkeypatch.setattr(
        web_mod,
        "run_web_search",
        lambda query, max_results=5: {
            "ok": True,
            "empty": False,
            "results": [{"title": "X", "url": "u", "snippet": "s"}],
            "provider": "duckduckgo",
        },
    )
    raw = web_search.invoke({"query": "x"})
    payload = json.loads(raw)
    assert payload["results"][0]["title"] == "X"
