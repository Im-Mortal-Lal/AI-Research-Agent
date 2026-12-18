"""Web search tool with Tavily and DuckDuckGo fallback."""

from __future__ import annotations

import json
import os
from typing import Any, Callable

from langchain_core.tools import tool

from research_agent.config import get_settings

SearchFn = Callable[[str, int], list[dict[str, Any]]]


def _normalize_results(raw: list[dict[str, Any]], source: str) -> list[dict[str, str]]:
    results = []
    for item in raw:
        title = str(item.get("title") or item.get("name") or "")
        url = str(item.get("url") or item.get("href") or item.get("link") or "")
        snippet = str(
            item.get("content")
            or item.get("snippet")
            or item.get("body")
            or item.get("description")
            or ""
        )
        if title or url or snippet:
            results.append(
                {"title": title, "url": url, "snippet": snippet, "source": source}
            )
    return results


def search_tavily(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    from tavily import TavilyClient

    settings = get_settings()
    key = settings.tavily_api_key or os.getenv("TAVILY_API_KEY") or ""
    if not key:
        raise RuntimeError("TAVILY_API_KEY is not set")
    client = TavilyClient(api_key=key)
    payload = client.search(query=query, max_results=max_results)
    return list(payload.get("results") or [])


def search_duckduckgo(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    from ddgs import DDGS

    last_error: Exception | None = None
    for _ in range(2):
        try:
            with DDGS() as client:
                return list(client.text(query, max_results=max_results) or [])
        except Exception as exc:  # noqa: BLE001
            message = str(exc).lower()
            if "no results" in message:
                return []
            last_error = exc
    if last_error:
        raise last_error
    return []


def run_web_search(
    query: str,
    max_results: int = 5,
    tavily_fn: SearchFn | None = None,
    ddg_fn: SearchFn | None = None,
) -> dict:
    query = (query or "").strip()
    if not query:
        return {
            "ok": False,
            "empty": True,
            "error": "empty search query",
            "results": [],
            "provider": None,
        }

    settings = get_settings()
    errors: list[str] = []
    tavily_fn = tavily_fn or search_tavily
    ddg_fn = ddg_fn or search_duckduckgo

    if settings.tavily_api_key or os.getenv("TAVILY_API_KEY"):
        try:
            raw = tavily_fn(query, max_results)
            results = _normalize_results(raw, "tavily")
            return {
                "ok": True,
                "empty": len(results) == 0,
                "error": None if results else "tavily returned no results",
                "results": results,
                "provider": "tavily",
            }
        except Exception as exc:  # noqa: BLE001
            errors.append(f"tavily: {exc}")

    try:
        raw = ddg_fn(query, max_results)
        results = _normalize_results(raw, "duckduckgo")
        return {
            "ok": True,
            "empty": len(results) == 0,
            "error": None if results else "duckduckgo returned no results",
            "results": results,
            "provider": "duckduckgo",
            "fallback_errors": errors or None,
        }
    except Exception as exc:  # noqa: BLE001
        errors.append(f"duckduckgo: {exc}")
        return {
            "ok": False,
            "empty": True,
            "error": "web search unavailable: " + "; ".join(errors),
            "results": [],
            "provider": None,
        }


@tool("web_search")
def web_search(query: str, max_results: int = 5) -> str:
    """Search the public web. Uses Tavily when TAVILY_API_KEY is set, otherwise DuckDuckGo.

    Returns JSON with titles, URLs, and snippets. If the network is unavailable,
    the payload contains ok=false and a structured error.
    """
    return json.dumps(run_web_search(query, max_results=max_results), ensure_ascii=False)
